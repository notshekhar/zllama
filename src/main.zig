const std = @import("std");
const backend = @import("backend.zig");
const ollama = @import("ollama.zig");
const server = @import("server.zig");
const client = @import("client.zig");
const daemon = @import("daemon.zig");
const rpc = @import("rpc.zig");

const usage =
    \\zllama — distributed local LLM engine
    \\
    \\Commands:
    \\  serve <model> [opts]   Load a model and expose an OpenAI-compatible API
    \\  run <model> [opts]     Alias of `serve`
    \\  prompt [text] [opts]   Chat with a running server (REPL, or one-shot if text given)
    \\  cli [text] [opts]      Alias of `prompt`
    \\  worker [-H host] [-p]  RPC worker: expose this machine's GPU to the mesh
    \\  daemon                 LAN mesh discovery (peer table)
    \\
    \\serve sharding:
    \\  --rpc h:p,h:p          shard the model across these RPC workers + local GPU
    \\
    \\serve/run options:
    \\  -p <port>   listen port (default 11435)
    \\  -H <host>   listen host (default 127.0.0.1)
    \\  -c <int>    context size (default 4096)
    \\  -t <float>  temperature, 0 = greedy (default 0.8)
    \\
    \\prompt/cli options:
    \\  -p <port>   server port (default 11435)
    \\  -H <host>   server host (default 127.0.0.1)
    \\
;

/// Ignore SIGPIPE so writing to a disconnected client returns error.BrokenPipe
/// (which aborts generation) instead of killing the process.
fn ignoreSigpipe() void {
    const act: std.posix.Sigaction = .{
        .handler = .{ .handler = std.posix.SIG.IGN },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(std.posix.SIG.PIPE, &act, null);
}

pub fn main(init: std.process.Init) !void {
    ignoreSigpipe();
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var err_buf: [4096]u8 = undefined;
    var err_w = std.Io.File.stderr().writer(io, &err_buf);
    const ew = &err_w.interface;

    if (args.len < 2) return die(ew, usage);

    const cmd = args[1];
    const rest = args[2..];

    if (std.mem.eql(u8, cmd, "serve") or std.mem.eql(u8, cmd, "run")) {
        try cmdServe(io, gpa, rest, ew);
    } else if (std.mem.eql(u8, cmd, "prompt") or std.mem.eql(u8, cmd, "cli")) {
        try cmdPrompt(io, gpa, rest, ew);
    } else if (std.mem.eql(u8, cmd, "daemon")) {
        try daemon.run(io, gpa, ew);
    } else if (std.mem.eql(u8, cmd, "worker") or std.mem.eql(u8, cmd, "rpc-worker")) {
        try cmdWorker(gpa, rest, ew);
    } else {
        return die(ew, usage);
    }
}

fn die(ew: *std.Io.Writer, msg: []const u8) !void {
    try ew.writeAll(msg);
    try ew.flush();
    std.process.exit(1);
}

fn cmdServe(io: std.Io, gpa: std.mem.Allocator, args: []const [:0]const u8, ew: *std.Io.Writer) !void {
    if (args.len < 1) return die(ew, "error: `serve` needs a model (path or ollama name)\n");

    const model_arg = args[0];
    var port: u16 = 11435;
    var host: []const u8 = "127.0.0.1";
    var n_ctx: u32 = 4096;
    var temp: f32 = 0.8;
    var rpc_arg: ?[]const u8 = null; // comma-separated host:port RPC workers
    try parseServeFlags(args[1..], &port, &host, &n_ctx, &temp, &rpc_arg);

    try ew.print("\x1b[1mzllama\x1b[0m starting\n", .{});
    try ew.print("  • resolving model  {s}\n", .{model_arg});
    try ew.flush();

    const model_path = ollama.resolve(io, gpa, model_arg) catch |err| {
        try ew.print("  ✗ not found: {s}\n", .{@errorName(err)});
        try ew.flush();
        std.process.exit(1);
    };
    defer gpa.free(model_path);
    try ew.print("  • found            {s}\n", .{model_path});
    try ew.print("  • loading model    (ctx={d}, temp={d})\n", .{ n_ctx, temp });
    try ew.flush();

    backend.Model.initBackend();
    defer backend.Model.deinitBackend();

    // Shard across the mesh: use a manual --rpc list if given, otherwise
    // auto-discover daemons on the LAN. Each becomes an RPC device the model
    // is split across (+ this machine's local GPU).
    var eps: std.ArrayList([:0]const u8) = .empty;
    defer {
        for (eps.items) |e| gpa.free(e);
        eps.deinit(gpa);
    }
    if (rpc_arg) |list| {
        var it = std.mem.splitScalar(u8, list, ',');
        while (it.next()) |ep| {
            if (ep.len == 0) continue;
            try eps.append(gpa, try gpa.dupeZ(u8, ep));
        }
    } else {
        try ew.print("  • mesh            discovering workers…\n", .{});
        try ew.flush();
        const found = try daemon.discoverWorkers(io, gpa);
        defer gpa.free(found);
        for (found) |e| try eps.append(gpa, e); // transfer ownership
    }

    if (eps.items.len > 0) {
        try ew.print("  • mesh sharding   {d} worker(s)\n", .{eps.items.len});
        try ew.flush();
        try rpc.registerServers(eps.items, ew);
    } else {
        try ew.print("  • mesh            none found, running local-only\n", .{});
        try ew.flush();
    }

    var model = backend.Model.load(model_path, .{ .n_ctx = n_ctx, .temp = temp }) catch {
        try ew.writeAll(
            \\
            \\  ✗ could not load this model.
            \\    The bundled llama.cpp engine can't build this model's architecture —
            \\    usually because the model is too new for it (e.g. gemma4 e2b/e4b MoE,
            \\    qwen3.5). The 'error loading model: …' line above is the exact reason.
            \\
            \\    ✓ Known good: gemma4:12b, and standard GGUF archs — llama, qwen2.5,
            \\      mistral, phi, mixtral, gemma2/3, deepseek, …
            \\
        );
        try ew.flush();
        std.process.exit(1);
    };
    defer model.deinit();

    var abuf: [64]u8 = undefined;
    const arch = model.archName(&abuf);
    const caps = model.capabilities();
    try ew.print("  ✓ model loaded     arch={s}\n", .{arch});
    try ew.print("  • capabilities    ", .{});
    if (caps.completion) try ew.writeAll(" completion");
    if (caps.thinking) try ew.writeAll(" thinking");
    if (caps.tools) try ew.writeAll(" tools");
    if (caps.vision) try ew.writeAll(" vision");
    if (caps.embedding) try ew.writeAll(" embedding");
    try ew.writeAll("\n");

    // Clear sharding summary: where did this model actually load?
    if (eps.items.len > 0) {
        try ew.print("  • sharded across   this machine's GPU + {d} mesh node(s):\n", .{eps.items.len});
        for (eps.items) |e| try ew.print("      ↳ {s}\n", .{e});
    } else {
        try ew.print("  • running          local-only (no mesh nodes joined)\n", .{});
    }
    try ew.flush();

    try server.serve(io, gpa, &model, model_arg, host, port, ew);
}

fn cmdPrompt(io: std.Io, gpa: std.mem.Allocator, args: []const [:0]const u8, ew: *std.Io.Writer) !void {
    _ = ew;
    var port: u16 = 11435;
    var host: []const u8 = "127.0.0.1";
    var prompt: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-p") and i + 1 < args.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "-H") and i + 1 < args.len) {
            i += 1;
            host = args[i];
        } else {
            prompt = a;
        }
    }

    try client.run(io, gpa, .{ .host = host, .port = port, .prompt = prompt });
}

fn parseServeFlags(args: []const [:0]const u8, port: *u16, host: *[]const u8, n_ctx: *u32, temp: *f32, rpc_arg: *?[]const u8) !void {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-p") and i + 1 < args.len) {
            i += 1;
            port.* = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "-H") and i + 1 < args.len) {
            i += 1;
            host.* = args[i];
        } else if (std.mem.eql(u8, a, "-c") and i + 1 < args.len) {
            i += 1;
            n_ctx.* = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "-t") and i + 1 < args.len) {
            i += 1;
            temp.* = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--rpc") and i + 1 < args.len) {
            i += 1;
            rpc_arg.* = args[i];
        }
    }
}

fn cmdWorker(gpa: std.mem.Allocator, args: []const [:0]const u8, ew: *std.Io.Writer) !void {
    _ = gpa;
    var host: []const u8 = "0.0.0.0";
    var port: u16 = 50052;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-H") and i + 1 < args.len) {
            i += 1;
            host = args[i];
        } else if (std.mem.eql(u8, a, "-p") and i + 1 < args.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, args[i], 10);
        }
    }
    try rpc.runWorker(host, port, ew);
}
