const std = @import("std");
const backend = @import("backend.zig");
const render = @import("render.zig");
const parse = @import("parse.zig");
const net = std.Io.net;
const http = std.http;

const json_header = [_]http.Header{.{ .name = "content-type", .value = "application/json" }};
const sse_header = [_]http.Header{
    .{ .name = "content-type", .value = "text/event-stream" },
    .{ .name = "cache-control", .value = "no-cache" },
};

/// Run an OpenAI-compatible HTTP server pinned to a single model.
/// The model is fixed at startup; the `model` field in requests is ignored.
pub fn serve(
    io: std.Io,
    gpa: std.mem.Allocator,
    model: *backend.Model,
    model_name: []const u8,
    host: []const u8,
    port: u16,
    log: *std.Io.Writer,
) !void {
    const addr = try net.IpAddress.parse(host, port);
    var server = try addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);

    try log.print("  ✓ listening        http://{s}:{d}\n", .{ host, port });
    try log.print("\n  ready (model: {s})\n", .{model_name});
    try log.print("    POST /v1/chat/completions\n", .{});
    try log.print("    GET  /v1/models\n", .{});
    try log.print("    GET  /health\n\n", .{});
    try log.flush();

    while (true) {
        const conn = server.accept(io) catch continue;
        handleConn(io, gpa, model, model_name, conn, log) catch {};
        conn.close(io);
    }
}

fn handleConn(
    io: std.Io,
    gpa: std.mem.Allocator,
    model: *backend.Model,
    model_name: []const u8,
    conn: net.Stream,
    log: *std.Io.Writer,
) !void {
    var rbuf: [16 * 1024]u8 = undefined;
    var wbuf: [16 * 1024]u8 = undefined;
    var sr = conn.reader(io, &rbuf);
    var sw = conn.writer(io, &wbuf);
    var hs = http.Server.init(&sr.interface, &sw.interface);

    while (true) {
        var req = hs.receiveHead() catch return;
        route(gpa, model, model_name, &req, log) catch |err| {
            try log.print("request error: {s}\n", .{@errorName(err)});
            try log.flush();
            return;
        };
    }
}

fn route(
    gpa: std.mem.Allocator,
    model: *backend.Model,
    model_name: []const u8,
    req: *http.Server.Request,
    log: *std.Io.Writer,
) !void {
    const target = req.head.target;

    if (req.head.method == .POST and std.mem.startsWith(u8, target, "/v1/chat/completions")) {
        return chatCompletions(gpa, model, model_name, req, log);
    }
    if (req.head.method == .GET and std.mem.startsWith(u8, target, "/v1/models")) {
        return listModels(gpa, model_name, req);
    }
    if (req.head.method == .GET and (std.mem.eql(u8, target, "/health") or std.mem.eql(u8, target, "/"))) {
        return req.respond("{\"status\":\"ok\"}", .{ .extra_headers = &json_header });
    }
    return req.respond("{\"error\":\"not found\"}", .{
        .status = .not_found,
        .extra_headers = &json_header,
    });
}

fn chatCompletions(
    gpa: std.mem.Allocator,
    model: *backend.Model,
    model_name: []const u8,
    req: *http.Server.Request,
    log: *std.Io.Writer,
) !void {
    var body_buf: [4096]u8 = undefined;
    const br = try req.readerExpectContinue(&body_buf);
    const body = try br.allocRemaining(gpa, .limited(4 << 20));
    defer gpa.free(body);

    // Parse the OpenAI request; we only care about `messages`.
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch {
        return req.respond("{\"error\":\"invalid json\"}", .{
            .status = .bad_request,
            .extra_headers = &json_header,
        });
    };
    defer parsed.deinit();

    const messages = parsed.value.object.get("messages") orelse {
        return req.respond("{\"error\":\"missing messages\"}", .{
            .status = .bad_request,
            .extra_headers = &json_header,
        });
    };
    const stream = if (parsed.value.object.get("stream")) |s| (s == .bool and s.bool) else false;

    var msgs: std.ArrayList(backend.Model.ChatMsg) = .empty;
    defer msgs.deinit(gpa);
    for (messages.array.items) |m| {
        const role = m.object.get("role") orelse continue;
        const content = m.object.get("content") orelse continue;
        try msgs.append(gpa, .{ .role = role.string, .content = content.string });
    }

    // think: honor request "think", else default to the model's capability.
    const caps = model.capabilities();
    const think = if (parsed.value.object.get("think")) |t|
        (t == .bool and t.bool)
    else
        caps.thinking;

    // Build the prompt with the arch-appropriate renderer; reset KV.
    const built = try buildPrompt(gpa, model, msgs.items, think);
    defer gpa.free(built.prompt);
    model.clearMemory();

    var abuf: [64]u8 = undefined;
    const parser_kind = parse.Kind.forArch(model.archName(&abuf));

    if (stream) {
        try streamChat(gpa, model, model_name, built, parser_kind, req, log);
    } else {
        try jsonChat(gpa, model, model_name, built, parser_kind, req, log);
    }
}

const Built = struct { prompt: []u8, add_bos: bool };

/// Render the conversation into a prompt using the model's arch renderer,
/// falling back to llama.cpp's own template when we don't have a renderer.
fn buildPrompt(gpa: std.mem.Allocator, model: *backend.Model, msgs: []const backend.Model.ChatMsg, think: bool) !Built {
    var abuf: [64]u8 = undefined;
    const kind = render.Kind.forArch(model.archName(&abuf));

    const rmsgs = try gpa.alloc(render.Msg, msgs.len);
    defer gpa.free(rmsgs);
    for (msgs, 0..) |m, i| rmsgs[i] = .{ .role = m.role, .content = m.content };

    if (try render.render(gpa, kind, rmsgs, think)) |p| {
        return .{ .prompt = p, .add_bos = false }; // renderers emit their own BOS/markers
    }
    return .{ .prompt = try model.applyTemplate(gpa, msgs, true), .add_bos = true };
}

/// Collects generated text, split into content + thinking via the parser.
const Collector = struct {
    parser: *parse.Parser,
    content: *std.ArrayList(u8),
    thinking: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
    pub fn emit(self: Collector, piece: []const u8) !void {
        const o = try self.parser.feed(piece);
        try self.content.appendSlice(self.gpa, o.content);
        try self.thinking.appendSlice(self.gpa, o.thinking);
    }
};

/// Streams parsed deltas to the client: `content` and `reasoning_content`.
const SseSink = struct {
    bw: *std.http.BodyWriter,
    model_name: []const u8,
    parser: *parse.Parser,
    pub fn emit(self: SseSink, piece: []const u8) !void {
        const o = try self.parser.feed(piece);
        if (o.thinking.len > 0) try self.sendDelta("reasoning_content", o.thinking);
        if (o.content.len > 0) try self.sendDelta("content", o.content);
    }
    fn sendDelta(self: SseSink, field: []const u8, text: []const u8) !void {
        const w = &self.bw.writer;
        try w.writeAll("data: {\"object\":\"chat.completion.chunk\",\"model\":\"");
        try writeJsonString(w, self.model_name);
        try w.print("\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":\"", .{field});
        try writeJsonString(w, text);
        try w.writeAll("\"}}]}\n\n");
        // Drain body buffer into the chunked stream, THEN push to the socket.
        try w.flush();
        try self.bw.flush();
    }
};

fn jsonChat(
    gpa: std.mem.Allocator,
    model: *backend.Model,
    model_name: []const u8,
    built: Built,
    kind: parse.Kind,
    req: *http.Server.Request,
    log: *std.Io.Writer,
) !void {
    var parser = parse.Parser.init(gpa, kind);
    defer parser.deinit();
    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(gpa);
    var thinking: std.ArrayList(u8) = .empty;
    defer thinking.deinit(gpa);

    const sink: Collector = .{ .parser = &parser, .content = &content, .thinking = &thinking, .gpa = gpa };
    const n = try model.generate(gpa, built.prompt, 1024, built.add_bos, sink);
    const tail = try parser.finish();
    try content.appendSlice(gpa, tail.content);
    try thinking.appendSlice(gpa, tail.thinking);

    try log.print("chat: -> {d} tokens (json)\n", .{n});
    try log.flush();

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\"id\":\"chatcmpl-zllama\",\"object\":\"chat.completion\",\"model\":\"");
    try writeJsonString(w, model_name);
    try w.writeAll("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",");
    if (thinking.items.len > 0) {
        try w.writeAll("\"reasoning_content\":\"");
        try writeJsonString(w, thinking.items);
        try w.writeAll("\",");
    }
    try w.writeAll("\"content\":\"");
    try writeJsonString(w, content.items);
    try w.writeAll("\"},\"finish_reason\":\"stop\"}]}");
    try req.respond(out.written(), .{ .extra_headers = &json_header });
}

fn streamChat(
    gpa: std.mem.Allocator,
    model: *backend.Model,
    model_name: []const u8,
    built: Built,
    kind: parse.Kind,
    req: *http.Server.Request,
    log: *std.Io.Writer,
) !void {
    var parser = parse.Parser.init(gpa, kind);
    defer parser.deinit();

    var send_buf: [16 * 1024]u8 = undefined;
    var bw = try req.respondStreaming(&send_buf, .{
        .respond_options = .{ .extra_headers = &sse_header },
    });
    const sink: SseSink = .{ .bw = &bw, .model_name = model_name, .parser = &parser };
    const n = model.generate(gpa, built.prompt, 1024, built.add_bos, sink) catch |err| {
        // A write failure means the client hung up (Ctrl-C). Stop generating
        // and bail — the socket is dead, don't try to finish the stream.
        try log.print("chat: client disconnected, generation aborted ({s})\n", .{@errorName(err)});
        try log.flush();
        return;
    };

    const tail = try parser.finish();
    if (tail.thinking.len > 0) try sink.sendDelta("reasoning_content", tail.thinking);
    if (tail.content.len > 0) try sink.sendDelta("content", tail.content);

    const w = &bw.writer;
    try w.writeAll("data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
    try w.writeAll("data: [DONE]\n\n");
    try bw.end();

    try log.print("chat: -> {d} tokens (stream)\n", .{n});
    try log.flush();
}

/// OpenAI `/v1/models` — lists the single pinned model.
fn listModels(gpa: std.mem.Allocator, model_name: []const u8, req: *http.Server.Request) !void {
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\"object\":\"list\",\"data\":[{\"id\":\"");
    try writeJsonString(w, model_name);
    try w.writeAll("\",\"object\":\"model\",\"owned_by\":\"zllama\"}]}");
    try req.respond(out.written(), .{ .extra_headers = &json_header });
}

/// Write `s` JSON-escaped (no surrounding quotes).
fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0...8, 11, 12, 14...31 => try w.print("\\u{x:0>4}", .{ch}),
        else => try w.writeByte(ch),
    };
}
