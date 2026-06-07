const std = @import("std");

pub const Options = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 11435,
    /// One-shot prompt. If null, run an interactive REPL.
    prompt: ?[]const u8 = null,
};

const Msg = struct { role: []const u8, content: []u8 };

/// `zllama prompt` / `cli`: talk to a running model server's OpenAI API.
pub fn run(io: std.Io, gpa: std.mem.Allocator, opts: Options) !void {
    const url = try std.fmt.allocPrint(
        gpa,
        "http://{s}:{d}/v1/chat/completions",
        .{ opts.host, opts.port },
    );
    defer gpa.free(url);

    var client: std.http.Client = .{ .allocator = gpa, .io = io };
    defer client.deinit();

    var out_buf: [4096]u8 = undefined;
    var out_w = std.Io.File.stdout().writer(io, &out_buf);
    const w = &out_w.interface;

    var history: std.ArrayList(Msg) = .empty;
    defer {
        for (history.items) |m| gpa.free(m.content);
        history.deinit(gpa);
    }

    // One-shot mode.
    if (opts.prompt) |p| {
        try history.append(gpa, .{ .role = "user", .content = try gpa.dupe(u8, p) });
        const reply = try chat(gpa, &client, url, history.items, w);
        defer gpa.free(reply);
        try w.writeByte('\n');
        try w.flush();
        return;
    }

    // Interactive REPL (ollama-style).
    var in_buf: [8192]u8 = undefined;
    var in_r = std.Io.File.stdin().reader(io, &in_buf);
    const r = &in_r.interface;

    try w.print("zllama chat — talking to {s}:{d}. /bye to exit.\n\n", .{ opts.host, opts.port });
    try w.flush();

    while (true) {
        try w.writeAll(">>> ");
        try w.flush();

        const line = readLine(r) catch break; // EOF
        const trimmed = std.mem.trim(u8, line, " \t\r\n");
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "/bye") or std.mem.eql(u8, trimmed, "/exit")) break;

        try history.append(gpa, .{ .role = "user", .content = try gpa.dupe(u8, trimmed) });

        try w.writeByte('\n');
        try w.flush();
        const reply = chat(gpa, &client, url, history.items, w) catch |err| {
            try w.print("error: {s} (is the server running? `zllama serve <model>`)\n\n", .{@errorName(err)});
            try w.flush();
            if (history.pop()) |m| gpa.free(m.content);
            continue;
        };
        try w.writeAll("\n\n");
        try w.flush();

        try history.append(gpa, .{ .role = "assistant", .content = reply });
    }
}

/// POST the conversation with stream=true, print each delta to `out` as it
/// arrives, and return the full assistant reply (caller frees).
fn chat(
    gpa: std.mem.Allocator,
    client: *std.http.Client,
    url: []const u8,
    msgs: []const Msg,
    out: *std.Io.Writer,
) ![]u8 {
    const payload = try buildRequest(gpa, msgs);
    defer gpa.free(payload);

    const uri = try std.Uri.parse(url);
    var req = try client.request(.POST, uri, .{
        .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }},
    });
    defer req.deinit();

    try req.sendBodyComplete(payload);

    var redirect_buf: [2048]u8 = undefined;
    var resp = try req.receiveHead(&redirect_buf);
    if (resp.head.status != .ok) return error.ServerError;

    var rbuf: [8192]u8 = undefined;
    const r = resp.reader(&rbuf);

    var answer: std.ArrayList(u8) = .empty; // only the content (for history)
    errdefer answer.deinit(gpa);
    var in_think = false; // tracking dim state across deltas

    // SSE stream: "data: {json}" lines, ending with "data: [DONE]".
    while (true) {
        const line = r.takeDelimiterExclusive('\n') catch break;
        r.toss(1);
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const data = line["data: ".len..];
        if (std.mem.eql(u8, data, "[DONE]")) break;

        const d = parseDelta(gpa, data) catch continue;
        defer d.deinit(gpa);

        if (d.thinking.len > 0) {
            if (!in_think) {
                try out.writeAll("\x1b[2m"); // dim on; thinking
                in_think = true;
            }
            try out.writeAll(d.thinking);
            try out.flush();
        }
        if (d.content.len > 0) {
            if (in_think) {
                try out.writeAll("\x1b[0m\n"); // dim off, blank line before answer
                in_think = false;
            }
            try out.writeAll(d.content);
            try out.flush();
            try answer.appendSlice(gpa, d.content);
        }
    }
    if (in_think) try out.writeAll("\x1b[0m");
    return answer.toOwnedSlice(gpa);
}

fn buildRequest(gpa: std.mem.Allocator, msgs: []const Msg) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\"model\":\"zllama\",\"stream\":true,\"messages\":[");
    for (msgs, 0..) |m, i| {
        if (i != 0) try w.writeByte(',');
        try w.writeAll("{\"role\":\"");
        try writeJsonString(w, m.role);
        try w.writeAll("\",\"content\":\"");
        try writeJsonString(w, m.content);
        try w.writeAll("\"}");
    }
    try w.writeAll("]}");
    return gpa.dupe(u8, out.written());
}

const Delta = struct {
    content: []u8,
    thinking: []u8,
    fn deinit(self: Delta, gpa: std.mem.Allocator) void {
        gpa.free(self.content);
        gpa.free(self.thinking);
    }
};

/// Extract content + reasoning_content from one SSE delta chunk.
fn parseDelta(gpa: std.mem.Allocator, data: []const u8) !Delta {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, data, .{});
    defer parsed.deinit();
    var d: Delta = .{ .content = try gpa.dupe(u8, ""), .thinking = try gpa.dupe(u8, "") };
    const choices = parsed.value.object.get("choices") orelse return d;
    if (choices.array.items.len == 0) return d;
    const delta = choices.array.items[0].object.get("delta") orelse return d;
    if (delta.object.get("content")) |c| {
        if (c == .string) {
            gpa.free(d.content);
            d.content = try gpa.dupe(u8, c.string);
        }
    }
    if (delta.object.get("reasoning_content")) |t| {
        if (t == .string) {
            gpa.free(d.thinking);
            d.thinking = try gpa.dupe(u8, t.string);
        }
    }
    return d;
}

fn readLine(r: *std.Io.Reader) ![]const u8 {
    const line = try r.takeDelimiterExclusive('\n');
    r.toss(1); // takeDelimiterExclusive leaves the '\n'; drop it.
    return line;
}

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
