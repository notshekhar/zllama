const std = @import("std");

pub const Msg = struct { role: []const u8, content: []const u8 };

/// Which prompt format to build. Mirrors ollama's per-arch renderers.
pub const Kind = enum {
    fallback, // use llama.cpp's builtin/embedded template (handled by caller)
    gemma4,
    chatml, // qwen3/qwen2.5 and friends

    pub fn forArch(arch: []const u8) Kind {
        if (std.mem.startsWith(u8, arch, "gemma4")) return .gemma4;
        if (std.mem.startsWith(u8, arch, "qwen")) return .chatml;
        return .fallback;
    }
};

/// Build a prompt string for `kind`. The result is tokenized with
/// parse_special=true and add_bos=false (gemma4 emits its own <bos>).
/// Returns null for `.fallback` (caller should use the model's own template).
pub fn render(alloc: std.mem.Allocator, kind: Kind, msgs: []const Msg, think: bool) !?[]u8 {
    return switch (kind) {
        .fallback => null,
        .gemma4 => try renderGemma4(alloc, msgs, think),
        .chatml => try renderChatml(alloc, msgs, think),
    };
}

/// Gemma 4 chat format (see ollama model/renderers/gemma4.go):
///   <bos><|turn>system\n[<|think|>\n][system]<turn|>\n
///   <|turn>{role}\n{content}<turn|>\n ...
///   <|turn>model\n
/// `<|think|>` in the system turn is what actually enables reasoning output.
fn renderGemma4(alloc: std.mem.Allocator, msgs: []const Msg, think: bool) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    const w = &out.writer;

    try w.writeAll("<bos>");

    var sys: []const u8 = "";
    var start: usize = 0;
    if (msgs.len > 0 and std.mem.eql(u8, msgs[0].role, "system")) {
        sys = msgs[0].content;
        start = 1;
    }

    if (think or sys.len > 0) {
        try w.writeAll("<|turn>system\n");
        if (think) try w.writeAll("<|think|>\n");
        if (sys.len > 0) try w.writeAll(std.mem.trim(u8, sys, " \t\r\n"));
        try w.writeAll("<turn|>\n");
    }

    for (msgs[start..]) |m| {
        const role = if (std.mem.eql(u8, m.role, "assistant")) "model" else m.role;
        try w.print("<|turn>{s}\n{s}<turn|>\n", .{ role, m.content });
    }
    try w.writeAll("<|turn>model\n");

    return alloc.dupe(u8, out.written());
}

/// ChatML (qwen etc). qwen3 reasons by default; `/no_think` disables it.
fn renderChatml(alloc: std.mem.Allocator, msgs: []const Msg, think: bool) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    const w = &out.writer;

    for (msgs) |m| {
        try w.print("<|im_start|>{s}\n{s}", .{ m.role, m.content });
        if (!think and std.mem.eql(u8, m.role, "user")) try w.writeAll(" /no_think");
        try w.writeAll("<|im_end|>\n");
    }
    try w.writeAll("<|im_start|>assistant\n");
    return alloc.dupe(u8, out.written());
}
