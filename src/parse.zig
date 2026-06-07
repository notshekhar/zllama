const std = @import("std");

/// Which output grammar a model uses for reasoning. Mirrors ollama's per-arch
/// parsers (model/parsers/*.go).
pub const Kind = enum {
    plain, // no thinking markers
    gemma4, // <|channel>thought\n …think… <channel|> …answer
    qwen, // <think> …think… </think> …answer

    pub fn forArch(arch: []const u8) Kind {
        if (std.mem.startsWith(u8, arch, "gemma4")) return .gemma4;
        if (std.mem.startsWith(u8, arch, "qwen3")) return .qwen; // qwen3, qwen35
        return .plain;
    }

    fn openTag(self: Kind) []const u8 {
        return switch (self) {
            .gemma4 => "<|channel>",
            .qwen => "<think>",
            .plain => "",
        };
    }
    fn closeTag(self: Kind) []const u8 {
        return switch (self) {
            .gemma4 => "<channel|>",
            .qwen => "</think>",
            .plain => "",
        };
    }
};

/// Text produced by one feed(): the slices live in the parser's scratch buffers
/// and are valid only until the next feed()/finish() call.
pub const Out = struct {
    content: []const u8 = "",
    thinking: []const u8 = "",
};

const State = enum { content, thinking };

/// Streaming reasoning parser. Splits a token stream into answer `content` and
/// `thinking`, stripping the markers. Handles markers split across feeds via a
/// hold-back buffer (same approach as ollama's overlap()).
pub const Parser = struct {
    kind: Kind,
    gpa: std.mem.Allocator,
    state: State = .content,
    buf: std.ArrayList(u8) = .empty, // unprocessed tail (may hold a partial marker)
    needs_name_strip: bool = false, // gemma4: drop "thought\n" after open
    content: std.ArrayList(u8) = .empty, // scratch, reset each feed
    thinking: std.ArrayList(u8) = .empty,

    pub fn init(gpa: std.mem.Allocator, kind: Kind) Parser {
        return .{ .kind = kind, .gpa = gpa };
    }

    pub fn deinit(self: *Parser) void {
        self.buf.deinit(self.gpa);
        self.content.deinit(self.gpa);
        self.thinking.deinit(self.gpa);
    }

    pub fn feed(self: *Parser, piece: []const u8) !Out {
        self.content.clearRetainingCapacity();
        self.thinking.clearRetainingCapacity();
        try self.buf.appendSlice(self.gpa, piece);
        try self.run(false);
        return .{ .content = self.content.items, .thinking = self.thinking.items };
    }

    pub fn finish(self: *Parser) !Out {
        self.content.clearRetainingCapacity();
        self.thinking.clearRetainingCapacity();
        try self.run(true);
        // Flush whatever is left as content/thinking depending on state.
        if (self.buf.items.len > 0) {
            try self.emit(self.buf.items);
            self.buf.clearRetainingCapacity();
        }
        return .{ .content = self.content.items, .thinking = self.thinking.items };
    }

    fn emit(self: *Parser, text: []const u8) !void {
        switch (self.state) {
            .content => try self.content.appendSlice(self.gpa, text),
            .thinking => try self.thinking.appendSlice(self.gpa, text),
        }
    }

    fn run(self: *Parser, done: bool) !void {
        if (self.kind == .plain) {
            try self.emit(self.buf.items);
            self.buf.clearRetainingCapacity();
            return;
        }
        const open = self.kind.openTag();
        const close = self.kind.closeTag();

        var i: usize = 0;
        while (i < self.buf.items.len) {
            const rem = self.buf.items[i..];

            // gemma4: after the open tag the channel name ("thought\n") is dropped.
            if (self.needs_name_strip) {
                if (std.mem.startsWith(u8, rem, "thought\n")) {
                    i += "thought\n".len;
                    self.needs_name_strip = false;
                    continue;
                } else if (!done and isPrefixOf(rem, "thought\n")) {
                    break; // wait for more
                } else {
                    self.needs_name_strip = false; // different/absent name
                }
            }

            const tag = if (self.state == .content) open else close;
            if (std.mem.startsWith(u8, rem, tag)) {
                i += tag.len;
                if (self.state == .content) {
                    self.state = .thinking;
                    if (self.kind == .gemma4) self.needs_name_strip = true;
                } else {
                    self.state = .content;
                }
                continue;
            }
            if (!done and isPrefixOf(rem, tag)) break; // partial marker at tail

            try self.emit(rem[0..1]);
            i += 1;
        }
        // Keep the unconsumed tail (possible partial marker).
        const keep = self.buf.items.len - i;
        std.mem.copyForwards(u8, self.buf.items[0..keep], self.buf.items[i..]);
        self.buf.shrinkRetainingCapacity(keep);
    }
};

/// True if `s` is a non-empty proper prefix of `tag`.
fn isPrefixOf(s: []const u8, tag: []const u8) bool {
    if (s.len == 0 or s.len >= tag.len) return false;
    return std.mem.eql(u8, s, tag[0..s.len]);
}
