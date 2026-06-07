const std = @import("std");
// Translated llama.h, produced by b.addTranslateC in build.zig.
const c = @import("llama");

pub const Error = error{
    LoadModelFailed,
    CreateContextFailed,
    TokenizeFailed,
    DecodeFailed,
};

/// One loaded model + its inference context. Thin wrapper over libllama.
pub const Model = struct {
    model: *c.llama_model,
    ctx: *c.llama_context,
    vocab: *const c.llama_vocab,
    sampler: *c.llama_sampler,

    pub const Options = struct {
        /// Layers to offload to GPU. -1 = all (Metal on mac).
        n_gpu_layers: i32 = -1,
        /// Context window. 0 = take from model.
        n_ctx: u32 = 4096,
        /// Sampling temperature. 0 = greedy.
        temp: f32 = 0.8,
        seed: u32 = 0xFFFFFFFF, // LLAMA_DEFAULT_SEED
    };

    /// llama.cpp/ggml are very chatty (per-kernel Metal compile logs). Drop
    /// anything below WARN so stdout stays clean for generated text.
    fn quietLog(level: c.ggml_log_level, text: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
        if (level >= c.GGML_LOG_LEVEL_WARN) {
            std.debug.print("{s}", .{std.mem.span(text)});
        }
    }

    /// Call once per process before loading any model.
    pub fn initBackend() void {
        c.llama_log_set(quietLog, null);
        c.ggml_log_set(quietLog, null);
        c.ggml_backend_load_all(); // register all backends incl. RPC
        c.llama_backend_init();
    }

    pub fn deinitBackend() void {
        c.llama_backend_free();
    }

    pub fn load(path: [:0]const u8, opts: Options) Error!Model {
        var mparams = c.llama_model_default_params();
        mparams.n_gpu_layers = opts.n_gpu_layers;

        const model = c.llama_model_load_from_file(path.ptr, mparams) orelse
            return Error.LoadModelFailed;
        errdefer c.llama_model_free(model);

        const vocab = c.llama_model_get_vocab(model) orelse
            return Error.LoadModelFailed;

        var cparams = c.llama_context_default_params();
        cparams.n_ctx = opts.n_ctx;
        cparams.n_batch = opts.n_ctx;

        const ctx = c.llama_init_from_model(model, cparams) orelse
            return Error.CreateContextFailed;
        errdefer c.llama_free(ctx);

        // Build a small sampler chain: temp + dist, or greedy if temp == 0.
        const sparams = c.llama_sampler_chain_default_params();
        const sampler = c.llama_sampler_chain_init(sparams).?;
        if (opts.temp <= 0.0) {
            c.llama_sampler_chain_add(sampler, c.llama_sampler_init_greedy());
        } else {
            c.llama_sampler_chain_add(sampler, c.llama_sampler_init_top_k(40));
            c.llama_sampler_chain_add(sampler, c.llama_sampler_init_top_p(0.95, 1));
            c.llama_sampler_chain_add(sampler, c.llama_sampler_init_temp(opts.temp));
            c.llama_sampler_chain_add(sampler, c.llama_sampler_init_dist(opts.seed));
        }

        return .{ .model = model, .ctx = ctx, .vocab = vocab, .sampler = sampler };
    }

    pub fn deinit(self: *Model) void {
        c.llama_sampler_free(self.sampler);
        c.llama_free(self.ctx);
        c.llama_model_free(self.model);
    }

    fn tokenize(self: *Model, alloc: std.mem.Allocator, text: []const u8, add_bos: bool) ![]c.llama_token {
        // First call with negative return tells us the count.
        const n_neg = c.llama_tokenize(self.vocab, text.ptr, @intCast(text.len), null, 0, add_bos, true);
        const n: usize = @intCast(-n_neg);
        const toks = try alloc.alloc(c.llama_token, n);
        const got = c.llama_tokenize(self.vocab, text.ptr, @intCast(text.len), toks.ptr, @intCast(n), add_bos, true);
        if (got < 0) return Error.TokenizeFailed;
        return toks[0..@intCast(got)];
    }

    fn pieceToBuf(self: *Model, token: c.llama_token, buf: []u8) []const u8 {
        // special=false: don't render control tokens (<|channel|> etc.) as text.
        const n = c.llama_token_to_piece(self.vocab, token, buf.ptr, @intCast(buf.len), 0, true);
        if (n < 0) return "";
        return buf[0..@intCast(n)];
    }

    /// Generate from `prompt`. Each decoded piece is passed to `sink.emit(piece)`
    /// as soon as it is produced (so callers can stream or collect). `add_bos`
    /// should be true for a fresh sequence. Returns the number of tokens generated.
    pub fn generate(
        self: *Model,
        alloc: std.mem.Allocator,
        prompt: []const u8,
        max_tokens: usize,
        add_bos: bool,
        sink: anytype,
    ) !usize {
        const toks = try self.tokenize(alloc, prompt, add_bos);
        defer alloc.free(toks);

        var batch = c.llama_batch_get_one(toks.ptr, @intCast(toks.len));

        var piece_buf: [256]u8 = undefined;
        var n_generated: usize = 0;
        var cur_token: c.llama_token = 0;

        while (n_generated < max_tokens) {
            if (c.llama_decode(self.ctx, batch) != 0) return Error.DecodeFailed;

            cur_token = c.llama_sampler_sample(self.sampler, self.ctx, -1);
            if (c.llama_vocab_is_eog(self.vocab, cur_token)) break;

            const piece = self.pieceToBuf(cur_token, &piece_buf);
            try sink.emit(piece);
            n_generated += 1;

            // Feed sampled token back as the next single-token batch.
            batch = c.llama_batch_get_one(&cur_token, 1);
        }
        return n_generated;
    }

    /// Drop the KV cache so the next generate() starts from a clean sequence.
    pub fn clearMemory(self: *Model) void {
        c.llama_memory_clear(c.llama_get_memory(self.ctx), true);
    }

    pub const ChatMsg = struct { role: []const u8, content: []const u8 };

    /// Render `msgs` with the model's built-in chat template into a prompt
    /// string. `add_ass` appends the assistant turn opener. Caller frees result.
    /// Read a model metadata string value (e.g. "general.architecture").
    fn metaStr(self: *Model, key: [:0]const u8, buf: []u8) []const u8 {
        const n = c.llama_model_meta_val_str(self.model, key.ptr, buf.ptr, buf.len);
        if (n < 0) return "";
        return buf[0..@intCast(n)];
    }

    fn metaExists(self: *Model, key: [:0]const u8) bool {
        var tmp: [8]u8 = undefined;
        return c.llama_model_meta_val_str(self.model, key.ptr, &tmp, tmp.len) >= 0;
    }

    /// Model architecture string, e.g. "gemma4", "qwen35", "llama".
    pub fn archName(self: *Model, buf: []u8) []const u8 {
        return self.metaStr("general.architecture", buf);
    }

    /// What the model can do, inferred from gguf metadata + arch (mirrors
    /// ollama's capability detection).
    pub const Caps = struct {
        completion: bool = true,
        embedding: bool = false,
        vision: bool = false,
        tools: bool = false,
        thinking: bool = false,
    };

    pub fn capabilities(self: *Model) Caps {
        var abuf: [64]u8 = undefined;
        const arch = self.archName(&abuf);

        var kbuf: [96]u8 = undefined;
        const pooling = std.fmt.bufPrintZ(&kbuf, "{s}.pooling_type", .{arch}) catch "pooling_type";
        const embedding = self.metaExists(pooling);

        var vbuf: [96]u8 = undefined;
        const vkey = std.fmt.bufPrintZ(&vbuf, "{s}.vision.block_count", .{arch}) catch "vision.block_count";
        const vision = self.metaExists(vkey) or self.metaExists("clip.has_vision_encoder");

        const tmpl = c.llama_model_chat_template(self.model, null);
        const tmpl_s: []const u8 = if (tmpl) |t| std.mem.span(t) else "";
        const tools = std.mem.indexOf(u8, tmpl_s, "tool") != null;

        const known_think = std.mem.startsWith(u8, arch, "gemma4") or std.mem.startsWith(u8, arch, "qwen3");
        const thinking = known_think or std.mem.indexOf(u8, tmpl_s, "<think>") != null;

        return .{
            .completion = !embedding,
            .embedding = embedding,
            .vision = vision,
            .tools = tools,
            .thinking = thinking,
        };
    }

    /// Pick a builtin llama.cpp chat-template name based on the model arch.
    /// Used when the model's own template isn't one llama.cpp can apply.
    fn fallbackTemplateName(self: *Model) [:0]const u8 {
        var buf: [64]u8 = undefined;
        const arch = self.metaStr("general.architecture", &buf);
        if (std.mem.startsWith(u8, arch, "gemma")) return "gemma";
        if (std.mem.startsWith(u8, arch, "phi")) return "phi3";
        if (std.mem.startsWith(u8, arch, "llama")) return "llama3";
        return "chatml"; // qwen and most others
    }

    pub fn applyTemplate(
        self: *Model,
        alloc: std.mem.Allocator,
        msgs: []const ChatMsg,
        add_ass: bool,
    ) ![]u8 {
        var tmpl = c.llama_model_chat_template(self.model, null); // null = default
        // If the model has no usable embedded template, fall back to the
        // builtin matching its architecture (gemma/llama3/phi3/chatml).
        if (tmpl == null) tmpl = self.fallbackTemplateName().ptr;

        // llama_chat_message wants NUL-terminated role/content.
        const cmsgs = try alloc.alloc(c.llama_chat_message, msgs.len);
        defer alloc.free(cmsgs);
        for (msgs, 0..) |m, i| {
            cmsgs[i] = .{
                .role = (try alloc.dupeZ(u8, m.role)).ptr,
                .content = (try alloc.dupeZ(u8, m.content)).ptr,
            };
        }
        defer for (cmsgs) |cm| {
            alloc.free(std.mem.span(cm.role));
            alloc.free(std.mem.span(cm.content));
        };

        // Two-call pattern: size, then fill. If llama.cpp can't apply the
        // model's embedded template (returns <0; it has no jinja parser), retry
        // once with the arch-matched builtin name.
        var buf = try alloc.alloc(u8, 4096);
        errdefer alloc.free(buf);
        var n = c.llama_chat_apply_template(tmpl, cmsgs.ptr, msgs.len, add_ass, buf.ptr, @intCast(buf.len));
        if (n < 0) {
            tmpl = self.fallbackTemplateName().ptr;
            n = c.llama_chat_apply_template(tmpl, cmsgs.ptr, msgs.len, add_ass, buf.ptr, @intCast(buf.len));
            if (n < 0) return Error.TokenizeFailed;
        }
        if (@as(usize, @intCast(n)) > buf.len) {
            buf = try alloc.realloc(buf, @intCast(n));
            n = c.llama_chat_apply_template(tmpl, cmsgs.ptr, msgs.len, add_ass, buf.ptr, @intCast(buf.len));
            if (n < 0) return Error.TokenizeFailed;
        }
        return alloc.realloc(buf, @intCast(n));
    }
};
