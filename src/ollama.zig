const std = @import("std");

pub const Error = error{
    HomeNotSet,
    ManifestNotFound,
    NoModelLayer,
    BlobNotFound,
};

/// Resolve a `run` argument to a GGUF path.
///
/// Order:
///   1. If `arg` is an existing file on disk, use it as-is.
///   2. Otherwise treat `arg` as an ollama model name (e.g. "qwen2.5:0.5b")
///      and look up its model blob in ollama's store.
///
/// Returns a NUL-terminated absolute path; caller frees with `alloc`.
pub fn resolve(io: std.Io, alloc: std.mem.Allocator, arg: []const u8) ![:0]u8 {
    // 1. Direct file path.
    if (fileExists(io, arg)) return alloc.dupeZ(u8, arg);

    // 2. Ollama model name.
    return resolveOllama(io, alloc, arg);
}

fn fileExists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

fn homeDir() ?[]const u8 {
    const h = std.c.getenv("HOME") orelse return null;
    return std.mem.span(h);
}

/// Look up `name[:tag]` in ~/.ollama and return the model blob path.
fn resolveOllama(io: std.Io, alloc: std.mem.Allocator, name: []const u8) ![:0]u8 {
    const home = homeDir() orelse return Error.HomeNotSet;

    // Split "model:tag"; default tag "latest", default namespace "library".
    var model = name;
    var tag: []const u8 = "latest";
    if (std.mem.lastIndexOfScalar(u8, name, ':')) |i| {
        model = name[0..i];
        tag = name[i + 1 ..];
    }

    const manifest_path = try std.fmt.allocPrint(
        alloc,
        "{s}/.ollama/models/manifests/registry.ollama.ai/library/{s}/{s}",
        .{ home, model, tag },
    );
    defer alloc.free(manifest_path);

    const data = std.Io.Dir.cwd().readFileAlloc(io, manifest_path, alloc, .limited(1 << 20)) catch
        return Error.ManifestNotFound;
    defer alloc.free(data);

    const digest = try modelDigest(alloc, data);
    defer alloc.free(digest);

    // "sha256:abc..." -> blob filename "sha256-abc..."
    const blob_name = try alloc.dupe(u8, digest);
    defer alloc.free(blob_name);
    if (std.mem.indexOfScalar(u8, blob_name, ':')) |i| blob_name[i] = '-';

    const blob_path = try std.fmt.allocPrintSentinel(
        alloc,
        "{s}/.ollama/models/blobs/{s}",
        .{ home, blob_name },
        0,
    );
    errdefer alloc.free(blob_path);

    if (!fileExists(io, blob_path)) return Error.BlobNotFound;
    return blob_path;
}

/// Parse the manifest JSON and return the digest of the model layer.
fn modelDigest(alloc: std.mem.Allocator, json: []const u8) ![]u8 {
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json, .{});
    defer parsed.deinit();

    const layers = parsed.value.object.get("layers") orelse return Error.NoModelLayer;
    for (layers.array.items) |layer| {
        const mt = layer.object.get("mediaType") orelse continue;
        if (std.mem.eql(u8, mt.string, "application/vnd.ollama.image.model")) {
            const digest = layer.object.get("digest") orelse continue;
            return alloc.dupe(u8, digest.string);
        }
    }
    return Error.NoModelLayer;
}
