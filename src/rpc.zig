const std = @import("std");
const c = @import("llama");

/// Drop ggml/RPC chatter below WARN (per-connection logs etc.).
fn quietLog(level: c.ggml_log_level, text: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
    if (level >= c.GGML_LOG_LEVEL_WARN) std.debug.print("{s}", .{std.mem.span(text)});
}

/// Run as an RPC worker ("slave"): expose this machine's GPU/CPU to the mesh so
/// a main node can offload model layers here. Blocks until killed.
pub fn runWorker(host: []const u8, port: u16, log: *std.Io.Writer) !void {
    c.ggml_log_set(quietLog, null);
    c.ggml_backend_load_all();

    // Expose only real GPU devices (Metal/CUDA). NOT accelerators like BLAS,
    // which are compute helpers, not memory devices — offloading layers there
    // crashes the worker.
    var devices: [16]c.ggml_backend_dev_t = undefined;
    var n: usize = 0;
    const count = c.ggml_backend_dev_count();
    var i: usize = 0;
    while (i < count and n < devices.len) : (i += 1) {
        const dev = c.ggml_backend_dev_get(i);
        if (c.ggml_backend_dev_type(dev) == c.GGML_BACKEND_DEVICE_TYPE_GPU) {
            devices[n] = dev;
            n += 1;
        }
    }
    if (n == 0) {
        const cpu = c.ggml_backend_dev_by_type(c.GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu != null) {
            devices[0] = cpu;
            n = 1;
        }
    }
    if (n == 0) return error.NoDevices;

    var ep_buf: [128]u8 = undefined;
    const endpoint = try std.fmt.bufPrintZ(&ep_buf, "{s}:{d}", .{ host, port });

    try log.print("\x1b[1mzllama rpc-worker\x1b[0m  exposing {d} device(s)\n", .{n});
    var d: usize = 0;
    while (d < n) : (d += 1) {
        var free: usize = 0;
        var total: usize = 0;
        c.ggml_backend_dev_memory(devices[d], &free, &total);
        try log.print("  • {s}  ({d} MiB free / {d} MiB)\n", .{
            std.mem.span(c.ggml_backend_dev_name(devices[d])),
            free / (1024 * 1024),
            total / (1024 * 1024),
        });
    }
    try log.print("  ✓ listening  {s}   (main node: zllama serve <model> --rpc {s})\n\n", .{ endpoint, endpoint });
    try log.flush();

    const n_threads = std.Thread.getCpuCount() catch 4;
    // Blocks serving RPC requests.
    c.ggml_backend_rpc_start_server(endpoint.ptr, null, n_threads, n, &devices);
}

/// Worker entry for a background thread (started by the daemon). Same as
/// runWorker but logs via std.debug (no Io writer available off the main loop).
pub fn workerThread(port: u16) void {
    runWorkerQuiet("0.0.0.0", port) catch |err| {
        std.debug.print("zllama: rpc worker failed: {s}\n", .{@errorName(err)});
    };
}

fn runWorkerQuiet(host: []const u8, port: u16) !void {
    c.ggml_log_set(quietLog, null);
    c.ggml_backend_load_all();
    var devices: [16]c.ggml_backend_dev_t = undefined;
    var n: usize = 0;
    const count = c.ggml_backend_dev_count();
    var i: usize = 0;
    while (i < count and n < devices.len) : (i += 1) {
        const dev = c.ggml_backend_dev_get(i);
        if (c.ggml_backend_dev_type(dev) == c.GGML_BACKEND_DEVICE_TYPE_GPU) {
            devices[n] = dev;
            n += 1;
        }
    }
    if (n == 0) {
        const cpu = c.ggml_backend_dev_by_type(c.GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu != null) {
            devices[0] = cpu;
            n = 1;
        }
    }
    if (n == 0) return error.NoDevices;

    var ep_buf: [128]u8 = undefined;
    const endpoint = try std.fmt.bufPrintZ(&ep_buf, "{s}:{d}", .{ host, port });
    const n_threads = std.Thread.getCpuCount() catch 4;
    c.ggml_backend_rpc_start_server(endpoint.ptr, null, n_threads, n, &devices);
}

/// On the main node: register remote RPC workers as devices so the next model
/// load is sharded across them (+ the local GPU). Call before Model.load.
pub fn registerServers(endpoints: []const [:0]const u8, log: *std.Io.Writer) !void {
    c.ggml_backend_load_all();
    for (endpoints) |ep| {
        const reg = c.ggml_backend_rpc_add_server(ep.ptr);
        if (reg == null) {
            try log.print("  ✗ rpc worker unreachable: {s}\n", .{ep});
            try log.flush();
            return error.RpcServerUnreachable;
        }
        c.ggml_backend_register(reg);

        var free: usize = 0;
        var total: usize = 0;
        c.ggml_backend_rpc_get_device_memory(ep.ptr, 0, &free, &total);
        try log.print("  • rpc worker      {s}  ({d} MiB free)\n", .{ ep, free / (1024 * 1024) });
    }
    try log.flush();
}
