const std = @import("std");
const rpc = @import("rpc.zig");
const net = std.Io.net;

const disc_port: u16 = 11436;
const rpc_port: u16 = 50052; // RPC worker port advertised to the mesh
const magic = "ZLLAMA1";
const query = "ZLLQUERY1"; // a `serve` asking who's out there
const broadcast_every_ms = 3000;
const peer_timeout_ms = 10000;

const Peer = struct {
    name: []u8,
    addr: []u8,
    cpus: u32,
    last_seen_ms: i64,
};

/// `zllama daemon` — joins the LAN mesh. Broadcasts presence over UDP and
/// listens for other daemons, maintaining a live peer table. This is the
/// substrate the (future) sharding/routing layer will sit on top of.
pub fn run(io: std.Io, gpa: std.mem.Allocator, log: *std.Io.Writer) !void {
    const now_ns: i64 = @truncate(std.Io.Timestamp.now(io, .real).nanoseconds);
    const seed: u64 = @as(u64, @bitCast(now_ns)) ^ (@as(u64, @intCast(std.c.getpid())) << 1);
    var prng = std.Random.DefaultPrng.init(seed);
    const self_id = prng.random().int(u64);

    var hbuf: [std.posix.HOST_NAME_MAX]u8 = undefined;
    const host = std.posix.gethostname(&hbuf) catch "node";
    const cpus = std.Thread.getCpuCount() catch 1;

    const bind_addr = try net.IpAddress.parse("0.0.0.0", disc_port);
    var sock = net.IpAddress.bind(&bind_addr, io, .{
        .mode = .dgram,
        .allow_broadcast = true,
    }) catch |err| {
        try log.print("daemon: cannot bind UDP :{d}: {s}\n", .{ disc_port, @errorName(err) });
        try log.print("  (another zllama daemon already running on this host?)\n", .{});
        try log.flush();
        return err;
    };
    defer sock.close(io);

    const bcast = try net.IpAddress.parse("255.255.255.255", disc_port);

    // Start the RPC worker in the background so this machine's GPU joins the
    // mesh automatically — no separate `worker` command needed.
    const worker = try std.Thread.spawn(.{}, rpc.workerThread, .{rpc_port});
    worker.detach();

    // payload: magic|id|host|cpus|rpc_port
    const payload = try std.fmt.allocPrint(gpa, "{s}|{x}|{s}|{d}|{d}", .{ magic, self_id, host, cpus, rpc_port });
    defer gpa.free(payload);

    var peers: std.AutoHashMap(u64, Peer) = .init(gpa);
    defer {
        var it = peers.valueIterator();
        while (it.next()) |p| {
            gpa.free(p.name);
            gpa.free(p.addr);
        }
        peers.deinit();
    }

    try log.print("\x1b[1mzllama daemon\x1b[0m  node {x}  ({s}, {d} cpus)\n", .{ self_id, host, cpus });
    try log.print("  • rpc worker  GPU exposed on :{d}\n", .{rpc_port});
    try log.print("  • discovery   UDP broadcast :{d}\n", .{disc_port});
    try log.print("  • announcing every {d}s, peer timeout {d}s\n\n", .{ broadcast_every_ms / 1000, peer_timeout_ms / 1000 });
    try log.print("  waiting for peers… (run `zllama serve <model>` on any node to shard)\n", .{});
    try log.flush();

    const recv_timeout: std.Io.Timeout = .{
        .duration = .{ .raw = std.Io.Duration.fromMilliseconds(1000), .clock = .awake },
    };
    var buf: [1024]u8 = undefined;
    var last_bcast_ms: i64 = 0;

    while (true) {
        const now_ms = nowMs(io);

        if (now_ms - last_bcast_ms >= broadcast_every_ms) {
            sock.send(io, &bcast, payload) catch {};
            last_bcast_ms = now_ms;
            try prune(gpa, &peers, now_ms, log);
        }

        const msg = sock.receiveTimeout(io, &buf, recv_timeout) catch |err| switch (err) {
            error.Timeout => continue,
            else => return err,
        };
        // A `serve` probe: reply directly so it learns our rpc endpoint.
        if (std.mem.startsWith(u8, msg.data, query)) {
            sock.send(io, &msg.from, payload) catch {};
            continue;
        }
        try handle(gpa, &peers, self_id, msg, now_ms, log);
    }
}

/// Used by `serve`: broadcast a probe and collect the RPC endpoints of every
/// daemon on the LAN (~1.5s). Returns "ip:rpc_port" strings; caller frees each
/// and the slice. Endpoint IP comes from the reply's source address.
pub fn discoverWorkers(io: std.Io, gpa: std.mem.Allocator) ![][:0]u8 {
    const any = try net.IpAddress.parse("0.0.0.0", 0);
    var sock = try net.IpAddress.bind(&any, io, .{ .mode = .dgram, .allow_broadcast = true });
    defer sock.close(io);

    const bcast = try net.IpAddress.parse("255.255.255.255", disc_port);
    sock.send(io, &bcast, query) catch {};

    var list: std.ArrayList([:0]u8) = .empty;
    errdefer {
        for (list.items) |e| gpa.free(e);
        list.deinit(gpa);
    }

    const slice_timeout: std.Io.Timeout = .{
        .duration = .{ .raw = std.Io.Duration.fromMilliseconds(300), .clock = .awake },
    };
    var buf: [1024]u8 = undefined;
    var tries: usize = 0;
    while (tries < 5) : (tries += 1) {
        const msg = sock.receiveTimeout(io, &buf, slice_timeout) catch break;
        var it = std.mem.splitScalar(u8, msg.data, '|');
        if (!std.mem.eql(u8, it.next() orelse "", magic)) continue;
        _ = it.next(); // id
        _ = it.next(); // host
        _ = it.next(); // cpus
        const rpc_port_s = it.next() orelse continue;

        var ab: [64]u8 = undefined;
        const from = try std.fmt.bufPrint(&ab, "{f}", .{msg.from});
        const ip = from[0 .. std.mem.lastIndexOfScalar(u8, from, ':') orelse from.len];
        if (std.mem.startsWith(u8, ip, "127.")) continue; // our own machine

        const ep = try std.fmt.allocPrintSentinel(gpa, "{s}:{s}", .{ ip, rpc_port_s }, 0);
        // dedup
        var dup = false;
        for (list.items) |e| {
            if (std.mem.eql(u8, e, ep)) dup = true;
        }
        if (dup) {
            gpa.free(ep);
        } else {
            try list.append(gpa, ep);
        }
    }
    return list.toOwnedSlice(gpa);
}

fn nowMs(io: std.Io) i64 {
    const ts = std.Io.Timestamp.now(io, .awake);
    return @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
}

fn handle(
    gpa: std.mem.Allocator,
    peers: *std.AutoHashMap(u64, Peer),
    self_id: u64,
    msg: net.IncomingMessage,
    now_ms: i64,
    log: *std.Io.Writer,
) !void {
    // payload: "ZLLAMA1|<id-hex>|<host>|<cpus>"
    var it = std.mem.splitScalar(u8, msg.data, '|');
    const m = it.next() orelse return;
    if (!std.mem.eql(u8, m, magic)) return;
    const id = std.fmt.parseInt(u64, it.next() orelse return, 16) catch return;
    if (id == self_id) return; // our own broadcast
    const name = it.next() orelse return;
    const cpus = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch 0;

    var addr_buf: [64]u8 = undefined;
    const addr_str = try std.fmt.bufPrint(&addr_buf, "{f}", .{msg.from});

    if (peers.getPtr(id)) |p| {
        p.last_seen_ms = now_ms; // refresh
        return;
    }

    const peer: Peer = .{
        .name = try gpa.dupe(u8, name),
        .addr = try gpa.dupe(u8, addr_str),
        .cpus = cpus,
        .last_seen_ms = now_ms,
    };
    try peers.put(id, peer);
    try log.print("  \x1b[32m+ peer joined\x1b[0m  {s} ({s}, {d} cpus)  [{d} total]\n", .{ peer.name, peer.addr, peer.cpus, peers.count() });
    try log.flush();
}

fn prune(
    gpa: std.mem.Allocator,
    peers: *std.AutoHashMap(u64, Peer),
    now_ms: i64,
    log: *std.Io.Writer,
) !void {
    var dead: [64]u64 = undefined;
    var n_dead: usize = 0;
    var it = peers.iterator();
    while (it.next()) |e| {
        if (now_ms - e.value_ptr.last_seen_ms > peer_timeout_ms and n_dead < dead.len) {
            dead[n_dead] = e.key_ptr.*;
            n_dead += 1;
        }
    }
    for (dead[0..n_dead]) |id| {
        if (peers.fetchRemove(id)) |kv| {
            try log.print("  \x1b[31m- peer left\x1b[0m    {s} ({s})  [{d} total]\n", .{ kv.value.name, kv.value.addr, peers.count() });
            gpa.free(kv.value.name);
            gpa.free(kv.value.addr);
        }
    }
    if (n_dead > 0) try log.flush();
}
