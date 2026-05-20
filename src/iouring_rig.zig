//! io_uring throughput rig (Phase 1: single ring baseline).
//!
//! One server worker with its own io_uring; multi-shot accept where
//! available, single-shot recv/send. M client threads with sync sockets,
//! K connections each, send/recv loop on loopback. Measures total
//! req/resp throughput over a fixed duration.
//!
//! Build:  `zig build iouring-rig`
//!
//! Phase 1's purpose is to nail the single-ring ceiling for echo-like
//! workloads. If we hit 200k+ req/s on this hardware, the threading
//! model's I/O layer is not the bottleneck for the doc's 300k tps
//! target. Phases 2-4 build on this.

const std = @import("std");
const linux = std.os.linux;
const IoUring = linux.IoUring;

const REQ_SIZE: usize = 16;
const RESP_SIZE: usize = 16;
const RING_ENTRIES: u16 = 2048;
const NUM_SERVER_WORKERS: usize = 8;
const NUM_CLIENT_THREADS: usize = 256;
const CONNS_PER_THREAD: usize = 4; // 1024 total conns, max client parallelism
const DURATION_NS: u64 = 3 * std.time.ns_per_s;

// Buffer ring config for multi-shot recv.
const BUF_SIZE: u32 = 64;
const BUF_COUNT: u16 = 1024;
const BUF_GROUP_ID: u16 = 1;

// Connection slab: O(1) array lookup instead of AutoHashMap. user_data
// carries the slot index instead of the fd; conns[slot].fd has the kernel fd.
const MAX_CONNS_PER_WORKER: usize = 4096;

// Split-simulator: periodically rendezvous all server workers at a barrier
// to simulate a hot-tenant split mobilization. SPLIT_HZ = 0 disables.
// SPLIT_WORK_NS controls the cost of the simulated cooperative work
// (spin while all workers wait).
const SPLIT_HZ: u64 = 0; // overridden via SPLIT_HZ_OVERRIDE if non-zero
const SPLIT_WORK_NS: u64 = 1_000_000; // 1ms simulated parallel split work

// Mellor-Crummey/Scott sense-reversing spin barrier (matches the one in
// src/bench.zig). Each caller owns a local sense bool; flipping it
// alternates with the global sense. Last arriver resets count and
// publishes sense; others spin on acquire-load.
const SplitBarrier = struct {
    target: usize,
    count: std.atomic.Value(usize),
    sense: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    fn init(target: usize) SplitBarrier {
        return .{
            .target = target,
            .count = std.atomic.Value(usize).init(target),
        };
    }

    fn wait(self: *SplitBarrier, local_sense: *bool) void {
        local_sense.* = !local_sense.*;
        const my_sense = local_sense.*;
        const prev = self.count.fetchSub(1, .acq_rel);
        if (prev == 1) {
            self.count.store(self.target, .release);
            self.sense.store(my_sense, .release);
        } else {
            while (self.sense.load(.acquire) != my_sense) {
                std.atomic.spinLoopHint();
            }
        }
    }
};

// Shared state: split generation. Workers compare against their last-seen
// value; mismatch means a split is pending → join barrier.
var split_gen: std.atomic.Value(u64) = std.atomic.Value(u64).init(0);
var split_barrier: SplitBarrier = SplitBarrier.init(1); // patched in main

fn spin(ns: u64) void {
    if (ns == 0) return;
    var t = std.time.Timer.start() catch return;
    while (t.read() < ns) {}
}

const Op = enum(u32) { accept, recv, send };

inline fn ud(op: Op, fd: i32) u64 {
    return (@as(u64, @intFromEnum(op)) << 32) | @as(u64, @as(u32, @bitCast(fd)));
}
inline fn op_of(d: u64) Op {
    return @enumFromInt(@as(u32, @truncate(d >> 32)));
}
inline fn fd_of(d: u64) i32 {
    return @bitCast(@as(u32, @truncate(d)));
}

const ConnState = struct {
    fd: i32 = -1, // -1 = slot unused
    tx: [RESP_SIZE]u8 = [_]u8{'O'} ** RESP_SIZE,
};

fn make_listen(target_port: u16) !struct { fd: i32, port: u16 } {
    const sock = try std.posix.socket(linux.AF.INET, linux.SOCK.STREAM, linux.IPPROTO.TCP);
    errdefer std.posix.close(sock);
    const one: c_int = 1;
    try std.posix.setsockopt(sock, linux.SOL.SOCKET, linux.SO.REUSEPORT, std.mem.asBytes(&one));
    try std.posix.setsockopt(sock, linux.SOL.SOCKET, linux.SO.REUSEADDR, std.mem.asBytes(&one));
    var addr = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = std.mem.nativeToBig(u16, target_port),
        .addr = std.mem.nativeToBig(u32, 0x7F000001),
        .zero = [_]u8{0} ** 8,
    };
    try std.posix.bind(sock, @ptrCast(&addr), @sizeOf(@TypeOf(addr)));
    var len: linux.socklen_t = @sizeOf(@TypeOf(addr));
    try std.posix.getsockname(sock, @ptrCast(&addr), &len);
    try std.posix.listen(sock, 1024);
    return .{ .fd = sock, .port = std.mem.bigToNative(u16, addr.port) };
}

fn server_worker(port: u16, counter: *std.atomic.Value(u64), stop: *std.atomic.Value(bool)) !void {
    // Each worker creates its OWN listen socket on the same port via
    // SO_REUSEPORT; kernel distributes incoming connections across them
    // (BPF hash by 4-tuple). This is the standard way to scale io_uring
    // accept across rings.
    const listen = try make_listen(port);
    defer std.posix.close(listen.fd);
    const listen_fd = listen.fd;
    // SQPOLL: kernel polls the SQ ring; submit() is just a memory write,
    // no io_uring_enter syscall on the hot path. Kernel thread costs one
    // core when active. sq_thread_idle = 100ms so it sleeps quickly when
    // we're idle.
    var params: linux.io_uring_params = std.mem.zeroes(linux.io_uring_params);
    params.flags = linux.IORING_SETUP_SQPOLL;
    params.sq_thread_idle = 100;
    var ring = try IoUring.init_params(RING_ENTRIES, &params);
    defer ring.deinit();

    // Buffer ring for multi-shot recv. Kernel picks a buffer when data
    // arrives; we return it via buf_group.put after processing.
    var buf_group = try IoUring.BufferGroup.init(
        &ring,
        std.heap.c_allocator,
        BUF_GROUP_ID,
        BUF_SIZE,
        BUF_COUNT,
    );
    defer buf_group.deinit(std.heap.c_allocator);

    // Array-slab connection table. user_data carries slot index for
    // recv/send; conns[slot].fd is the kernel fd. O(1) lookup, no hash
    // misses on the hot path.
    var conns: [MAX_CONNS_PER_WORKER]ConnState = [_]ConnState{.{}} ** MAX_CONNS_PER_WORKER;
    var free_slots = try std.ArrayListUnmanaged(u16).initCapacity(std.heap.c_allocator, MAX_CONNS_PER_WORKER);
    defer free_slots.deinit(std.heap.c_allocator);
    var i: u16 = MAX_CONNS_PER_WORKER;
    while (i > 0) {
        i -= 1;
        free_slots.appendAssumeCapacity(i);
    }

    var accept_addr: linux.sockaddr = undefined;
    var accept_len: linux.socklen_t = @sizeOf(linux.sockaddr);

    {
        const sqe = try ring.get_sqe();
        sqe.prep_multishot_accept(listen_fd, &accept_addr, &accept_len, 0);
        sqe.user_data = ud(.accept, listen_fd);
    }
    _ = try ring.submit();

    var cqes_buf: [64]linux.io_uring_cqe = undefined;
    var local_sense: bool = false;
    var my_split_gen: u64 = 0;
    while (!stop.load(.acquire)) {
        // Check for pending split. If gen advanced, join barrier with peers,
        // do simulated split work, then resume normal CQE processing.
        const cur_gen = split_gen.load(.acquire);
        if (cur_gen != my_split_gen) {
            my_split_gen = cur_gen;
            split_barrier.wait(&local_sense);
            // Cooperative simulated split work: every worker spins together.
            spin(SPLIT_WORK_NS);
            split_barrier.wait(&local_sense);
        }
        _ = ring.submit() catch {};
        const n = ring.copy_cqes(&cqes_buf, 0) catch 0;
        if (n == 0) {
            std.atomic.spinLoopHint();
            continue;
        }
        for (cqes_buf[0..n]) |cqe| {
            const op = op_of(cqe.user_data);
            const fd = fd_of(cqe.user_data);
            switch (op) {
                .accept => {
                    if (cqe.res >= 0) {
                        const new_fd: i32 = cqe.res;
                        if (free_slots.pop()) |slot| {
                            conns[slot].fd = new_fd;
                            _ = try buf_group.recv_multishot(ud(.recv, @intCast(slot)), new_fd, 0);
                        } else {
                            // Slab full — close the conn.
                            std.posix.close(new_fd);
                        }
                    }
                    if (cqe.flags & linux.IORING_CQE_F_MORE == 0) {
                        const acc_sqe = try ring.get_sqe();
                        acc_sqe.prep_multishot_accept(listen_fd, &accept_addr, &accept_len, 0);
                        acc_sqe.user_data = ud(.accept, listen_fd);
                    }
                },
                .recv => {
                    const slot: u16 = @intCast(fd); // fd field of user_data is the slot here
                    if (cqe.res <= 0) {
                        const conn_fd = conns[slot].fd;
                        if (conn_fd != -1) {
                            std.posix.close(conn_fd);
                            conns[slot].fd = -1;
                            free_slots.appendAssumeCapacity(slot);
                        }
                        continue;
                    }
                    const c = &conns[slot];
                    if (c.fd == -1) {
                        buf_group.put(cqe) catch {};
                        continue;
                    }
                    buf_group.put(cqe) catch {};
                    const sqe = try ring.get_sqe();
                    sqe.prep_send(c.fd, &c.tx, 0);
                    // IOSQE_CQE_SKIP_SUCCESS: kernel suppresses the CQE
                    // for a successful send. We still get a CQE if it errors.
                    sqe.flags |= linux.IOSQE_CQE_SKIP_SUCCESS;
                    sqe.user_data = ud(.send, @intCast(slot));
                    // Count at submit (assumes send succeeds; under sustained
                    // load this is accurate).
                    _ = counter.fetchAdd(1, .monotonic);
                    if (cqe.flags & linux.IORING_CQE_F_MORE == 0) {
                        _ = try buf_group.recv_multishot(ud(.recv, @intCast(slot)), c.fd, 0);
                    }
                },
                .send => {
                    // Only fires on error (SKIP_SUCCESS suppresses success).
                    const slot: u16 = @intCast(fd);
                    if (cqe.res < 0) {
                        const conn_fd = conns[slot].fd;
                        if (conn_fd != -1) {
                            std.posix.close(conn_fd);
                            conns[slot].fd = -1;
                            free_slots.appendAssumeCapacity(slot);
                        }
                    }
                },
            }
        }
        if (n > 0) _ = ring.submit() catch {};
    }
}

fn client_thread(port: u16, num_conns: usize, stop: *std.atomic.Value(bool)) !void {
    const alloc = std.heap.c_allocator;
    const conns = try alloc.alloc(i32, num_conns);
    defer alloc.free(conns);

    for (conns) |*c| {
        c.* = try std.posix.socket(linux.AF.INET, linux.SOCK.STREAM, linux.IPPROTO.TCP);
        // RCVTIMEO so clients don't block in recv after server stops.
        // 50ms is long enough to never trigger under load, short enough
        // that shutdown is bounded.
        const tv = linux.timeval{ .sec = 0, .usec = 50_000 };
        try std.posix.setsockopt(c.*, linux.SOL.SOCKET, linux.SO.RCVTIMEO, std.mem.asBytes(&tv));
        const addr = linux.sockaddr.in{
            .family = linux.AF.INET,
            .port = std.mem.nativeToBig(u16, port),
            .addr = std.mem.nativeToBig(u32, 0x7F000001),
            .zero = [_]u8{0} ** 8,
        };
        try std.posix.connect(c.*, @ptrCast(&addr), @sizeOf(@TypeOf(addr)));
    }
    defer for (conns) |c| std.posix.close(c);

    var req: [REQ_SIZE]u8 = [_]u8{'R'} ** REQ_SIZE;
    var resp: [RESP_SIZE]u8 = undefined;
    while (!stop.load(.acquire)) {
        for (conns) |c| {
            _ = std.posix.send(c, &req, 0) catch return;
            _ = std.posix.recv(c, &resp, 0) catch return;
        }
    }
}

fn split_injector(split_hz: u64, stop: *std.atomic.Value(bool)) void {
    if (split_hz == 0) return;
    const interval_ns = std.time.ns_per_s / split_hz;
    while (!stop.load(.acquire)) {
        std.Thread.sleep(interval_ns);
        if (stop.load(.acquire)) break;
        _ = split_gen.fetchAdd(1, .release);
    }
}

fn run_once(alloc: std.mem.Allocator, port: u16, split_hz: u64) !u64 {
    var counter = std.atomic.Value(u64).init(0);
    var stop = std.atomic.Value(bool).init(false);
    split_gen.store(0, .release);
    split_barrier = SplitBarrier.init(NUM_SERVER_WORKERS);

    const servers = try alloc.alloc(std.Thread, NUM_SERVER_WORKERS);
    defer alloc.free(servers);
    for (servers) |*t| t.* = try std.Thread.spawn(.{}, server_worker, .{ port, &counter, &stop });

    std.Thread.sleep(50 * std.time.ns_per_ms);

    const clients = try alloc.alloc(std.Thread, NUM_CLIENT_THREADS);
    defer alloc.free(clients);
    for (clients) |*t| t.* = try std.Thread.spawn(.{}, client_thread, .{ port, CONNS_PER_THREAD, &stop });

    const injector = try std.Thread.spawn(.{}, split_injector, .{ split_hz, &stop });

    std.Thread.sleep(DURATION_NS);
    stop.store(true, .release);

    for (clients) |t| t.join();
    // Flush any pending rendezvous so workers can exit cleanly.
    _ = split_gen.fetchAdd(1, .release);
    injector.join();
    for (servers) |t| t.join();

    return counter.load(.monotonic);
}

pub fn main() !void {
    const alloc = std.heap.c_allocator;
    const port_disco = try make_listen(0);
    const port = port_disco.port;
    std.posix.close(port_disco.fd);

    std.debug.print(
        "io_uring rig: hot-tenant split simulator  ({d} workers, {d}x{d} conns, {d:.1}s/run, split work {d}us)\n",
        .{ NUM_SERVER_WORKERS, NUM_CLIENT_THREADS, CONNS_PER_THREAD, @as(f64, @floatFromInt(DURATION_NS)) / 1e9, SPLIT_WORK_NS / 1000 },
    );

    const hzs = [_]u64{ 0, 10, 100, 1000 };
    const dur_s = @as(f64, @floatFromInt(DURATION_NS)) / 1e9;
    var baseline_rate: f64 = 0;
    for (hzs) |hz| {
        const total = try run_once(alloc, port, hz);
        const rate = @as(f64, @floatFromInt(total)) / dur_s;
        if (hz == 0) baseline_rate = rate;
        const drop = if (baseline_rate > 0) (1.0 - rate / baseline_rate) * 100.0 else 0;
        if (hz == 0) {
            std.debug.print("  split   0 Hz: {d:>9.0} req/s   (baseline)\n", .{rate});
        } else {
            std.debug.print("  split {d:>3} Hz: {d:>9.0} req/s   ({d:>5.1}% drop)\n", .{ hz, rate, drop });
        }
    }
}
