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
const RING_ENTRIES: u16 = 1024;
const NUM_CLIENT_THREADS: usize = 64;
const CONNS_PER_THREAD: usize = 4;
const DURATION_NS: u64 = 3 * std.time.ns_per_s;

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
    rx: [REQ_SIZE]u8 = undefined,
    tx: [RESP_SIZE]u8 = [_]u8{'O'} ** RESP_SIZE,
};

fn make_listen() !struct { fd: i32, port: u16 } {
    const sock = try std.posix.socket(linux.AF.INET, linux.SOCK.STREAM, linux.IPPROTO.TCP);
    errdefer std.posix.close(sock);
    const one: c_int = 1;
    try std.posix.setsockopt(sock, linux.SOL.SOCKET, linux.SO.REUSEPORT, std.mem.asBytes(&one));
    var addr = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = 0,
        .addr = std.mem.nativeToBig(u32, 0x7F000001),
        .zero = [_]u8{0} ** 8,
    };
    try std.posix.bind(sock, @ptrCast(&addr), @sizeOf(@TypeOf(addr)));
    var len: linux.socklen_t = @sizeOf(@TypeOf(addr));
    try std.posix.getsockname(sock, @ptrCast(&addr), &len);
    try std.posix.listen(sock, 1024);
    return .{ .fd = sock, .port = std.mem.bigToNative(u16, addr.port) };
}

fn server_worker(listen_fd: i32, counter: *std.atomic.Value(u64), stop: *std.atomic.Value(bool)) !void {
    // SQPOLL: kernel polls the SQ ring; submit() is just a memory write,
    // no io_uring_enter syscall on the hot path. Kernel thread costs one
    // core when active. sq_thread_idle = 100ms so it sleeps quickly when
    // we're idle.
    var params: linux.io_uring_params = std.mem.zeroes(linux.io_uring_params);
    params.flags = linux.IORING_SETUP_SQPOLL;
    params.sq_thread_idle = 100;
    var ring = try IoUring.init_params(RING_ENTRIES, &params);
    defer ring.deinit();

    var conns = std.AutoHashMap(i32, ConnState).init(std.heap.c_allocator);
    defer conns.deinit();

    var accept_addr: linux.sockaddr = undefined;
    var accept_len: linux.socklen_t = @sizeOf(linux.sockaddr);

    {
        const sqe = try ring.get_sqe();
        sqe.prep_multishot_accept(listen_fd, &accept_addr, &accept_len, 0);
        sqe.user_data = ud(.accept, listen_fd);
    }
    _ = try ring.submit();

    var cqes_buf: [64]linux.io_uring_cqe = undefined;
    while (!stop.load(.acquire)) {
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
                        try conns.put(new_fd, .{});
                        const c = conns.getPtr(new_fd).?;
                        const sqe = try ring.get_sqe();
                        sqe.prep_recv(new_fd, &c.rx, 0);
                        sqe.user_data = ud(.recv, new_fd);
                    }
                    // Multi-shot accept: re-submit only if F_MORE absent (ended).
                    if (cqe.flags & linux.IORING_CQE_F_MORE == 0) {
                        const acc_sqe = try ring.get_sqe();
                        acc_sqe.prep_multishot_accept(listen_fd, &accept_addr, &accept_len, 0);
                        acc_sqe.user_data = ud(.accept, listen_fd);
                    }
                },
                .recv => {
                    if (cqe.res <= 0) {
                        _ = conns.remove(fd);
                        std.posix.close(fd);
                        continue;
                    }
                    const c = conns.getPtr(fd) orelse continue;
                    const sqe = try ring.get_sqe();
                    sqe.prep_send(fd, &c.tx, 0);
                    sqe.user_data = ud(.send, fd);
                },
                .send => {
                    _ = counter.fetchAdd(1, .monotonic);
                    const c = conns.getPtr(fd) orelse continue;
                    const sqe = try ring.get_sqe();
                    sqe.prep_recv(fd, &c.rx, 0);
                    sqe.user_data = ud(.recv, fd);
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

pub fn main() !void {
    const alloc = std.heap.c_allocator;
    const listen = try make_listen();
    defer std.posix.close(listen.fd);
    std.debug.print("io_uring rig: listening on 127.0.0.1:{d}\n", .{listen.port});

    var counter = std.atomic.Value(u64).init(0);
    var stop = std.atomic.Value(bool).init(false);

    const server_t = try std.Thread.spawn(.{}, server_worker, .{ listen.fd, &counter, &stop });

    const clients = try alloc.alloc(std.Thread, NUM_CLIENT_THREADS);
    defer alloc.free(clients);
    for (clients) |*t| t.* = try std.Thread.spawn(.{}, client_thread, .{ listen.port, CONNS_PER_THREAD, &stop });

    std.Thread.sleep(DURATION_NS);
    stop.store(true, .release);

    for (clients) |t| t.join();
    server_t.join();

    const total = counter.load(.monotonic);
    const dur_s = @as(f64, @floatFromInt(DURATION_NS)) / 1e9;
    std.debug.print(
        "  1 server, {d}×{d}={d} conns, {d:.2}s   total={d}   throughput={d:.1}k req/s\n",
        .{ NUM_CLIENT_THREADS, CONNS_PER_THREAD, NUM_CLIENT_THREADS * CONNS_PER_THREAD, dur_s, total, @as(f64, @floatFromInt(total)) / dur_s / 1000.0 },
    );
}
