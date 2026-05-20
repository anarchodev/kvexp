//! kvexp benchmarks. Run with `zig build bench` — the build step
//! forces ReleaseFast so unrelated debug-mode safety checks don't
//! distort the numbers.
//!
//! Each benchmark:
//!  1. Initializes a fresh manifest in /tmp.
//!  2. Optionally pre-populates state.
//!  3. Records per-op wall-clock latency via std.time.Timer.
//!  4. Sorts latencies and reports throughput + p50/p99/p999.
//!
//! Latencies for every op are kept; sort + percentile is O(n log n)
//! which dominates the post-run accounting, not the measured loop.

const std = @import("std");
const kvexp = @import("kvexp");

const PATH: [:0]const u8 = "/tmp/kvexp-bench.mdb";
const LOCK_PATH: [:0]const u8 = "/tmp/kvexp-bench.mdb-lock";
const VAL_SIZE: usize = 100;
const KEY_LEN: usize = 16;

// ─── reporting ─────────────────────────────────────────────────────

const Sample = struct {
    name: []const u8,
    ops: usize,
    total_ns: u64,
    /// Sorted ascending. Owned.
    latencies_ns: []u64,

    fn deinit(self: *Sample, allocator: std.mem.Allocator) void {
        allocator.free(self.latencies_ns);
    }

    fn throughput(self: Sample) f64 {
        if (self.total_ns == 0) return 0;
        return @as(f64, @floatFromInt(self.ops)) * 1e9 / @as(f64, @floatFromInt(self.total_ns));
    }

    fn percentile(self: Sample, p: f64) u64 {
        if (self.latencies_ns.len == 0) return 0;
        const idx_f = p * @as(f64, @floatFromInt(self.latencies_ns.len - 1));
        const idx = @as(usize, @intFromFloat(@round(idx_f)));
        return self.latencies_ns[idx];
    }
};

fn fmtNs(buf: []u8, ns: u64) []const u8 {
    if (ns < 1_000) return std.fmt.bufPrint(buf, "{d}ns", .{ns}) catch "?";
    if (ns < 1_000_000) return std.fmt.bufPrint(buf, "{d:.2}us", .{
        @as(f64, @floatFromInt(ns)) / 1_000,
    }) catch "?";
    if (ns < 1_000_000_000) return std.fmt.bufPrint(buf, "{d:.2}ms", .{
        @as(f64, @floatFromInt(ns)) / 1_000_000,
    }) catch "?";
    return std.fmt.bufPrint(buf, "{d:.2}s", .{
        @as(f64, @floatFromInt(ns)) / 1_000_000_000,
    }) catch "?";
}

fn printSample(s: Sample) void {
    var b50: [16]u8 = undefined;
    var b99: [16]u8 = undefined;
    var b999: [16]u8 = undefined;
    std.debug.print(
        "  {s:<48} {d:>10} ops  {d:>12.0} ops/sec  p50={s:>8}  p99={s:>8}  p999={s:>8}\n",
        .{
            s.name,
            s.ops,
            s.throughput(),
            fmtNs(&b50, s.percentile(0.5)),
            fmtNs(&b99, s.percentile(0.99)),
            fmtNs(&b999, s.percentile(0.999)),
        },
    );
}

// ─── helpers ───────────────────────────────────────────────────────

fn cleanFiles() void {
    std.fs.cwd().deleteFile(PATH) catch {};
    std.fs.cwd().deleteFile(LOCK_PATH) catch {};
}

fn freshManifest(allocator: std.mem.Allocator) !*kvexp.Manifest {
    cleanFiles();
    const m = try allocator.create(kvexp.Manifest);
    errdefer allocator.destroy(m);
    try m.init(allocator, PATH, .{
        .max_map_size = 1 << 30, // 1 GiB
        .max_stores = 1024,
    });
    return m;
}

fn destroyManifest(allocator: std.mem.Allocator, m: *kvexp.Manifest) void {
    m.deinit();
    allocator.destroy(m);
}

fn writeKey(buf: *[KEY_LEN]u8, i: usize) []const u8 {
    return std.fmt.bufPrint(buf, "k{d:0>15}", .{i}) catch unreachable;
}

// ─── benchmarks ────────────────────────────────────────────────────

fn benchPutCommit(allocator: std.mem.Allocator) !Sample {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    try m.createStore(1);
    try m.flush();
    var lease = try m.acquire(1);
    defer lease.release();

    const ops: usize = 100_000;
    const latencies = try allocator.alloc(u64, ops);
    var key_buf: [KEY_LEN]u8 = undefined;
    const value = [_]u8{0} ** VAL_SIZE;

    var timer = try std.time.Timer.start();
    const start = timer.read();
    var i: usize = 0;
    while (i < ops) : (i += 1) {
        const key = writeKey(&key_buf, i);
        const op_start = timer.read();
        const t = try lease.beginTxn();
        try t.put(key, &value);
        try t.commit();
        latencies[i] = timer.read() - op_start;
    }
    const total = timer.read() - start;
    std.mem.sort(u64, latencies, {}, std.sort.asc(u64));
    return .{
        .name = "put+commit  (1 tenant, txn-per-put)",
        .ops = ops,
        .total_ns = total,
        .latencies_ns = latencies,
    };
}

fn benchPutBatch(allocator: std.mem.Allocator) !Sample {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    try m.createStore(1);
    try m.flush();
    var lease = try m.acquire(1);
    defer lease.release();

    const batch_size: usize = 100;
    const commits: usize = 1_000;
    const total_ops: usize = batch_size * commits;
    const latencies = try allocator.alloc(u64, total_ops);
    var key_buf: [KEY_LEN]u8 = undefined;
    const value = [_]u8{0} ** VAL_SIZE;

    var timer = try std.time.Timer.start();
    const start = timer.read();
    var i: usize = 0;
    var c: usize = 0;
    while (c < commits) : (c += 1) {
        const t = try lease.beginTxn();
        var j: usize = 0;
        while (j < batch_size) : (j += 1) {
            const key = writeKey(&key_buf, i);
            const op_start = timer.read();
            try t.put(key, &value);
            latencies[i] = timer.read() - op_start;
            i += 1;
        }
        try t.commit();
    }
    const total = timer.read() - start;
    std.mem.sort(u64, latencies, {}, std.sort.asc(u64));
    return .{
        .name = "put        (1 tenant, batch 100/txn)",
        .ops = total_ops,
        .total_ns = total,
        .latencies_ns = latencies,
    };
}

// ─── rove-pattern (JS-free) ────────────────────────────────────────
//
// Proves the doc's step-1 API shape (execute → seal → bless) over
// kvexp's *current* primitives, with a pure-Zig stand-in for the JS
// handler. No raft, no JS, no delta-layers. Maps to rove's real
// contract: handler reads via a cursor (`Txn`), writes accumulate in a
// WriteBuffer (rove `WriteSet`), the buffer is sealed onto the Txn and
// `commit()` is the bless analog (→ main_overlay; `durabilize` = fold).
// Determinism envelope is injected (seed), never ambient — same rule
// rove enforces via its Date.now/Math.random overrides.

const Envelope = struct { seed: u64 };
const Intent = struct { req: []const u8, env: Envelope };

const WBEntry = struct { key: []const u8, val: []const u8 };
const WriteBuffer = struct {
    e: [4]WBEntry = undefined,
    len: usize = 0,
    fn put(self: *WriteBuffer, k: []const u8, v: []const u8) void {
        self.e[self.len] = .{ .key = k, .val = v };
        self.len += 1;
    }
    fn reset(self: *WriteBuffer) void {
        self.len = 0;
    }
    fn eql(a: *const WriteBuffer, b: *const WriteBuffer) bool {
        if (a.len != b.len) return false;
        for (a.e[0..a.len], b.e[0..b.len]) |x, y| {
            if (!std.mem.eql(u8, x.key, y.key)) return false;
            if (!std.mem.eql(u8, x.val, y.val)) return false;
        }
        return true;
    }
};

const HANDLER_SHARDS: u64 = 256;

// The pure-Zig "handler". Deterministic in (intent, envelope, reads).
// Read-modify-write a sharded counter + write a per-request record —
// the realistic "get then put" shape, unlike blind put+commit.
fn roveHandler(
    allocator: std.mem.Allocator,
    t: *kvexp.Txn,
    intent: Intent,
    wb: *WriteBuffer,
    scratch: *RoveScratch,
) !void {
    const shard = intent.env.seed % HANDLER_SHARDS;
    const ckey = std.fmt.bufPrint(&scratch.ckey, "counter/{d:0>3}", .{shard}) catch unreachable;
    var n: u64 = 0;
    if (try t.get(allocator, ckey)) |cur| {
        n = std.fmt.parseInt(u64, cur, 10) catch 0;
        allocator.free(cur);
    }
    n += 1;
    const cval = std.fmt.bufPrint(&scratch.cval, "{d:0>20}", .{n}) catch unreachable;
    wb.put(ckey, cval);
    const rkey = std.fmt.bufPrint(&scratch.rkey, "req/{d:0>15}", .{intent.env.seed}) catch unreachable;
    wb.put(rkey, &scratch.record);
}

const RoveScratch = struct {
    ckey: [16]u8 = undefined,
    cval: [20]u8 = undefined,
    rkey: [24]u8 = undefined,
    record: [VAL_SIZE]u8 = [_]u8{0x42} ** VAL_SIZE,
};

fn sealAndCommit(t: *kvexp.Txn, wb: *const WriteBuffer) !void {
    var i: usize = 0;
    while (i < wb.len) : (i += 1) try t.put(wb.e[i].key, wb.e[i].val);
    try t.commit();
}

// execute → seal → bless, one intent per txn. Directly comparable to
// benchPutCommit (same scale, same 1-tenant setup) — the delta is
// exactly the handler indirection + the read, i.e. the cost of the
// rove API shape vs a raw blind put.
fn benchIntentSerial(allocator: std.mem.Allocator) !Sample {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    try m.createStore(1);
    try m.flush();
    var lease = try m.acquire(1);
    defer lease.release();

    const ops: usize = 100_000;
    const latencies = try allocator.alloc(u64, ops);
    var scratch: RoveScratch = .{};

    var timer = try std.time.Timer.start();
    const start = timer.read();
    var i: usize = 0;
    while (i < ops) : (i += 1) {
        const intent: Intent = .{ .req = "", .env = .{ .seed = i } };
        const op_start = timer.read();
        const t = try lease.beginTxn();
        var wb: WriteBuffer = .{};
        try roveHandler(allocator, t, intent, &wb, &scratch);
        try sealAndCommit(t, &wb);
        latencies[i] = timer.read() - op_start;
    }
    const total = timer.read() - start;
    std.mem.sort(u64, latencies, {}, std.sort.asc(u64));
    return .{
        .name = "intent+seal (rove shape: get->wb->commit)",
        .ops = ops,
        .total_ns = total,
        .latencies_ns = latencies,
    };
}

// Same, plus the determinism oracle: run the handler twice against the
// same (uncommitted) read-state and assert byte-identical WriteBuffers
// before sealing one. This is the doc's divergence tripwire used as a
// test from day one; the scenario measures its cost.
fn benchIntentDetCheck(allocator: std.mem.Allocator) !Sample {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    try m.createStore(1);
    try m.flush();
    var lease = try m.acquire(1);
    defer lease.release();

    const ops: usize = 100_000;
    const latencies = try allocator.alloc(u64, ops);
    var scr_a: RoveScratch = .{};
    var scr_b: RoveScratch = .{};

    var timer = try std.time.Timer.start();
    const start = timer.read();
    var i: usize = 0;
    while (i < ops) : (i += 1) {
        const intent: Intent = .{ .req = "", .env = .{ .seed = i } };
        const op_start = timer.read();
        const t = try lease.beginTxn();
        var wb_a: WriteBuffer = .{};
        var wb_b: WriteBuffer = .{};
        try roveHandler(allocator, t, intent, &wb_a, &scr_a);
        try roveHandler(allocator, t, intent, &wb_b, &scr_b);
        if (!WriteBuffer.eql(&wb_a, &wb_b)) {
            std.debug.print("DETERMINISM VIOLATION at intent {d}\n", .{i});
            return error.NonDeterministic;
        }
        try sealAndCommit(t, &wb_a);
        latencies[i] = timer.read() - op_start;
    }
    const total = timer.read() - start;
    std.mem.sort(u64, latencies, {}, std.sort.asc(u64));
    return .{
        .name = "intent+det-check (run-twice + assert eq)",
        .ops = ops,
        .total_ns = total,
        .latencies_ns = latencies,
    };
}

// ─── OCC drain demo (where the platform author inserts OCC) ─────────
//
// Shows the resolve seam: the flat execute→seal loop becomes a
// round-drain with one pure caller-side function (`resolve`) between
// execute and seal. Demonstrates the doc's central soundness claim:
// applying buffers in an order ("reorder-only") is WRONG under
// conflict; you must abort + re-execute the aborted subset against the
// advanced snapshot. `committed` stands in for the blessed layer stack
// / main_overlay (which SPIKE 2 showed already exists).

const Committed = std.StringHashMapUnmanaged(u64);

/// One intent: RMW the counter named `key` (read v, write v+1). tid =
/// position in the bag = deterministic id/order.
// `shard` is explicit (not derived from tid%k) so multi-tenant bags can
// stamp the reservation table per-tenant rather than per-handler. `h`
// = number of handler invocations packed into this intent: 1 = a plain
// per-handler intent; >1 = a compound (per-tenant) intent that runs h
// serial handler calls inside one tid. For the commutative counter-RMW
// workload, h serial calls = cur+h with h × work_ns CPU; the demo's
// final state is identical to running h separate per-handler intents in
// the absence of cross-tenant collisions.
const OccIntent = struct {
    tid: usize,
    key: []const u8,
    shard: usize,
    h: usize = 1,
};

/// Handler output: read-set + write-set (here both = {key}) and the
/// buffered new value. Computed against the *frozen* round snapshot.
const OccOut = struct { key: []const u8, new_val: u64 };

fn occExecute(committed: *const Committed, it: OccIntent) OccOut {
    const cur = committed.get(it.key) orelse 0; // read frozen snapshot
    return .{ .key = it.key, .new_val = cur + it.h }; // h serial handler RMWs
}

/// The Aria-family rule, simplified for single-key RMW: walk the bag in
/// tid order; an intent aborts if any *already-chosen survivor* (lower
/// tid) wrote a key it read or wrote (WAW/RAW). Smallest tid touching a
/// key always wins → every round commits ≥1 → bag strictly shrinks.
/// Pure function of (tids, read/write sets) — identical on every node.
fn resolve(
    bag: []const OccIntent,
    survivors: *std.ArrayListUnmanaged(usize),
    aborted: *std.ArrayListUnmanaged(OccIntent),
    alloc: std.mem.Allocator,
) void {
    survivors.clearRetainingCapacity();
    aborted.clearRetainingCapacity();
    var claimed: std.StringHashMapUnmanaged(void) = .empty;
    defer claimed.deinit(alloc);
    for (bag, 0..) |it, i| {
        if (claimed.contains(it.key)) {
            aborted.append(alloc, it) catch @panic("OOM");
        } else {
            claimed.put(alloc, it.key, {}) catch @panic("OOM");
            survivors.append(alloc, i) catch @panic("OOM");
        }
    }
}

/// The WRONG resolver the doc warns about: keep every intent, apply all
/// buffers in tid order, no abort/re-exec. Used only to show it loses
/// updates under conflict.
fn applyReorderOnly(committed: *Committed, bag: []const OccIntent, alloc: std.mem.Allocator) void {
    // Execute ALL against the frozen snapshot (a const view), buffering
    // outputs, THEN apply in order. This is the actual reorder-only
    // model: no intent sees another's write, so every RMW reads the
    // same base and the last apply wins → lost updates.
    const frozen = committed.*;
    var outs = alloc.alloc(OccOut, bag.len) catch @panic("OOM");
    defer alloc.free(outs);
    for (bag, 0..) |it, i| outs[i] = occExecute(&frozen, it);
    for (outs) |o| committed.put(alloc, o.key, o.new_val) catch @panic("OOM");
}

fn occDrainDemo(allocator: std.mem.Allocator) !void {
    std.debug.print(
        "\nOCC drain demo (where the platform author inserts `resolve`)\n" ++
            "==============================================================\n",
        .{},
    );

    // Case A — all-conflict: N intents RMW the SAME counter.
    const N: usize = 8;
    var bag0: std.ArrayListUnmanaged(OccIntent) = .empty;
    defer bag0.deinit(allocator);
    for (0..N) |i| try bag0.append(allocator, .{ .tid = i, .key = "ctr", .shard = 0, .h = 1 });

    // Reorder-only (WRONG): every intent reads the frozen 0, writes 1.
    {
        var c: Committed = .empty;
        defer c.deinit(allocator);
        applyReorderOnly(&c, bag0.items, allocator);
        const got = c.get("ctr").?;
        std.debug.print("  reorder-only (apply all in order):  ctr = {d}  (want {d}) -> {s}\n", .{
            got, N, if (got == N) "ok" else "WRONG (lost updates)",
        });
        if (got == N) @panic("reorder-only unexpectedly correct — demo invalid");
    }

    // Round-drain with resolve + re-execution (CORRECT).
    {
        var c: Committed = .empty;
        defer c.deinit(allocator);
        var bag: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer bag.deinit(allocator);
        try bag.appendSlice(allocator, bag0.items);

        var survivors: std.ArrayListUnmanaged(usize) = .empty;
        defer survivors.deinit(allocator);
        var aborted: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer aborted.deinit(allocator);

        var rounds: usize = 0;
        var executions: usize = 0;
        while (bag.items.len > 0) {
            rounds += 1;
            // execute every intent against the frozen round snapshot
            var outs = try allocator.alloc(OccOut, bag.items.len);
            defer allocator.free(outs);
            for (bag.items, 0..) |it, i| {
                outs[i] = occExecute(&c, it);
                executions += 1;
            }
            // ── OCC inserted HERE: pure caller-side resolution ──
            resolve(bag.items, &survivors, &aborted, allocator);
            if (survivors.items.len == 0) @panic("no progress — closed-bag invariant violated");
            std.debug.print("  round {d}: {d} exec, {d} commit, {d} abort\n", .{
                rounds, bag.items.len, survivors.items.len, aborted.items.len,
            });
            // seal survivors in tid order (= bless)
            for (survivors.items) |idx| {
                const o = outs[idx];
                c.put(allocator, o.key, o.new_val) catch @panic("OOM");
            }
            // aborted re-execute next round against the advanced snapshot
            bag.clearRetainingCapacity();
            try bag.appendSlice(allocator, aborted.items);
        }
        const got = c.get("ctr").?;
        std.debug.print(
            "  => ctr = {d} (want {d}), rounds = {d} (closed-bag bound: <= N = {d}), execs = {d}\n",
            .{ got, N, rounds, N, executions },
        );
        if (got != N) @panic("OCC drain not serializable");
        if (rounds != N) @panic("all-conflict bag must take exactly N rounds (serial fallback)");
    }

    // Case B — no conflict: N intents RMW DISTINCT counters → 1 round.
    {
        var c: Committed = .empty;
        defer c.deinit(allocator);
        var keys: [N][8]u8 = undefined;
        var bag: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer bag.deinit(allocator);
        for (0..N) |i| {
            const k = std.fmt.bufPrint(&keys[i], "ctr{d}", .{i}) catch unreachable;
            try bag.append(allocator, .{ .tid = i, .key = k, .shard = i, .h = 1 });
        }
        var survivors: std.ArrayListUnmanaged(usize) = .empty;
        defer survivors.deinit(allocator);
        var aborted: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer aborted.deinit(allocator);
        resolve(bag.items, &survivors, &aborted, allocator);
        std.debug.print("  no-conflict bag: 1 round, {d}/{d} commit, {d} abort\n", .{
            survivors.items.len, N, aborted.items.len,
        });
        if (survivors.items.len != N or aborted.items.len != 0)
            @panic("disjoint-key bag must commit in one round");
    }
    std.debug.print("  PASS — resolve is one pure fn between execute and seal\n", .{});
}

// ─── OCC contention × threads sweep ────────────────────────────────
//
// Varies contention (distinct keys K the bag's RMWs hit) × worker
// threads, measuring drain wall-time / throughput / rounds / work-
// amplification / speedup. "Work" is a timer-bounded busy-spin =
// CPU-bound handler (parallel speedup capped by cores — the honest
// measurement). A sleep would model an I/O-bound handler and scale
// regardless of cores; swap `spin` for `std.Thread.sleep` to see that.
//
// Threads are a **persistent pool** spawned once per (K,T) config (not
// per round) with a round barrier — so speedup reflects the algorithm,
// not thread-spawn tax. Resolution is the real Aria mechanism: a
// **lock-free per-shard write-reservation** (atomic-min of tid) stamped
// during the parallel execute, then each thread decides its own fate in
// parallel by reading it. There is NO serial resolve pass; only the
// seal (apply survivors) is serial, and it is O(round).
//
// Still the in-memory model (Committed stands in for the blessed layer
// stack) — this visualizes the doc's contention/parallelism shape, not
// the real substrate.

fn spin(ns: u64) void {
    if (ns == 0) return;
    var t = std.time.Timer.start() catch return;
    while (t.read() < ns) {} // timer.read() has side effects → not elided
}

// Reusable N-way barrier (coordinator + workers all participate).
// Sense-reversing spin barrier (Mellor-Crummey/Scott). Zero syscalls
// per crossing: last arriver resets the count and flips a global sense
// bit; others spin (with pause hint) until the sense matches their
// local. Each caller owns a `bool` flipped per call. Tradeoff: T-1
// cores burn CPU waiting on the straggler — fine when T ≤ cores, bad
// under oversubscription. The release-store of `sense` publishes the
// count reset to acquire-loaders.
const SpinBarrier = struct {
    target: usize,
    count: std.atomic.Value(usize),
    sense: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    fn init(target: usize) SpinBarrier {
        return .{
            .target = target,
            .count = std.atomic.Value(usize).init(target),
        };
    }

    fn wait(self: *SpinBarrier, local_sense: *bool) void {
        local_sense.* = !local_sense.*;
        const my_sense = local_sense.*;
        const prev = self.count.fetchSub(1, .acq_rel);
        if (prev == 1) {
            // Last in: reset count, then flip the release flag.
            self.count.store(self.target, .release);
            self.sense.store(my_sense, .release);
        } else {
            while (self.sense.load(.acquire) != my_sense) {
                std.atomic.spinLoopHint();
            }
        }
    }
};

// Persistent pool shared state. Coordinator sets the per-round slices
// before B1; the barrier's release/acquire publishes them to workers.
const Pool = struct {
    bar: SpinBarrier,
    stop: bool = false,
    bag: []const OccIntent = &.{},
    outs: []OccOut = &.{},
    commit: []bool = &.{},
    wres: []u64 = &.{}, // per-shard write-reservation (min tid). THE shared CC state.
    k: usize = 1,
    work_ns: u64 = 0,
    nthreads: usize = 1,
    frozen: *const Committed = undefined,
};

// A worker lives for the whole drain (spawned once, not per round).
// Per round, 3 phases separated by barriers — NO serial resolve pass:
//   execute+reserve → [B2] → decide (parallel, independent) → [B3]
// Resolution is lock-free: each thread atomic-min-stamps its tid into
// wres[shard] during execute; in decide it commits iff it *is* the min
// (== Aria WAW: smallest tid writing a key wins). Single-key RMW here
// so write-reservation alone suffices; a general handler also needs a
// read-reservation table for the RAW∧WAR clause.
fn poolWorker(p: *Pool, idx: usize) void {
    var sense: bool = false; // per-thread local sense for the spin barrier
    while (true) {
        p.bar.wait(&sense); // B1
        if (p.stop) return;
        const len = p.bag.len;
        const chunk = (len + p.nthreads - 1) / p.nthreads;
        const lo = idx * chunk;
        const hi = if (lo >= len) lo else @min(lo + chunk, len);

        var i = lo;
        while (i < hi) : (i += 1) {
            p.outs[i] = occExecute(p.frozen, p.bag[i]); // concurrent const reads
            // h handler invocations within this intent (h=1 = plain;
            // h>1 = compound). One reservation stamp regardless of h.
            var s: usize = 0;
            while (s < p.bag[i].h) : (s += 1) spin(p.work_ns);
            _ = @atomicRmw(u64, &p.wres[p.bag[i].shard], .Min, p.bag[i].tid, .monotonic);
        }
        p.bar.wait(&sense); // B2 — all reservations stamped

        i = lo;
        while (i < hi) : (i += 1) {
            p.commit[i] = (@atomicLoad(u64, &p.wres[p.bag[i].shard], .monotonic) == p.bag[i].tid);
        }
        p.bar.wait(&sense); // B3 — all decisions done; coordinator seals
    }
}

const DrainResult = struct { wall_ns: u64, rounds: usize, execs: usize };

// Aria-style fallback trigger: evaluated **every round** on that
// round's abort fraction (a deterministic function of the reservation
// outcome → identical on every replica). Trip the deterministic-lock
// fallback for the remaining conflicting subset iff
// `aborted / round_size >= fb_threshold`; otherwise run another
// optimistic round. The two extremes recover the earlier modes:
//   fb_threshold = 1.0  → never trips (pure re-exec; the smallest tid
//                          always commits so the fraction is always <1)
//   fb_threshold = 0.0  → trips on any abort (always-fallback)
// In between is Aria's adaptivity: optimistic while productive, fall
// back only when a round is too conflict-heavy. The *mechanism* (a
// deterministic per-round abort-rate gate) is faithful; the *value* is
// empirical/workload-tuned, exactly as the Aria paper states.
// tid encoding for chain-aware bags: tid = chain_id * CHAIN_STRIDE + pos.
// Smaller chain_id wins WAW (chain order); within a chain smaller pos
// wins (in-order commit). 1024 is plenty of room for handlers/chain.
const CHAIN_STRIDE: usize = 1024;

// Runs the parallel drain over a pre-built bag. Extracted so multi-tenant
// (compound vs split) bags share the same pool + reservation machinery.
// `cascade_chain`: if true, after the parallel decide phase do a serial
// in-tid-order pass that aborts any handler whose immediate
// chain-predecessor aborted (CHAIN_STRIDE-based chain id). Required for
// prefix-peel semantics on bags with composite tids.
fn runDrainBag(
    allocator: std.mem.Allocator,
    initial_bag: []const OccIntent,
    k: usize,
    threads: usize,
    work_ns: u64,
    fb_threshold: f64,
    cascade_chain: bool,
) !DrainResult {
    var c: Committed = .empty;
    defer c.deinit(allocator);

    var bag: std.ArrayListUnmanaged(OccIntent) = .empty;
    defer bag.deinit(allocator);
    var nextbag: std.ArrayListUnmanaged(OccIntent) = .empty;
    defer nextbag.deinit(allocator);
    try bag.appendSlice(allocator, initial_bag);

    // Expected total = sum of h across the bag; the assertion uses this
    // so multi-tenant compound (h>1) still validates as serializable.
    var expected_sum: u64 = 0;
    for (initial_bag) |it| expected_sum += it.h;

    const wres = try allocator.alloc(u64, k);
    defer allocator.free(wres);

    var pool = Pool{
        .bar = SpinBarrier.init(threads + 1),
        .frozen = &c,
        .k = k,
        .work_ns = work_ns,
        .nthreads = threads,
        .wres = wres,
    };
    const th = try allocator.alloc(std.Thread, threads);
    defer allocator.free(th);
    for (0..threads) |t| th[t] = try std.Thread.spawn(.{}, poolWorker, .{ &pool, t });

    var coord_sense: bool = false; // coordinator's local sense for the spin barrier
    var rounds: usize = 0;
    var execs: usize = 0;
    var timer = try std.time.Timer.start();
    const start = timer.read();
    while (bag.items.len > 0) {
        rounds += 1;
        const round_size = bag.items.len;
        execs += bag.items.len;
        const outs = try allocator.alloc(OccOut, bag.items.len);
        defer allocator.free(outs);
        const commit = try allocator.alloc(bool, bag.items.len);
        defer allocator.free(commit);
        for (0..k) |j| wres[j] = std.math.maxInt(u64);

        pool.bag = bag.items;
        pool.outs = outs;
        pool.commit = commit;
        pool.bar.wait(&coord_sense); // B1 release
        pool.bar.wait(&coord_sense); // B2
        pool.bar.wait(&coord_sense); // B3

        // Prefix-peel cascade: if any handler in a chain aborts, all
        // later positions in that chain abort too (predecessor's writes
        // never committed → their reads are invalid). Pure function of
        // (tid order, decide outcome). One serial pass — O(round).
        if (cascade_chain) {
            for (bag.items, 0..) |it, i| {
                if (i == 0) continue;
                const prev = bag.items[i - 1];
                if (prev.tid / CHAIN_STRIDE == it.tid / CHAIN_STRIDE and !commit[i - 1]) {
                    commit[i] = false;
                }
            }
        }

        // seal: apply survivors (serial, O(round) — only the apply, the
        // resolve already happened in parallel above).
        nextbag.clearRetainingCapacity();
        for (bag.items, 0..) |it, i| {
            if (commit[i])
                c.put(allocator, outs[i].key, outs[i].new_val) catch @panic("OOM")
            else
                try nextbag.append(allocator, it);
        }
        bag.clearRetainingCapacity();
        const abort_frac = @as(f64, @floatFromInt(nextbag.items.len)) /
            @as(f64, @floatFromInt(round_size));
        if (nextbag.items.len > 0 and abort_frac >= fb_threshold) {
            // Aria deterministic-lock fallback, gated by this round's
            // abort fraction (deterministic → replica-identical). The
            // conflicting subset is serialized in **tid order**
            // (deterministic — NOT 2PL's wall-clock lock order) and
            // executed ONCE each, reading predecessors' writes (not the
            // frozen snapshot), so every one commits: ~|subset| execs
            // instead of an abort storm.
            std.mem.sort(OccIntent, nextbag.items, {}, struct {
                fn lt(_: void, a: OccIntent, b: OccIntent) bool {
                    return a.tid < b.tid;
                }
            }.lt);
            for (nextbag.items) |it| {
                const o = occExecute(&c, it);
                // handler pays the same CPU in fallback (h invocations).
                var s: usize = 0;
                while (s < it.h) : (s += 1) spin(work_ns);
                c.put(allocator, o.key, o.new_val) catch @panic("OOM");
            }
            execs += nextbag.items.len;
            rounds += 1;
            // bag stays empty → loop exits
        } else {
            try bag.appendSlice(allocator, nextbag.items);
        }
    }
    pool.stop = true;
    pool.bar.wait(&coord_sense); // final B1: workers wake, see stop, return
    for (0..threads) |t| th[t].join();

    // Serializability check (asserts survive ReleaseFast — explicit).
    var sum: u64 = 0;
    var vit = c.valueIterator();
    while (vit.next()) |v| sum += v.*;
    if (sum != expected_sum) std.debug.panic("drain not serializable: sum={d} want={d}", .{ sum, expected_sum });

    return .{ .wall_ns = timer.read() - start, .rounds = rounds, .execs = execs };
}

// Thin wrapper that builds the single-tenant K-sharded bag and runs the
// drain. Preserves the prior callsite ergonomics for the contention
// sweep + fallback compare (which are single-tenant).
fn drainParallel(
    allocator: std.mem.Allocator,
    n: usize,
    k: usize,
    threads: usize,
    work_ns: u64,
    fb_threshold: f64,
) !DrainResult {
    const keys = try allocator.alloc([8]u8, n);
    defer allocator.free(keys);
    var bag: std.ArrayListUnmanaged(OccIntent) = .empty;
    defer bag.deinit(allocator);
    for (0..n) |i| {
        const key = std.fmt.bufPrint(&keys[i], "c{d}", .{i % k}) catch unreachable;
        try bag.append(allocator, .{ .tid = i, .key = key, .shard = i % k, .h = 1 });
    }
    return runDrainBag(allocator, bag.items, k, threads, work_ns, fb_threshold, false);
}

// Multi-tenant split vs compound — what the user's intuition predicts.
// T tenants × H handlers per tenant; cross-tenant keys disjoint by
// construction. Split: T*H intents (one per handler) sharing only their
// own tenant's shard → high intra-tenant collision. Compound: T intents
// (one per tenant, h=H) → zero conflict, drain in 1 round, parallelism
// is across tenants.
fn multiTenantCompoundCompare(allocator: std.mem.Allocator) !void {
    const T: usize = 16;
    const H: usize = 8;
    const W: usize = 16;
    const WORK_NS: u64 = 1_000_000; // 1ms CPU/handler

    // Stable key storage + the actual key slices returned by bufPrint.
    const key_bufs = try allocator.alloc([8]u8, T);
    defer allocator.free(key_bufs);
    const key_slices = try allocator.alloc([]const u8, T);
    defer allocator.free(key_slices);
    for (0..T) |i| key_slices[i] = std.fmt.bufPrint(&key_bufs[i], "t{d}/c0", .{i}) catch unreachable;

    // Split: T*H intents; tenant_id = tid / H; shard = tenant_id.
    var split_bag: std.ArrayListUnmanaged(OccIntent) = .empty;
    defer split_bag.deinit(allocator);
    for (0..(T * H)) |i| {
        const tenant = i / H;
        try split_bag.append(allocator, .{
            .tid = i,
            .key = key_slices[tenant],
            .shard = tenant,
            .h = 1,
        });
    }

    // Compound: T intents; one per tenant; h = H (serial savepoint-style).
    var compound_bag: std.ArrayListUnmanaged(OccIntent) = .empty;
    defer compound_bag.deinit(allocator);
    for (0..T) |tenant| {
        try compound_bag.append(allocator, .{
            .tid = tenant,
            .key = key_slices[tenant],
            .shard = tenant,
            .h = H,
        });
    }

    // fb_threshold = 1.0 (pure parallel-OCC, no fallback) — to show the
    // compound case wins purely on conflict structure, not on Aria's gate.
    const sp = try runDrainBag(allocator, split_bag.items, T, W, WORK_NS, 1.0, false);
    const cp = try runDrainBag(allocator, compound_bag.items, T, W, WORK_NS, 1.0, false);

    const total: usize = T * H;
    const sp_rps = @as(f64, @floatFromInt(total)) * 1e9 / @as(f64, @floatFromInt(sp.wall_ns));
    const cp_rps = @as(f64, @floatFromInt(total)) * 1e9 / @as(f64, @floatFromInt(cp.wall_ns));

    std.debug.print(
        "\nmulti-tenant: split-per-handler vs compound-per-tenant  (T={d}, H={d}, W={d}, work={d}µs)\n" ++
            "  cross-tenant keys disjoint by construction; compound = 1 tid per tenant, h=H serial savepoints\n" ++
            "==============================================================\n" ++
            "  split    {d:>7.2}ms  rounds={d:>3}  execs={d:>5}  {d:>9.1} req/s\n" ++
            "  compound {d:>7.2}ms  rounds={d:>3}  execs={d:>5}  {d:>9.1} req/s  ({d:.1}× faster, {d:.1}× less work)\n",
        .{
            T, H, W,                            WORK_NS / 1000,
            @as(f64, @floatFromInt(sp.wall_ns)) / 1e6, sp.rounds, sp.execs, sp_rps,
            @as(f64, @floatFromInt(cp.wall_ns)) / 1e6, cp.rounds, cp.execs, cp_rps,
            @as(f64, @floatFromInt(sp.wall_ns)) / @as(f64, @floatFromInt(cp.wall_ns)),
            @as(f64, @floatFromInt(sp.execs)) / @as(f64, @floatFromInt(cp.execs)),
        },
    );
}

// Hot single tenant: when does splitting H handlers across N parallel
// intents beat keeping them compound (serial within tenant)? Two dials:
//   H = handlers in this tenant's tick
//   K_intra = distinct intra-tenant shards the handlers spread across
// Compound: 1 intent h=H, always 1 worker → wall ≈ H × work.
// Split: H intents h=1. If K_intra ≥ W, parallel across W workers,
// rounds = ⌈H/K_intra⌉, wall ≈ rounds × work. If K_intra = 1 (no
// diversity), every intent collides on one shard → N rounds of
// intra-tenant abort storm, strictly worse than compound (same serial
// floor + abort tax).
fn hotTenantSplitSweep(allocator: std.mem.Allocator) !void {
    const W: usize = 16;
    const WORK_NS: u64 = 1_000_000; // 1ms CPU/handler
    const hs = [_]usize{ 1, 4, 16, 64 };

    std.debug.print(
        "\nhot tenant: when does splitting beat compound?  (W={d}, work={d}µs)\n" ++
            "  compound  = 1 intent h=H (serial on 1 worker, all 16 idle)\n" ++
            "  split-good = H intents h=1 across K_intra=W shards (parallel)\n" ++
            "  split-bad  = H intents h=1 all on one shard (collision storm)\n" ++
            "==============================================================\n",
        .{ W, WORK_NS / 1000 },
    );

    // Stable per-shard key storage for split-good (K_intra = W).
    var sg_bufs: [16][8]u8 = undefined;
    var sg_slices: [16][]const u8 = undefined;
    for (0..W) |i| sg_slices[i] = std.fmt.bufPrint(&sg_bufs[i], "g{d}", .{i}) catch unreachable;

    for (hs) |h| {
        // compound: 1 intent, h = H, shard 0
        var cbag: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer cbag.deinit(allocator);
        try cbag.append(allocator, .{ .tid = 0, .key = "ctr", .shard = 0, .h = h });

        // split-good: h intents h=1, shard = i % W
        var sgbag: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer sgbag.deinit(allocator);
        for (0..h) |i| try sgbag.append(allocator, .{
            .tid = i,
            .key = sg_slices[i % W],
            .shard = i % W,
            .h = 1,
        });

        // split-bad: h intents h=1, all shard 0 (no diversity)
        var sbbag: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer sbbag.deinit(allocator);
        for (0..h) |i| try sbbag.append(allocator, .{
            .tid = i,
            .key = "bad",
            .shard = 0,
            .h = 1,
        });

        const cp = try runDrainBag(allocator, cbag.items, 1, W, WORK_NS, 1.0, false);
        const sg = try runDrainBag(allocator, sgbag.items, W, W, WORK_NS, 1.0, false);
        const sb = try runDrainBag(allocator, sbbag.items, 1, W, WORK_NS, 1.0, false);

        const cms = @as(f64, @floatFromInt(cp.wall_ns)) / 1e6;
        const sgms = @as(f64, @floatFromInt(sg.wall_ns)) / 1e6;
        const sbms = @as(f64, @floatFromInt(sb.wall_ns)) / 1e6;
        const win = cms / sgms;
        std.debug.print(
            "  H={d:>3}  compound {d:>7.2}ms (r=1)  split-good {d:>6.2}ms (r={d:>2}, ex={d:>3}, {d:>4.1}× win)  " ++
                "split-bad {d:>7.2}ms (r={d:>2}, ex={d:>5})\n",
            .{ h, cms, sgms, sg.rounds, sg.execs, win, sbms, sb.rounds, sb.execs },
        );
    }
}

// Hot tenant split into N chains: does prefix-peel beat chain-atomic?
// Workload: N chains × H handlers; cross-chain WAW happens at exactly
// one configurable position `p` (the conflict shard); all other handlers
// write per-(chain,position) private shards. Chain-atomic stamps the
// conflict shard once per chain → on collision the smaller-tid chain
// wins, others abort the *whole* chain. Prefix-peel uses composite tid
// (chain·STRIDE + pos), each handler stamps its own shard, and cascade
// aborts within-chain from the first failure → committed prefix
// preserved across rounds.
fn chainAtomicVsPrefixPeel(allocator: std.mem.Allocator) !void {
    const N: usize = 8; // chains
    const H: usize = 8; // handlers per chain
    const W: usize = 16;
    const WORK_NS: u64 = 1_000_000;
    const conflict_shard: usize = N * H; // distinct from any (chain,pos) private shard

    // Stable per-(chain,position) private keys; one shared conflict key.
    const priv_bufs = try allocator.alloc([12]u8, N * H);
    defer allocator.free(priv_bufs);
    const priv_slices = try allocator.alloc([]const u8, N * H);
    defer allocator.free(priv_slices);
    for (0..N * H) |i| priv_slices[i] = std.fmt.bufPrint(&priv_bufs[i], "p{d}", .{i}) catch unreachable;

    const ConflictAt = struct { name: []const u8, pos: ?usize };
    const cases = [_]ConflictAt{
        .{ .name = "no conflict     ", .pos = null },
        .{ .name = "p=0   (first)   ", .pos = 0 },
        .{ .name = "p=H/2 (middle)  ", .pos = H / 2 },
        .{ .name = "p=H-1 (last)    ", .pos = H - 1 },
    };

    std.debug.print(
        "\nchain-atomic vs prefix-peel  (N={d} chains, H={d}/chain, W={d}, work={d}µs)\n" ++
            "  workload: cross-chain WAW only at position p; other handlers write private shards\n" ++
            "==============================================================\n",
        .{ N, H, W, WORK_NS / 1000 },
    );

    // chain-W: pick chain count = W so chain-atomic doesn't underutilize.
    // Same total handlers (N*H) but in W chains of (N*H/W) each.
    const N_W: usize = W;
    const H_W: usize = (N * H) / N_W;

    for (cases) |cs| {
        // chain-atomic (N=8): the under-sized baseline — 8 of 16 workers idle.
        var ca: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer ca.deinit(allocator);
        for (0..N) |c| {
            const sh = if (cs.pos != null) conflict_shard else c;
            try ca.append(allocator, .{
                .tid = c,
                .key = priv_slices[c * H],
                .shard = sh,
                .h = H,
            });
        }

        // chain-W (N=W): the free fix. Same chain-atomic semantics, but
        // chain count matches workers → no idle workers.
        var cw: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer cw.deinit(allocator);
        for (0..N_W) |c| {
            // Private shards in a separate range so they don't collide with
            // prefix-peel's per-(chain,pos) shards or the conflict_shard.
            const sh = if (cs.pos != null) conflict_shard else (c + N * H + 1);
            try cw.append(allocator, .{
                .tid = c,
                .key = priv_slices[c * H_W], // 16 distinct keys: 0, 4, ..., 60
                .shard = sh,
                .h = H_W,
            });
        }

        // prefix-peel: per-handler composite tids + cascade.
        var pp: std.ArrayListUnmanaged(OccIntent) = .empty;
        defer pp.deinit(allocator);
        for (0..N) |c| {
            for (0..H) |pos| {
                const is_conflict = cs.pos != null and cs.pos.? == pos;
                const sh = if (is_conflict) conflict_shard else (c * H + pos);
                const key = if (is_conflict) "HOT" else priv_slices[c * H + pos];
                try pp.append(allocator, .{
                    .tid = c * CHAIN_STRIDE + pos,
                    .key = key,
                    .shard = sh,
                    .h = 1,
                });
            }
        }

        const big_k = N * H + N_W + 2; // covers conflict_shard + per-strategy private shards
        const ca_r = try runDrainBag(allocator, ca.items, big_k, W, WORK_NS, 1.0, false);
        const cw_r = try runDrainBag(allocator, cw.items, big_k, W, WORK_NS, 1.0, false);
        const cwg_r = try runDrainBag(allocator, cw.items, big_k, W, WORK_NS, 0.9, false); // chain-W + Aria gate
        const pp_r = try runDrainBag(allocator, pp.items, big_k, W, WORK_NS, 1.0, true);

        const ca_ms = @as(f64, @floatFromInt(ca_r.wall_ns)) / 1e6;
        const cw_ms = @as(f64, @floatFromInt(cw_r.wall_ns)) / 1e6;
        const cwg_ms = @as(f64, @floatFromInt(cwg_r.wall_ns)) / 1e6;
        const pp_ms = @as(f64, @floatFromInt(pp_r.wall_ns)) / 1e6;
        std.debug.print(
            "  {s}\n" ++
                "    chain-atomic(N=8) {d:>6.2}ms ex={d:>3}    chain-W(N=16) {d:>6.2}ms ex={d:>3}\n" ++
                "    chain-W+gate     {d:>6.2}ms ex={d:>3} r={d}    prefix-peel  {d:>6.2}ms ex={d:>3}\n",
            .{ cs.name, ca_ms, ca_r.execs, cw_ms, cw_r.execs, cwg_ms, cwg_r.execs, cwg_r.rounds, pp_ms, pp_r.execs },
        );
    }
}

// ─── Coordination scheme bench (A vs B-FIFO vs B-Priority) ──────────
//
// Measures the threading-model question for the io_uring/N-worker
// production design. Scheme A: per-iteration global barrier so workers
// sync at every tick boundary; check a split-flag and either fan into
// the OCC drain or continue. Scheme B: workers process an MPSC queue;
// "split marker" is an in-band item; arrival triggers a barrier when
// dequeued. Two B variants by where the marker lands: FIFO (back) vs
// priority (front).

const WorkItem = union(enum) {
    compound: u64, // work_ns
    marker: void, // scheme B mobilization trigger
    stop: void,
};

const WorkQueue = struct {
    m: std.Thread.Mutex = .{},
    cond: std.Thread.Condition = .{},
    items: std.ArrayListUnmanaged(WorkItem) = .empty,
    head: usize = 0,

    fn pushBack(self: *WorkQueue, allocator: std.mem.Allocator, item: WorkItem) !void {
        self.m.lock();
        defer self.m.unlock();
        try self.items.append(allocator, item);
        self.cond.signal();
    }

    // O(1) when head > 0 (overwrite the consumed slot just before head).
    // Used for B-Priority — marker jumps ahead of pending compounds.
    fn pushFront(self: *WorkQueue, allocator: std.mem.Allocator, item: WorkItem) !void {
        self.m.lock();
        defer self.m.unlock();
        if (self.head > 0) {
            self.head -= 1;
            self.items.items[self.head] = item;
        } else {
            try self.items.insert(allocator, 0, item);
        }
        self.cond.signal();
    }

    fn pop(self: *WorkQueue) WorkItem {
        self.m.lock();
        defer self.m.unlock();
        while (self.head >= self.items.items.len) self.cond.wait(&self.m);
        const item = self.items.items[self.head];
        self.head += 1;
        return item;
    }

    fn deinit(self: *WorkQueue, allocator: std.mem.Allocator) void {
        self.items.deinit(allocator);
        self.* = undefined;
    }
};

// Scheme A context: every iteration, hit barrier then check flag.
const CoordCtxA = struct {
    queues: []WorkQueue,
    barrier: *SpinBarrier,
    split_flag: *std.atomic.Value(bool),
    start: std.time.Instant,
    mobilize_ns: []u64, // worker's elapsed-ns when split sensed (mobilize test only)
};

fn coordWorkerA(ctx: *CoordCtxA, idx: usize) void {
    var sense: bool = false;
    while (true) {
        ctx.barrier.wait(&sense);
        if (ctx.split_flag.load(.acquire)) {
            const now = std.time.Instant.now() catch return;
            ctx.mobilize_ns[idx] = now.since(ctx.start);
            return;
        }
        const item = ctx.queues[idx].pop();
        switch (item) {
            .compound => |ns| spin(ns),
            .stop => return,
            .marker => unreachable,
        }
    }
}

// Scheme B context: dequeue, switch by item type. Marker triggers
// mobilization timestamp + return.
const CoordCtxB = struct {
    queues: []WorkQueue,
    start: std.time.Instant,
    mobilize_ns: []u64,
};

fn coordWorkerB(ctx: *CoordCtxB, idx: usize) void {
    while (true) {
        const item = ctx.queues[idx].pop();
        switch (item) {
            .compound => |ns| spin(ns),
            .marker => {
                const now = std.time.Instant.now() catch return;
                ctx.mobilize_ns[idx] = now.since(ctx.start);
                return;
            },
            .stop => return,
        }
    }
}

const SteadyResult = struct { a_ns: u64, b_ns: u64, ideal_ns: u64 };

fn coordSteady(
    allocator: std.mem.Allocator,
    n_workers: usize,
    k_items: usize,
    work_ns: u64,
) !SteadyResult {
    // === Scheme A ===
    const qa = try allocator.alloc(WorkQueue, n_workers);
    defer {
        for (qa) |*q| q.deinit(allocator);
        allocator.free(qa);
    }
    for (qa) |*q| q.* = .{};
    for (qa) |*q| {
        for (0..k_items) |_| try q.pushBack(allocator, .{ .compound = work_ns });
        try q.pushBack(allocator, .stop);
    }
    var bar_a = SpinBarrier.init(n_workers);
    var flag_a = std.atomic.Value(bool).init(false);
    const mob_a = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_a);
    @memset(mob_a, 0);
    const ths_a = try allocator.alloc(std.Thread, n_workers);
    defer allocator.free(ths_a);

    const start_a = std.time.Instant.now() catch unreachable;
    var ctx_a = CoordCtxA{
        .queues = qa,
        .barrier = &bar_a,
        .split_flag = &flag_a,
        .start = start_a,
        .mobilize_ns = mob_a,
    };
    for (0..n_workers) |i| ths_a[i] = try std.Thread.spawn(.{}, coordWorkerA, .{ &ctx_a, i });
    for (ths_a) |t| t.join();
    const a_ns = (std.time.Instant.now() catch unreachable).since(start_a);

    // === Scheme B ===
    const qb = try allocator.alloc(WorkQueue, n_workers);
    defer {
        for (qb) |*q| q.deinit(allocator);
        allocator.free(qb);
    }
    for (qb) |*q| q.* = .{};
    for (qb) |*q| {
        for (0..k_items) |_| try q.pushBack(allocator, .{ .compound = work_ns });
        try q.pushBack(allocator, .stop);
    }
    const mob_b = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_b);
    @memset(mob_b, 0);
    const ths_b = try allocator.alloc(std.Thread, n_workers);
    defer allocator.free(ths_b);

    const start_b = std.time.Instant.now() catch unreachable;
    var ctx_b = CoordCtxB{ .queues = qb, .start = start_b, .mobilize_ns = mob_b };
    for (0..n_workers) |i| ths_b[i] = try std.Thread.spawn(.{}, coordWorkerB, .{ &ctx_b, i });
    for (ths_b) |t| t.join();
    const b_ns = (std.time.Instant.now() catch unreachable).since(start_b);

    return .{ .a_ns = a_ns, .b_ns = b_ns, .ideal_ns = k_items * work_ns };
}

const MobilizeResult = struct { a_lat_ns: u64, b_fifo_lat_ns: u64, b_pri_lat_ns: u64 };

fn coordMobilize(
    allocator: std.mem.Allocator,
    n_workers: usize,
    m_items: usize,
    work_ns: u64,
    inject_after_ns: u64, // wall-clock delay before triggering split
) !MobilizeResult {
    const ths = try allocator.alloc(std.Thread, n_workers);
    defer allocator.free(ths);

    // ---- Scheme A: global flag, per-iteration barrier ----
    const qa = try allocator.alloc(WorkQueue, n_workers);
    defer {
        for (qa) |*q| q.deinit(allocator);
        allocator.free(qa);
    }
    for (qa) |*q| q.* = .{};
    for (qa) |*q| for (0..m_items) |_| try q.pushBack(allocator, .{ .compound = work_ns });
    var bar_a = SpinBarrier.init(n_workers);
    var flag_a = std.atomic.Value(bool).init(false);
    const mob_a = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_a);
    @memset(mob_a, 0);
    const start_a = std.time.Instant.now() catch unreachable;
    var ctx_a = CoordCtxA{
        .queues = qa,
        .barrier = &bar_a,
        .split_flag = &flag_a,
        .start = start_a,
        .mobilize_ns = mob_a,
    };
    for (0..n_workers) |i| ths[i] = try std.Thread.spawn(.{}, coordWorkerA, .{ &ctx_a, i });
    std.Thread.sleep(inject_after_ns);
    const inject_a_ns = (std.time.Instant.now() catch unreachable).since(start_a);
    flag_a.store(true, .release);
    for (ths) |t| t.join();
    var max_a: u64 = 0;
    for (mob_a) |v| if (v > max_a) {
        max_a = v;
    };
    const a_lat = max_a - inject_a_ns;

    // ---- Scheme B-FIFO: marker pushed to back ----
    const qbf = try allocator.alloc(WorkQueue, n_workers);
    defer {
        for (qbf) |*q| q.deinit(allocator);
        allocator.free(qbf);
    }
    for (qbf) |*q| q.* = .{};
    for (qbf) |*q| for (0..m_items) |_| try q.pushBack(allocator, .{ .compound = work_ns });
    const mob_bf = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_bf);
    @memset(mob_bf, 0);
    const start_bf = std.time.Instant.now() catch unreachable;
    var ctx_bf = CoordCtxB{ .queues = qbf, .start = start_bf, .mobilize_ns = mob_bf };
    for (0..n_workers) |i| ths[i] = try std.Thread.spawn(.{}, coordWorkerB, .{ &ctx_bf, i });
    std.Thread.sleep(inject_after_ns);
    const inject_bf_ns = (std.time.Instant.now() catch unreachable).since(start_bf);
    for (qbf) |*q| try q.pushBack(allocator, .marker);
    for (ths) |t| t.join();
    var max_bf: u64 = 0;
    for (mob_bf) |v| if (v > max_bf) {
        max_bf = v;
    };
    const bf_lat = max_bf - inject_bf_ns;

    // ---- Scheme B-Priority: marker pushed to front ----
    const qbp = try allocator.alloc(WorkQueue, n_workers);
    defer {
        for (qbp) |*q| q.deinit(allocator);
        allocator.free(qbp);
    }
    for (qbp) |*q| q.* = .{};
    for (qbp) |*q| for (0..m_items) |_| try q.pushBack(allocator, .{ .compound = work_ns });
    const mob_bp = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_bp);
    @memset(mob_bp, 0);
    const start_bp = std.time.Instant.now() catch unreachable;
    var ctx_bp = CoordCtxB{ .queues = qbp, .start = start_bp, .mobilize_ns = mob_bp };
    for (0..n_workers) |i| ths[i] = try std.Thread.spawn(.{}, coordWorkerB, .{ &ctx_bp, i });
    std.Thread.sleep(inject_after_ns);
    const inject_bp_ns = (std.time.Instant.now() catch unreachable).since(start_bp);
    for (qbp) |*q| try q.pushFront(allocator, .marker);
    for (ths) |t| t.join();
    var max_bp: u64 = 0;
    for (mob_bp) |v| if (v > max_bp) {
        max_bp = v;
    };
    const bp_lat = max_bp - inject_bp_ns;

    return .{ .a_lat_ns = a_lat, .b_fifo_lat_ns = bf_lat, .b_pri_lat_ns = bp_lat };
}

// ─── Lock-free variant of the coordination bench ────────────────────
//
// Same shootout as above but with a bounded lock-free MPSC ring per
// worker instead of mutex+condvar. Per-slot atomic ready flag; producers
// fetchAdd tail; single consumer advances head. pushFront only supports
// the marker variant (sets a separate atomic flag the consumer checks
// first). Ring capacity must be power-of-2; sized large enough that the
// bench doesn't wrap.

const LFSlot = struct {
    ready: std.atomic.Value(u32) align(64) = .{ .raw = 0 },
    item: WorkItem = undefined,
};

const LockFreeQ = struct {
    buf: []LFSlot,
    mask: usize,
    head: std.atomic.Value(usize) align(64) = .{ .raw = 0 },
    tail: std.atomic.Value(usize) align(64) = .{ .raw = 0 },
    priority: std.atomic.Value(u32) align(64) = .{ .raw = 0 },

    fn init(allocator: std.mem.Allocator, cap_pow2: usize) !LockFreeQ {
        std.debug.assert(@popCount(cap_pow2) == 1);
        const buf = try allocator.alloc(LFSlot, cap_pow2);
        for (buf) |*s| s.* = .{};
        return .{ .buf = buf, .mask = cap_pow2 - 1 };
    }

    fn deinit(self: *LockFreeQ, allocator: std.mem.Allocator) void {
        allocator.free(self.buf);
        self.* = undefined;
    }

    fn pushBack(self: *LockFreeQ, item: WorkItem) void {
        const t = self.tail.fetchAdd(1, .acq_rel);
        const slot = &self.buf[t & self.mask];
        // Wait for slot to be empty (ring wrap-around — shouldn't fire if cap is big enough)
        while (slot.ready.load(.acquire) != 0) std.atomic.spinLoopHint();
        slot.item = item;
        slot.ready.store(1, .release);
    }

    fn pushFrontMarker(self: *LockFreeQ) void {
        self.priority.store(1, .release);
    }

    fn pop(self: *LockFreeQ) WorkItem {
        if (self.priority.swap(0, .acq_rel) != 0) return .marker;
        const h = self.head.load(.monotonic);
        const slot = &self.buf[h & self.mask];
        while (slot.ready.load(.acquire) == 0) {
            std.atomic.spinLoopHint();
            // Re-check priority in case marker arrives while we're polling empty.
            if (self.priority.swap(0, .acq_rel) != 0) return .marker;
        }
        const item = slot.item;
        slot.ready.store(0, .release);
        self.head.store(h + 1, .release);
        return item;
    }
};

const CoordCtxA_LF = struct {
    queues: []LockFreeQ,
    barrier: *SpinBarrier,
    split_flag: *std.atomic.Value(bool),
    start: std.time.Instant,
    mobilize_ns: []u64,
};

const CoordCtxB_LF = struct {
    queues: []LockFreeQ,
    start: std.time.Instant,
    mobilize_ns: []u64,
};

fn coordWorkerA_LF(ctx: *CoordCtxA_LF, idx: usize) void {
    var sense: bool = false;
    while (true) {
        ctx.barrier.wait(&sense);
        if (ctx.split_flag.load(.acquire)) {
            const now = std.time.Instant.now() catch return;
            ctx.mobilize_ns[idx] = now.since(ctx.start);
            return;
        }
        const item = ctx.queues[idx].pop();
        switch (item) {
            .compound => |ns| spin(ns),
            .stop => return,
            .marker => unreachable,
        }
    }
}

fn coordWorkerB_LF(ctx: *CoordCtxB_LF, idx: usize) void {
    while (true) {
        const item = ctx.queues[idx].pop();
        switch (item) {
            .compound => |ns| spin(ns),
            .marker => {
                const now = std.time.Instant.now() catch return;
                ctx.mobilize_ns[idx] = now.since(ctx.start);
                return;
            },
            .stop => return,
        }
    }
}

fn coordSteadyLF(
    allocator: std.mem.Allocator,
    n_workers: usize,
    k_items: usize,
    work_ns: u64,
) !SteadyResult {
    const ring_cap = std.math.ceilPowerOfTwo(usize, k_items + 8) catch unreachable;

    // === Scheme A on lock-free queue ===
    const qa = try allocator.alloc(LockFreeQ, n_workers);
    defer {
        for (qa) |*q| q.deinit(allocator);
        allocator.free(qa);
    }
    for (qa) |*q| q.* = try LockFreeQ.init(allocator, ring_cap);
    for (qa) |*q| {
        for (0..k_items) |_| q.pushBack(.{ .compound = work_ns });
        q.pushBack(.stop);
    }
    var bar_a = SpinBarrier.init(n_workers);
    var flag_a = std.atomic.Value(bool).init(false);
    const mob_a = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_a);
    @memset(mob_a, 0);
    const ths_a = try allocator.alloc(std.Thread, n_workers);
    defer allocator.free(ths_a);
    const start_a = std.time.Instant.now() catch unreachable;
    var ctx_a = CoordCtxA_LF{
        .queues = qa,
        .barrier = &bar_a,
        .split_flag = &flag_a,
        .start = start_a,
        .mobilize_ns = mob_a,
    };
    for (0..n_workers) |i| ths_a[i] = try std.Thread.spawn(.{}, coordWorkerA_LF, .{ &ctx_a, i });
    for (ths_a) |t| t.join();
    const a_ns = (std.time.Instant.now() catch unreachable).since(start_a);

    // === Scheme B on lock-free queue ===
    const qb = try allocator.alloc(LockFreeQ, n_workers);
    defer {
        for (qb) |*q| q.deinit(allocator);
        allocator.free(qb);
    }
    for (qb) |*q| q.* = try LockFreeQ.init(allocator, ring_cap);
    for (qb) |*q| {
        for (0..k_items) |_| q.pushBack(.{ .compound = work_ns });
        q.pushBack(.stop);
    }
    const mob_b = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_b);
    @memset(mob_b, 0);
    const ths_b = try allocator.alloc(std.Thread, n_workers);
    defer allocator.free(ths_b);
    const start_b = std.time.Instant.now() catch unreachable;
    var ctx_b = CoordCtxB_LF{ .queues = qb, .start = start_b, .mobilize_ns = mob_b };
    for (0..n_workers) |i| ths_b[i] = try std.Thread.spawn(.{}, coordWorkerB_LF, .{ &ctx_b, i });
    for (ths_b) |t| t.join();
    const b_ns = (std.time.Instant.now() catch unreachable).since(start_b);

    return .{ .a_ns = a_ns, .b_ns = b_ns, .ideal_ns = k_items * work_ns };
}

fn coordMobilizeLF(
    allocator: std.mem.Allocator,
    n_workers: usize,
    m_items: usize,
    work_ns: u64,
    inject_after_ns: u64,
) !MobilizeResult {
    const ring_cap = std.math.ceilPowerOfTwo(usize, m_items + 8) catch unreachable;
    const ths = try allocator.alloc(std.Thread, n_workers);
    defer allocator.free(ths);

    // ---- Scheme A ----
    const qa = try allocator.alloc(LockFreeQ, n_workers);
    defer {
        for (qa) |*q| q.deinit(allocator);
        allocator.free(qa);
    }
    for (qa) |*q| q.* = try LockFreeQ.init(allocator, ring_cap);
    for (qa) |*q| for (0..m_items) |_| q.pushBack(.{ .compound = work_ns });
    var bar_a = SpinBarrier.init(n_workers);
    var flag_a = std.atomic.Value(bool).init(false);
    const mob_a = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_a);
    @memset(mob_a, 0);
    const start_a = std.time.Instant.now() catch unreachable;
    var ctx_a = CoordCtxA_LF{
        .queues = qa,
        .barrier = &bar_a,
        .split_flag = &flag_a,
        .start = start_a,
        .mobilize_ns = mob_a,
    };
    for (0..n_workers) |i| ths[i] = try std.Thread.spawn(.{}, coordWorkerA_LF, .{ &ctx_a, i });
    std.Thread.sleep(inject_after_ns);
    const inject_a_ns = (std.time.Instant.now() catch unreachable).since(start_a);
    flag_a.store(true, .release);
    for (ths) |t| t.join();
    var max_a: u64 = 0;
    for (mob_a) |v| if (v > max_a) {
        max_a = v;
    };

    // ---- Scheme B-FIFO ----
    const qbf = try allocator.alloc(LockFreeQ, n_workers);
    defer {
        for (qbf) |*q| q.deinit(allocator);
        allocator.free(qbf);
    }
    for (qbf) |*q| q.* = try LockFreeQ.init(allocator, ring_cap);
    for (qbf) |*q| for (0..m_items) |_| q.pushBack(.{ .compound = work_ns });
    const mob_bf = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_bf);
    @memset(mob_bf, 0);
    const start_bf = std.time.Instant.now() catch unreachable;
    var ctx_bf = CoordCtxB_LF{ .queues = qbf, .start = start_bf, .mobilize_ns = mob_bf };
    for (0..n_workers) |i| ths[i] = try std.Thread.spawn(.{}, coordWorkerB_LF, .{ &ctx_bf, i });
    std.Thread.sleep(inject_after_ns);
    const inject_bf_ns = (std.time.Instant.now() catch unreachable).since(start_bf);
    for (qbf) |*q| q.pushBack(.marker);
    for (ths) |t| t.join();
    var max_bf: u64 = 0;
    for (mob_bf) |v| if (v > max_bf) {
        max_bf = v;
    };

    // ---- Scheme B-Priority ----
    const qbp = try allocator.alloc(LockFreeQ, n_workers);
    defer {
        for (qbp) |*q| q.deinit(allocator);
        allocator.free(qbp);
    }
    for (qbp) |*q| q.* = try LockFreeQ.init(allocator, ring_cap);
    for (qbp) |*q| for (0..m_items) |_| q.pushBack(.{ .compound = work_ns });
    const mob_bp = try allocator.alloc(u64, n_workers);
    defer allocator.free(mob_bp);
    @memset(mob_bp, 0);
    const start_bp = std.time.Instant.now() catch unreachable;
    var ctx_bp = CoordCtxB_LF{ .queues = qbp, .start = start_bp, .mobilize_ns = mob_bp };
    for (0..n_workers) |i| ths[i] = try std.Thread.spawn(.{}, coordWorkerB_LF, .{ &ctx_bp, i });
    std.Thread.sleep(inject_after_ns);
    const inject_bp_ns = (std.time.Instant.now() catch unreachable).since(start_bp);
    for (qbp) |*q| q.pushFrontMarker();
    for (ths) |t| t.join();
    var max_bp: u64 = 0;
    for (mob_bp) |v| if (v > max_bp) {
        max_bp = v;
    };

    return .{
        .a_lat_ns = max_a - inject_a_ns,
        .b_fifo_lat_ns = max_bf - inject_bf_ns,
        .b_pri_lat_ns = max_bp - inject_bp_ns,
    };
}

fn coordSchemeCompareLockFree(allocator: std.mem.Allocator) !void {
    const N: usize = 16;
    std.debug.print(
        "\nCoordination scheme (LOCK-FREE ring): A vs B-FIFO vs B-Priority  (N={d})\n" ++
            "==============================================================\n",
        .{N},
    );

    std.debug.print("  steady-state throughput:\n", .{});
    const ks = [_]struct { work: u64, k: usize, label: []const u8 }{
        .{ .work = 10_000, .k = 500, .label = " 10µs" },
        .{ .work = 100_000, .k = 100, .label = "100µs" },
        .{ .work = 1_000_000, .k = 30, .label = "  1ms" },
    };
    for (ks) |cfg| {
        const r = try coordSteadyLF(allocator, N, cfg.k, cfg.work);
        const a_ms = @as(f64, @floatFromInt(r.a_ns)) / 1e6;
        const b_ms = @as(f64, @floatFromInt(r.b_ns)) / 1e6;
        const ideal_ms = @as(f64, @floatFromInt(r.ideal_ns)) / 1e6;
        const a_oh = (a_ms - ideal_ms) / ideal_ms * 100;
        const b_oh = (b_ms - ideal_ms) / ideal_ms * 100;
        std.debug.print(
            "    work={s} K={d:>4}  ideal={d:>6.2}ms  A={d:>6.2}ms ({d:>5.1}% oh)   B={d:>6.2}ms ({d:>5.1}% oh)\n",
            .{ cfg.label, cfg.k, ideal_ms, a_ms, a_oh, b_ms, b_oh },
        );
    }

    std.debug.print("\n  mobilization latency:\n", .{});
    const ms = [_]struct { work: u64, m: usize, inject: u64, label: []const u8 }{
        .{ .work = 100_000, .m = 400, .inject = 5_000_000, .label = "100µs" },
        .{ .work = 1_000_000, .m = 50, .inject = 10_000_000, .label = "  1ms" },
    };
    for (ms) |cfg| {
        const r = try coordMobilizeLF(allocator, N, cfg.m, cfg.work, cfg.inject);
        std.debug.print(
            "    work={s}  A={d:>8.1}µs   B-FIFO={d:>9.1}µs   B-Priority={d:>7.1}µs\n",
            .{
                cfg.label,
                @as(f64, @floatFromInt(r.a_lat_ns)) / 1e3,
                @as(f64, @floatFromInt(r.b_fifo_lat_ns)) / 1e3,
                @as(f64, @floatFromInt(r.b_pri_lat_ns)) / 1e3,
            },
        );
    }
}

fn coordSchemeCompare(allocator: std.mem.Allocator) !void {
    const N: usize = 16;

    std.debug.print(
        "\nCoordination scheme: A (per-iter barrier) vs B-FIFO vs B-Priority  (N={d} workers)\n" ++
            "==============================================================\n",
        .{N},
    );

    std.debug.print("  steady-state throughput (per-iter overhead, no splits):\n", .{});
    const ks = [_]struct { work: u64, k: usize, label: []const u8 }{
        .{ .work = 10_000, .k = 500, .label = " 10µs" },
        .{ .work = 100_000, .k = 100, .label = "100µs" },
        .{ .work = 1_000_000, .k = 30, .label = "  1ms" },
    };
    for (ks) |cfg| {
        const r = try coordSteady(allocator, N, cfg.k, cfg.work);
        const a_ms = @as(f64, @floatFromInt(r.a_ns)) / 1e6;
        const b_ms = @as(f64, @floatFromInt(r.b_ns)) / 1e6;
        const ideal_ms = @as(f64, @floatFromInt(r.ideal_ns)) / 1e6;
        const a_oh = (a_ms - ideal_ms) / ideal_ms * 100;
        const b_oh = (b_ms - ideal_ms) / ideal_ms * 100;
        std.debug.print(
            "    work={s} K={d:>4}  ideal={d:>6.2}ms  A={d:>6.2}ms ({d:>5.1}% oh)   B={d:>6.2}ms ({d:>5.1}% oh)\n",
            .{ cfg.label, cfg.k, ideal_ms, a_ms, a_oh, b_ms, b_oh },
        );
    }

    std.debug.print("\n  mobilization latency (worst worker's time from inject → split sense):\n", .{});
    const ms = [_]struct { work: u64, m: usize, inject: u64, label: []const u8 }{
        .{ .work = 100_000, .m = 400, .inject = 5_000_000, .label = "100µs" },
        .{ .work = 1_000_000, .m = 50, .inject = 10_000_000, .label = "  1ms" },
    };
    for (ms) |cfg| {
        const r = try coordMobilize(allocator, N, cfg.m, cfg.work, cfg.inject);
        std.debug.print(
            "    work={s}  A={d:>8.1}µs   B-FIFO={d:>9.1}µs   B-Priority={d:>7.1}µs\n",
            .{
                cfg.label,
                @as(f64, @floatFromInt(r.a_lat_ns)) / 1e3,
                @as(f64, @floatFromInt(r.b_fifo_lat_ns)) / 1e3,
                @as(f64, @floatFromInt(r.b_pri_lat_ns)) / 1e3,
            },
        );
    }
}

// ─── Queue throughput shootout (algorithmic floor) ──────────────────
//
// Pure push/pop, M producers slamming the queue, 1 consumer draining.
// No spin work — measures the queue's raw ceiling. Compares:
//   1. Mutex+condvar MPSC (the current baseline, busy-spin pop)
//   2. Vyukov-style bounded lock-free MPSC (cmpxchg tail + seq slots)
//   3. Sharded SPSC (M SPSC rings, consumer rotates)
//
// All three use power-of-two ring sizes large enough that producers
// don't wrap-and-block during the measurement window.

// Mutex queue with busy-spin pop (no condvar — for high-throughput pop
// path where empty is rare). Reuses WorkItem from above.
const ThroughputMutexQ = struct {
    m: std.Thread.Mutex = .{},
    items: std.ArrayListUnmanaged(WorkItem) = .empty,
    head: usize = 0,

    fn pushBack(self: *ThroughputMutexQ, allocator: std.mem.Allocator, item: WorkItem) !void {
        self.m.lock();
        defer self.m.unlock();
        try self.items.append(allocator, item);
    }

    fn pop(self: *ThroughputMutexQ) ?WorkItem {
        self.m.lock();
        defer self.m.unlock();
        if (self.head >= self.items.items.len) return null;
        const item = self.items.items[self.head];
        self.head += 1;
        return item;
    }

    fn deinit(self: *ThroughputMutexQ, allocator: std.mem.Allocator) void {
        self.items.deinit(allocator);
        self.* = undefined;
    }
};

// Vyukov bounded MPSC: each slot has a sequence number indicating
// whose round it's ready for. Producer CASes tail forward and waits
// until slot.seq == claimed_tail (slot empty for that round), writes
// item, then sets seq = tail+1 (slot full). Consumer reads slot at
// head when seq == head+1 (full for this round), sets seq = head+cap
// (empty for next wrap-around). No mutex; pure atomics.

const VyukovSlot = struct {
    seq: std.atomic.Value(usize) align(64) = .{ .raw = 0 },
    item: WorkItem = undefined,
};

const VyukovMpsc = struct {
    buf: []VyukovSlot,
    cap: usize,
    mask: usize,
    head: std.atomic.Value(usize) align(64) = .{ .raw = 0 },
    tail: std.atomic.Value(usize) align(64) = .{ .raw = 0 },

    fn init(allocator: std.mem.Allocator, cap_pow2: usize) !VyukovMpsc {
        std.debug.assert(@popCount(cap_pow2) == 1);
        const buf = try allocator.alloc(VyukovSlot, cap_pow2);
        for (buf, 0..) |*s, i| s.* = .{ .seq = .{ .raw = i }, .item = undefined };
        return .{ .buf = buf, .cap = cap_pow2, .mask = cap_pow2 - 1 };
    }

    fn deinit(self: *VyukovMpsc, allocator: std.mem.Allocator) void {
        allocator.free(self.buf);
        self.* = undefined;
    }

    fn pushBack(self: *VyukovMpsc, item: WorkItem) void {
        while (true) {
            const t = self.tail.load(.monotonic);
            const slot = &self.buf[t & self.mask];
            const seq = slot.seq.load(.acquire);
            if (seq == t) {
                if (self.tail.cmpxchgWeak(t, t + 1, .monotonic, .monotonic) == null) {
                    slot.item = item;
                    slot.seq.store(t + 1, .release);
                    return;
                }
                // CAS failed; retry
            } else {
                // Slot not ready (wrap not yet consumed); brief spin then retry
                std.atomic.spinLoopHint();
            }
        }
    }

    fn pop(self: *VyukovMpsc) ?WorkItem {
        const h = self.head.load(.monotonic);
        const slot = &self.buf[h & self.mask];
        const seq = slot.seq.load(.acquire);
        if (seq != h + 1) return null;
        const item = slot.item;
        slot.seq.store(h + self.cap, .release);
        self.head.store(h + 1, .release);
        return item;
    }
};

// Sharded SPSC: M producer rings, one consumer that rotates through them.
const SpscRing = struct {
    buf: []WorkItem,
    cap: usize,
    mask: usize,
    head: std.atomic.Value(usize) align(64) = .{ .raw = 0 },
    tail: std.atomic.Value(usize) align(64) = .{ .raw = 0 },

    fn init(allocator: std.mem.Allocator, cap_pow2: usize) !SpscRing {
        std.debug.assert(@popCount(cap_pow2) == 1);
        return .{
            .buf = try allocator.alloc(WorkItem, cap_pow2),
            .cap = cap_pow2,
            .mask = cap_pow2 - 1,
        };
    }

    fn deinit(self: *SpscRing, allocator: std.mem.Allocator) void {
        allocator.free(self.buf);
        self.* = undefined;
    }

    fn pushBack(self: *SpscRing, item: WorkItem) void {
        const t = self.tail.load(.monotonic);
        // Spin if full (single-producer, only this thread writes tail).
        while (t -% self.head.load(.acquire) >= self.cap) std.atomic.spinLoopHint();
        self.buf[t & self.mask] = item;
        self.tail.store(t +% 1, .release);
    }

    fn pop(self: *SpscRing) ?WorkItem {
        const h = self.head.load(.monotonic);
        const t = self.tail.load(.acquire);
        if (h == t) return null;
        const item = self.buf[h & self.mask];
        self.head.store(h +% 1, .release);
        return item;
    }
};

// ── Producer/consumer driver fns ──

fn producerMutex(q: *ThroughputMutexQ, allocator: std.mem.Allocator, count: usize) void {
    var i: usize = 0;
    while (i < count) : (i += 1) q.pushBack(allocator, .{ .compound = i }) catch @panic("OOM");
}

fn producerVyukov(q: *VyukovMpsc, count: usize) void {
    var i: usize = 0;
    while (i < count) : (i += 1) q.pushBack(.{ .compound = i });
}

fn producerSpsc(r: *SpscRing, count: usize) void {
    var i: usize = 0;
    while (i < count) : (i += 1) r.pushBack(.{ .compound = i });
}

fn benchMutex(allocator: std.mem.Allocator, M: usize, total: usize) !f64 {
    var q = ThroughputMutexQ{};
    defer q.deinit(allocator);
    // Pre-reserve so producer-side alloc isn't measured as queue contention.
    try q.items.ensureTotalCapacity(allocator, total);
    const per = total / M;
    const ths = try allocator.alloc(std.Thread, M);
    defer allocator.free(ths);
    const start = std.time.Instant.now() catch unreachable;
    for (0..M) |i| ths[i] = try std.Thread.spawn(.{}, producerMutex, .{ &q, allocator, per });
    var consumed: usize = 0;
    while (consumed < total) {
        if (q.pop()) |_| consumed += 1 else std.atomic.spinLoopHint();
    }
    for (ths) |t| t.join();
    const elapsed_ns = (std.time.Instant.now() catch unreachable).since(start);
    return @as(f64, @floatFromInt(total)) * 1e9 / @as(f64, @floatFromInt(elapsed_ns));
}

fn benchVyukov(allocator: std.mem.Allocator, M: usize, total: usize, cap: usize) !f64 {
    var q = try VyukovMpsc.init(allocator, cap);
    defer q.deinit(allocator);
    const per = total / M;
    const ths = try allocator.alloc(std.Thread, M);
    defer allocator.free(ths);
    const start = std.time.Instant.now() catch unreachable;
    for (0..M) |i| ths[i] = try std.Thread.spawn(.{}, producerVyukov, .{ &q, per });
    var consumed: usize = 0;
    while (consumed < total) {
        if (q.pop()) |_| consumed += 1 else std.atomic.spinLoopHint();
    }
    for (ths) |t| t.join();
    const elapsed_ns = (std.time.Instant.now() catch unreachable).since(start);
    return @as(f64, @floatFromInt(total)) * 1e9 / @as(f64, @floatFromInt(elapsed_ns));
}

fn benchSharded(allocator: std.mem.Allocator, M: usize, total: usize, cap_each: usize) !f64 {
    const rings = try allocator.alloc(SpscRing, M);
    defer {
        for (rings) |*r| r.deinit(allocator);
        allocator.free(rings);
    }
    for (rings) |*r| r.* = try SpscRing.init(allocator, cap_each);
    const per = total / M;
    const ths = try allocator.alloc(std.Thread, M);
    defer allocator.free(ths);
    const start = std.time.Instant.now() catch unreachable;
    for (0..M) |i| ths[i] = try std.Thread.spawn(.{}, producerSpsc, .{ &rings[i], per });
    // Consumer: rotate through rings.
    var consumed: usize = 0;
    var idx: usize = 0;
    while (consumed < total) {
        if (rings[idx].pop()) |_| consumed += 1;
        idx = (idx + 1) % M;
    }
    for (ths) |t| t.join();
    const elapsed_ns = (std.time.Instant.now() catch unreachable).since(start);
    return @as(f64, @floatFromInt(total)) * 1e9 / @as(f64, @floatFromInt(elapsed_ns));
}

fn coordQueueShootout(allocator: std.mem.Allocator) !void {
    const TOTAL: usize = 2_000_000;
    const MS = [_]usize{ 1, 4, 8, 16 };
    const CAP: usize = 1 << 14; // 16k; big enough to avoid full-blocking

    std.debug.print(
        "\nQueue throughput shootout — pure push/pop, no work  (2M ops per cell, ring cap 16k)\n" ++
            "==============================================================\n" ++
            "                       M=1        M=4        M=8       M=16   (Mops/s)\n",
        .{},
    );

    std.debug.print("  mutex+spin pop      ", .{});
    for (MS) |m| {
        const rate = try benchMutex(allocator, m, TOTAL);
        std.debug.print("{d:>7.2}   ", .{rate / 1e6});
    }
    std.debug.print("\n", .{});

    std.debug.print("  Vyukov MPSC (LF)    ", .{});
    for (MS) |m| {
        const rate = try benchVyukov(allocator, m, TOTAL, CAP);
        std.debug.print("{d:>7.2}   ", .{rate / 1e6});
    }
    std.debug.print("\n", .{});

    std.debug.print("  sharded SPSC        ", .{});
    for (MS) |m| {
        const rate = try benchSharded(allocator, m, TOTAL, CAP);
        std.debug.print("{d:>7.2}   ", .{rate / 1e6});
    }
    std.debug.print("\n", .{});
}

fn occContentionSweep(allocator: std.mem.Allocator) !void {
    // 1ms/item handler, N=64: enough width for 16t early rounds, K=1 1t
    // stays around 2s (N²/2K × 1ms) so the bench is profilable in ~10s.
    const N: usize = 64;
    const WORK_NS: u64 = 1_000_000; // 1ms CPU/handler
    const ks = [_]usize{ 1, 4, 16, 64 };
    const ts = [_]usize{ 1, 2, 4, 8, 16 };
    const cpus = std.Thread.getCpuCount() catch 0;

    std.debug.print(
        "\nOCC contention × threads sweep  (N={d}, work={d}µs CPU-spin, {d} cpus)\n" ++
            "  K = distinct keys (K=1 all-conflict → serial fallback; K=N no conflict)\n" ++
            "==============================================================\n",
        .{ N, WORK_NS / 1000, cpus },
    );
    for (ks) |k| {
        std.debug.print("  K={d:<3}  (rounds≈⌈N/K⌉)\n", .{k});
        var base_ns: u64 = 0;
        for (ts) |t| {
            const r = try drainParallel(allocator, N, k, t, WORK_NS, 1.0); // pure re-exec
            if (t == 1) base_ns = r.wall_ns;
            const ms = @as(f64, @floatFromInt(r.wall_ns)) / 1e6;
            const cps = @as(f64, @floatFromInt(N)) * 1e9 / @as(f64, @floatFromInt(r.wall_ns));
            const sx = if (r.wall_ns == 0) 0 else @as(f64, @floatFromInt(base_ns)) /
                @as(f64, @floatFromInt(r.wall_ns));
            std.debug.print(
                "    {d}t  {d:>8.2}ms  {d:>9.1} req/s  rounds={d:>3}  execs={d:>5}  {d:>5.2}× speedup\n",
                .{ t, ms, cps, r.rounds, r.execs, sx },
            );
        }
    }
}

// Three strategies across contention at fixed threads:
//   reexec   = fb_threshold 1.0 (never fall back)
//   always   = fb_threshold 0.0 (fall back on any abort)
//   aria     = fb_threshold 0.9 (deterministic per-round abort-rate gate)
// All serializable (drainParallel panics otherwise). The point: the
// Aria gate should track the *better* of reexec/always per K without
// being told which — picking optimistic at low/moderate contention and
// the locking fallback only when a round is conflict-saturated. The
// 0.9 value is workload-tuned (work size, threads); the faithful part
// is the deterministic per-round mechanism, not the constant.
fn occFallbackCompare(allocator: std.mem.Allocator) !void {
    // 1ms/item handler, N=64.
    const N: usize = 64;
    const WORK_NS: u64 = 1_000_000; // 1ms CPU/handler
    const T: usize = 16;
    const ARIA_THRESHOLD: f64 = 0.9;
    const ks = [_]usize{ 1, 4, 16, 32, 64 };

    const rps = struct {
        fn f(n: usize, wall_ns: u64) f64 {
            return if (wall_ns == 0) 0 else @as(f64, @floatFromInt(n)) * 1e9 /
                @as(f64, @floatFromInt(wall_ns));
        }
    }.f;

    std.debug.print(
        "\nreq/s: re-exec vs always-fallback vs Aria-gated  (N={d}, {d}t, work={d}µs, gate={d:.2})\n" ++
            "  all serializable; Aria gate should auto-pick the better req/s per K\n" ++
            "==============================================================\n",
        .{ N, T, WORK_NS / 1000, ARIA_THRESHOLD },
    );
    for (ks) |k| {
        const re = try drainParallel(allocator, N, k, T, WORK_NS, 1.0);
        const al = try drainParallel(allocator, N, k, T, WORK_NS, 0.0);
        const ar = try drainParallel(allocator, N, k, T, WORK_NS, ARIA_THRESHOLD);
        const re_rps = rps(N, re.wall_ns);
        const al_rps = rps(N, al.wall_ns);
        const ar_rps = rps(N, ar.wall_ns);
        const best = @max(re_rps, al_rps);
        const tag = if (ar_rps >= best * 0.95) "✓ picks best" else "✗ off best";
        std.debug.print(
            "  K={d:<3}  reexec {d:>8.1} req/s   always {d:>8.1} req/s   " ++
                "aria {d:>8.1} req/s (r={d:>2})  {s}\n",
            .{ k, re_rps, al_rps, ar_rps, ar.rounds, tag },
        );
    }
}

fn benchGetOverlay(allocator: std.mem.Allocator) !Sample {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    try m.createStore(1);
    try m.flush();
    const num_keys: usize = 10_000;
    {
        var lease = try m.acquire(1);
        defer lease.release();
        const t = try lease.beginTxn();
        var key_buf: [KEY_LEN]u8 = undefined;
        const value = [_]u8{42} ** VAL_SIZE;
        var k: usize = 0;
        while (k < num_keys) : (k += 1) {
            const key = writeKey(&key_buf, k);
            try t.put(key, &value);
        }
        try t.commit();
        // Don't flush — keep all data in main_overlay.
    }
    var lease = try m.acquire(1);
    defer lease.release();

    const ops: usize = 100_000;
    const latencies = try allocator.alloc(u64, ops);
    var rng = std.Random.DefaultPrng.init(42);
    var key_buf: [KEY_LEN]u8 = undefined;

    var timer = try std.time.Timer.start();
    const start = timer.read();
    var i: usize = 0;
    while (i < ops) : (i += 1) {
        const k = rng.random().uintLessThan(usize, num_keys);
        const key = writeKey(&key_buf, k);
        const op_start = timer.read();
        const got = try lease.get(allocator, key);
        latencies[i] = timer.read() - op_start;
        if (got) |g| allocator.free(g);
    }
    const total = timer.read() - start;
    std.mem.sort(u64, latencies, {}, std.sort.asc(u64));
    return .{
        .name = "lease.get   (overlay hit, 10k keys)",
        .ops = ops,
        .total_ns = total,
        .latencies_ns = latencies,
    };
}

fn benchGetLmdb(allocator: std.mem.Allocator) !Sample {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    try m.createStore(1);
    const num_keys: usize = 10_000;
    {
        var lease = try m.acquire(1);
        defer lease.release();
        const t = try lease.beginTxn();
        var key_buf: [KEY_LEN]u8 = undefined;
        const value = [_]u8{42} ** VAL_SIZE;
        var k: usize = 0;
        while (k < num_keys) : (k += 1) {
            const key = writeKey(&key_buf, k);
            try t.put(key, &value);
        }
        try t.commit();
    }
    try m.flush(); // drain to LMDB so reads bypass main_overlay
    var lease = try m.acquire(1);
    defer lease.release();

    const ops: usize = 100_000;
    const latencies = try allocator.alloc(u64, ops);
    var rng = std.Random.DefaultPrng.init(42);
    var key_buf: [KEY_LEN]u8 = undefined;

    var timer = try std.time.Timer.start();
    const start = timer.read();
    var i: usize = 0;
    while (i < ops) : (i += 1) {
        const k = rng.random().uintLessThan(usize, num_keys);
        const key = writeKey(&key_buf, k);
        const op_start = timer.read();
        const got = try lease.get(allocator, key);
        latencies[i] = timer.read() - op_start;
        if (got) |g| allocator.free(g);
    }
    const total = timer.read() - start;
    std.mem.sort(u64, latencies, {}, std.sort.asc(u64));
    return .{
        .name = "lease.get   (LMDB hit, 10k keys flushed)",
        .ops = ops,
        .total_ns = total,
        .latencies_ns = latencies,
    };
}

fn benchDurabilize(allocator: std.mem.Allocator) !Sample {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    try m.createStore(1);
    try m.flush();

    const iterations: usize = 100;
    const writes_per_dur: usize = 1_000;
    const latencies = try allocator.alloc(u64, iterations);

    var key_buf: [KEY_LEN]u8 = undefined;
    const value = [_]u8{0} ** VAL_SIZE;

    var timer = try std.time.Timer.start();
    const start = timer.read();
    var iter: usize = 0;
    var key_counter: usize = 0;
    while (iter < iterations) : (iter += 1) {
        // Setup phase (not counted): accumulate writes_per_dur entries
        // in main_overlay.
        {
            var lease = try m.acquire(1);
            defer lease.release();
            var t = try lease.beginTxn();
            var j: usize = 0;
            while (j < writes_per_dur) : (j += 1) {
                const key = writeKey(&key_buf, key_counter);
                try t.put(key, &value);
                key_counter += 1;
            }
            try t.commit();
        }
        // Measured: the durabilize itself.
        const dur_start = timer.read();
        try m.flush();
        latencies[iter] = timer.read() - dur_start;
    }
    const total = timer.read() - start;
    std.mem.sort(u64, latencies, {}, std.sort.asc(u64));
    return .{
        .name = "durabilize  (1k writes accumulated)",
        .ops = iterations,
        .total_ns = total,
        .latencies_ns = latencies,
    };
}

// ─── multi-threaded ────────────────────────────────────────────────

const WorkerCtx = struct {
    manifest: *kvexp.Manifest,
    tenant: u64,
    ops: usize,
    latencies: []u64,
    err: std.atomic.Value(usize) = .init(0),
};

fn putWorker(ctx: *WorkerCtx) void {
    putWorkerInner(ctx) catch |e| {
        _ = ctx.err.cmpxchgStrong(0, @intFromError(e), .acq_rel, .acquire);
    };
}

fn putWorkerInner(ctx: *WorkerCtx) !void {
    var lease = try ctx.manifest.acquire(ctx.tenant);
    defer lease.release();
    var key_buf: [KEY_LEN]u8 = undefined;
    const value = [_]u8{0} ** VAL_SIZE;
    var timer = try std.time.Timer.start();
    var i: usize = 0;
    while (i < ctx.ops) : (i += 1) {
        const key = writeKey(&key_buf, i);
        const op_start = timer.read();
        const t = try lease.beginTxn();
        try t.put(key, &value);
        try t.commit();
        ctx.latencies[i] = timer.read() - op_start;
    }
}

fn benchMultiTenantParallel(
    allocator: std.mem.Allocator,
    num_threads: usize,
    name: []const u8,
) !Sample {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    var i: usize = 0;
    while (i < num_threads) : (i += 1) try m.createStore(@intCast(i));
    try m.flush();

    const ops_per_thread: usize = 25_000;
    const total_ops = ops_per_thread * num_threads;

    var per_thread_lats: [][]u64 = try allocator.alloc([]u64, num_threads);
    defer {
        for (per_thread_lats) |p| allocator.free(p);
        allocator.free(per_thread_lats);
    }
    var ctxs = try allocator.alloc(WorkerCtx, num_threads);
    defer allocator.free(ctxs);
    var threads = try allocator.alloc(std.Thread, num_threads);
    defer allocator.free(threads);

    var t_idx: usize = 0;
    while (t_idx < num_threads) : (t_idx += 1) {
        per_thread_lats[t_idx] = try allocator.alloc(u64, ops_per_thread);
        ctxs[t_idx] = .{
            .manifest = m,
            .tenant = @intCast(t_idx),
            .ops = ops_per_thread,
            .latencies = per_thread_lats[t_idx],
        };
    }

    var timer = try std.time.Timer.start();
    const start = timer.read();
    t_idx = 0;
    while (t_idx < num_threads) : (t_idx += 1) {
        threads[t_idx] = try std.Thread.spawn(.{}, putWorker, .{&ctxs[t_idx]});
    }
    for (threads) |th| th.join();
    const total = timer.read() - start;

    for (ctxs) |c| {
        if (c.err.load(.acquire) != 0) return error.WorkerErrored;
    }

    const all_lats = try allocator.alloc(u64, total_ops);
    var off: usize = 0;
    for (per_thread_lats) |p| {
        @memcpy(all_lats[off..][0..p.len], p);
        off += p.len;
    }
    std.mem.sort(u64, all_lats, {}, std.sort.asc(u64));

    return .{
        .name = name,
        .ops = total_ops,
        .total_ns = total,
        .latencies_ns = all_lats,
    };
}

// ─── contended single-tenant reads (rove kvdirect shape) ───────────
//
// Mirrors rove's read-only kv.get path: ALL threads hit ONE tenant
// (kvdirect is a single store), data already durable in LMDB, "request"
// = REQ_GETS point reads. Three modes isolate where the cost is:
//
//  .per_get_acquire     acquire+get+release per get  — exactly rove's
//                        no-active-txn path (kvstore.zig get()).
//  .acquire_once        acquire once, REQ_GETS lease.get, release —
//                        amortizes the per-tenant dispatch_lock.
//  .read_view           acquire, beginTxn, beginReadView, REQ_GETS
//                        txn.get, endReadView, commit — the batched
//                        path rove's read-only route does NOT use.
//
// Run at 1/2/4/8 threads on the SAME tenant. If ops/sec stays flat (or
// ops/sec/thread collapses ~1/N) as threads rise, the path is convoyed
// on a shared lock, not CPU-bound — the thing the rove-side profile's
// on-CPU symbol attribution hides. No per-op timer in the hot loop so
// the loop is perf-clean; we report throughput + per-thread scaling.

const ReadMode = enum { per_get_acquire, acquire_once, read_view };

const REQ_GETS: usize = 200; // matches kv_read_profile.sh (200 kv.get/request)
const READ_TENANT: u64 = 0;
const READ_NUM_KEYS: usize = 10_000;

const ReadCtx = struct {
    manifest: *kvexp.Manifest,
    allocator: std.mem.Allocator,
    mode: ReadMode,
    ops: usize,
    seed: u64,
    err: std.atomic.Value(usize) = .init(0),
};

fn readWorker(ctx: *ReadCtx) void {
    readWorkerInner(ctx) catch |e| {
        _ = ctx.err.cmpxchgStrong(0, @intFromError(e), .acq_rel, .acquire);
    };
}

fn readWorkerInner(ctx: *ReadCtx) !void {
    var rng = std.Random.DefaultPrng.init(ctx.seed);
    var key_buf: [KEY_LEN]u8 = undefined;
    const m = ctx.manifest;
    var done: usize = 0;
    while (done < ctx.ops) {
        const this_req = @min(REQ_GETS, ctx.ops - done);
        switch (ctx.mode) {
            .per_get_acquire => {
                var g: usize = 0;
                while (g < this_req) : (g += 1) {
                    const k = rng.random().uintLessThan(usize, READ_NUM_KEYS);
                    const key = writeKey(&key_buf, k);
                    var lease = try m.acquire(READ_TENANT);
                    defer lease.release();
                    if (try lease.get(ctx.allocator, key)) |v| ctx.allocator.free(v);
                }
            },
            .acquire_once => {
                var lease = try m.acquire(READ_TENANT);
                defer lease.release();
                var g: usize = 0;
                while (g < this_req) : (g += 1) {
                    const k = rng.random().uintLessThan(usize, READ_NUM_KEYS);
                    const key = writeKey(&key_buf, k);
                    if (try lease.get(ctx.allocator, key)) |v| ctx.allocator.free(v);
                }
            },
            .read_view => {
                var lease = try m.acquire(READ_TENANT);
                defer lease.release();
                var t = try lease.beginTxn();
                try t.beginReadView();
                var g: usize = 0;
                while (g < this_req) : (g += 1) {
                    const k = rng.random().uintLessThan(usize, READ_NUM_KEYS);
                    const key = writeKey(&key_buf, k);
                    if (try t.get(ctx.allocator, key)) |v| ctx.allocator.free(v);
                }
                t.endReadView();
                try t.commit();
            },
        }
        done += this_req;
    }
}

fn benchReadContended(
    allocator: std.mem.Allocator,
    mode: ReadMode,
    num_threads: usize,
) !void {
    const m = try freshManifest(allocator);
    defer destroyManifest(allocator, m);
    try m.createStore(READ_TENANT);
    {
        var lease = try m.acquire(READ_TENANT);
        defer lease.release();
        const t = try lease.beginTxn();
        var key_buf: [KEY_LEN]u8 = undefined;
        const value = [_]u8{42} ** VAL_SIZE;
        var k: usize = 0;
        while (k < READ_NUM_KEYS) : (k += 1)
            try t.put(writeKey(&key_buf, k), &value);
        try t.commit();
    }
    try m.flush(); // durable in LMDB — reads bypass main_overlay

    const ops_per_thread: usize = 50_000;
    const total_ops = ops_per_thread * num_threads;

    var ctxs = try allocator.alloc(ReadCtx, num_threads);
    defer allocator.free(ctxs);
    const threads = try allocator.alloc(std.Thread, num_threads);
    defer allocator.free(threads);

    for (ctxs, 0..) |*c, i| c.* = .{
        .manifest = m,
        .allocator = allocator,
        .mode = mode,
        .ops = ops_per_thread,
        .seed = 0x9E37 +% @as(u64, i),
    };

    var timer = try std.time.Timer.start();
    const start = timer.read();
    for (threads, 0..) |*th, i|
        th.* = try std.Thread.spawn(.{}, readWorker, .{&ctxs[i]});
    for (threads) |th| th.join();
    const total = timer.read() - start;

    for (ctxs) |c|
        if (c.err.load(.acquire) != 0) return error.WorkerErrored;

    const ops_sec = @as(f64, @floatFromInt(total_ops)) * 1e9 /
        @as(f64, @floatFromInt(total));
    std.debug.print(
        "  {s:<18} {d:>2}t  {d:>10} ops  {d:>12.0} ops/sec  {d:>11.0} ops/sec/thread\n",
        .{ @tagName(mode), num_threads, total_ops, ops_sec, ops_sec / @as(f64, @floatFromInt(num_threads)) },
    );
}

// ─── main ──────────────────────────────────────────────────────────

pub fn main() !void {
    const allocator = std.heap.c_allocator;

    std.debug.print("\nkvexp benchmark — keys 16B, values 100B, ReleaseFast\n", .{});
    std.debug.print("==============================================================\n\n", .{});

    var samples: [16]Sample = undefined;
    var count: usize = 0;

    samples[count] = try benchPutCommit(allocator);
    count += 1;
    samples[count] = try benchPutBatch(allocator);
    count += 1;
    samples[count] = try benchIntentSerial(allocator);
    count += 1;
    samples[count] = try benchIntentDetCheck(allocator);
    count += 1;
    samples[count] = try benchGetOverlay(allocator);
    count += 1;
    samples[count] = try benchGetLmdb(allocator);
    count += 1;
    samples[count] = try benchDurabilize(allocator);
    count += 1;
    samples[count] = try benchMultiTenantParallel(allocator, 1, "parallel    (1 thread,  1 tenant)");
    count += 1;
    samples[count] = try benchMultiTenantParallel(allocator, 2, "parallel    (2 threads, 2 tenants)");
    count += 1;
    samples[count] = try benchMultiTenantParallel(allocator, 4, "parallel    (4 threads, 4 tenants)");
    count += 1;
    samples[count] = try benchMultiTenantParallel(allocator, 8, "parallel    (8 threads, 8 tenants)");
    count += 1;

    for (samples[0..count]) |*s| {
        printSample(s.*);
        s.deinit(allocator);
    }

    try occDrainDemo(allocator);
    try occContentionSweep(allocator);
    try occFallbackCompare(allocator);
    try multiTenantCompoundCompare(allocator);
    try hotTenantSplitSweep(allocator);
    try chainAtomicVsPrefixPeel(allocator);
    try coordSchemeCompare(allocator);
    // coordSchemeCompareLockFree is slow due to priority.swap-on-every-pop
    // and isn't load-bearing for the design — keep code, skip from main.
    // try coordSchemeCompareLockFree(allocator);
    try coordQueueShootout(allocator);

    std.debug.print(
        "\ncontended single-tenant reads (rove kvdirect shape, 200 gets/req)\n" ++
            "  scaling signal: flat ops/sec or collapsing ops/sec/thread = lock convoy\n" ++
            "==============================================================\n\n",
        .{},
    );
    inline for (.{ ReadMode.per_get_acquire, ReadMode.acquire_once, ReadMode.read_view }) |mode| {
        for ([_]usize{ 1, 2, 4, 8 }) |nt|
            try benchReadContended(allocator, mode, nt);
        std.debug.print("\n", .{});
    }

    cleanFiles();
}
