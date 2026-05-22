//! Multi-tenant manifest over LMDB with per-tenant chains of nested
//! transactions and a blessed stack of immutable per-commit layers.
//!
//! Architecture:
//!
//!   Manifest
//!   ├─ LMDB env (durable state)
//!   │    ├─ "_meta"   (raft_apply_idx watermark)
//!   │    ├─ "_stores" (directory of tenant ids)
//!   │    └─ "s_<hex>" sub-DBI per tenant
//!   │
//!   └─ per-tenant TenantState (in memory, lazy)
//!        ├─ blessed: stack of immutable *Layer  ← confirmed writes
//!        │                                       pending durabilize,
//!        │                                       newest at the end,
//!        │                                       refcounted
//!        └─ chain of open top-level Txns (in raft propose order)
//!              each Txn has:
//!              ├─ overlay   (this txn's writes, mutable while alive)
//!              ├─ sealed: ?*Layer  (immutable form, set when a
//!              │                    successor opens above or at solo
//!              │                    commit slow path)
//!              └─ open_child  ← LIFO stack: at most one savepoint open
//!                                (the savepoint can itself have one open, etc.)
//!
//! Writes go through Txns, which are opened from a `StoreLease`.
//! `Manifest.acquire(tenant_id)` takes the per-tenant dispatch lock
//! and returns a `StoreLease`; `lease.beginTxn()` opens a new top-
//! level Txn at the tail of that tenant's chain (sealing the prior
//! tail's overlay into an immutable Layer in the process — see
//! `Txn.sealed`). `Txn.put` / `Txn.delete` land in the txn's own
//! overlay. `Txn.savepoint()` pushes a child Txn whose parent is this
//! one — savepoints stack LIFO (single `open_child` slot). The lease
//! may be released as soon as dispatch is done; the Txn lives in the
//! chain until its own commit / rollback.
//!
//! Reads walk inside-out: savepoint stack → enclosing top-level Txn's
//! chain backward (consulting either each Txn's sealed Layer or its
//! mutable overlay, as appropriate) → tenant's blessed stack
//! (newest → oldest) → LMDB read txn. Cross-tenant in-flight state
//! is never visible; lease-based reads and `Snapshot` see only the
//! blessed stack plus LMDB.
//!
//! Commit:
//!   - Top-level Txn: must be the chain head (raft-oldest); seals
//!     the Txn's overlay (if not already sealed by a successor open)
//!     and appends the resulting Layer to the per-tenant blessed
//!     stack (pointer move, no data copy); unlinks from chain.
//!     EXCEPTION — read-only + speculation-free fast path: if the
//!     Txn has no writes AND no read in this Txn (or any of its
//!     savepoints) resolved against a chain predecessor's overlay,
//!     commit() splices the Txn out of the chain in place, with no
//!     chain-head requirement. The application can ask up-front with
//!     `Txn.canSkipRaftPropose()` and skip the raft propose entirely
//!     for such Txns.
//!   - Savepoint: merges into parent.overlay; pops the parent's
//!     open_child slot.
//!
//! Rollback:
//!   - Top-level Txn: drops self AND every successor in the chain.
//!     Matches raft's tail-rejection semantics; on leadership loss
//!     the integration calls rollback on the oldest pending txn and
//!     everything past it falls. NOTE: a Txn that already took the
//!     read-only fast-path commit is no longer in the chain, and so
//!     is not reached by a cascade. That is intentional — its result
//!     was speculation-free, so a tail rollback cannot invalidate it.
//!   - Savepoint: drops self and any nested sub-savepoint.
//!
//! Durabilize:
//!   - Snapshots pending createStore/dropStore, takes the length of
//!     each tenant's blessed stack (the "fold prefix"), opens one
//!     LMDB write txn, writes every blessed Layer's entries
//!     (oldest→newest, so newer wins per key) + the raft watermark in
//!     one commit, then removes the folded prefix from each stack
//!     and releases the stack's refs.
//!   - Continuity is structural: the data remains in `blessed` for
//!     the entire LMDB-commit window; the read walk descends blessed
//!     before LMDB, so no key is ever momentarily absent.
//!   - Open txns are unaffected; their writes will land on the
//!     blessed stack when they commit, and be folded at the next
//!     durabilize.
//!   - Snapshots opened before this durabilize keep their own refs to
//!     the folded layers and continue reading the layered view; only
//!     the stack's refs are released.

const std = @import("std");
const lmdb = @import("lmdb.zig");
const overlay_mod = @import("overlay.zig");
const Overlay = overlay_mod.Overlay;
const OverlayEntry = overlay_mod.OverlayEntry;
const Layer = overlay_mod.Layer;

pub const InitOptions = struct {
    /// Maximum number of stores (LMDB sub-DBIs). Plus 2 reserved for
    /// `_meta` and `_stores`. Fixed at env open.
    max_stores: u32 = 65534,
    /// LMDB mmap size in bytes. Sparse — only touched pages cost RAM.
    max_map_size: usize = 16 * 1024 * 1024 * 1024,
    no_meta_sync: bool = false,
    no_sync: bool = false,
    /// Per-store cap on the *combined* size, in bytes, of the
    /// tenant's blessed Layer stack plus the current writer's
    /// `Txn.overlay`. 0 = unlimited (default; pre-cap behavior).
    ///
    /// Enforced at `Txn.put`: if adding this key+value would push the
    /// (blessed_bytes + this_txn.overlay.bytes) sum over the cap, the
    /// put returns `error.OverlayCapExceeded` *without* mutating
    /// state. Host policy then chooses the response — typically
    /// rollback this Txn, run a durabilize to fold the blessed stack,
    /// and retry. Backpressure becomes the application's call.
    ///
    /// Conservative: doesn't account for in-flight *sibling* Txns on
    /// the same tenant (the chain), and doesn't account for dedup
    /// against existing entries (overwrites are counted as additions
    /// against the cap). Tighten in a follow-up if needed.
    max_overlay_bytes_per_store: usize = 0,
};

pub const SpecificError = error{
    StoreAlreadyExists,
    StoreNotFound,
    ManifestPoisoned,
    InvalidSnapshotFormat,
    UnsupportedSnapshotVersion,
    /// Tried to commit a top-level Txn that wasn't the chain head.
    NotChainHead,
    /// Tried to commit/rollback a Txn that has an open savepoint
    /// child. Close the inner one first (LIFO).
    SavepointStillOpen,
    /// Put would push this tenant's in-memory overlay over the
    /// configured `max_overlay_bytes_per_store`. Caller should
    /// rollback + durabilize + retry, or drop the request.
    OverlayCapExceeded,
    /// beginReadView() called while this Txn already has an open
    /// read view.
    ReadViewAlreadyOpen,
    /// refreshReadView() called with no open read view.
    NoReadView,
};

const META_DBI_NAME: [:0]const u8 = "_meta";
const STORES_DBI_NAME: [:0]const u8 = "_stores";
const META_RAFT_APPLY_KEY: []const u8 = "raft_apply_idx";

/// Magic at byte 0 of a checkpoint blob (Phase 2e.D). Distinct from
/// `LAYER_BLOB_MAGIC` so a single-Layer blob can't be mistaken for
/// a checkpoint. Bytes on disk: 0x4B 0x56 0x43 0x50 ("KVCP" — kvexp
/// checkpoint, little-endian).
pub const CHECKPOINT_BLOB_MAGIC: u32 = 0x5043564B;

/// Current version of the checkpoint blob encoding. Bumped only
/// when the on-disk multi-Layer container format changes; older
/// blobs are refused so the caller can migrate deliberately.
pub const CHECKPOINT_BLOB_VERSION: u8 = 1;

/// Header = magic(4) + version(1) + tenant_id(8) + layer_count(4)
/// + total_layer_bytes(8) = 25 bytes. Trailer = SHA-256 = 32 bytes.
const CHECKPOINT_BLOB_HEADER_SIZE: usize = 25;
const CHECKPOINT_BLOB_TRAILER_SIZE: usize = 32;

fn storeDbiName(id: u64, buf: *[19]u8) [:0]const u8 {
    return std.fmt.bufPrintZ(buf, "s_{x:0>16}", .{id}) catch unreachable;
}

fn encodeStoreIdKey(id: u64, buf: *[8]u8) []const u8 {
    std.mem.writeInt(u64, buf, id, .big);
    return buf;
}

fn decodeStoreIdKey(bytes: []const u8) u64 {
    std.debug.assert(bytes.len == 8);
    return std.mem.readInt(u64, bytes[0..8], .big);
}

// ─── Metrics ────────────────────────────────────────────────────────

/// Lock-free duration histogram. Bucket boundaries match Prometheus's
/// default `prometheus.DefBuckets` (5 ms .. 10 s, in seconds) translated
/// to nanoseconds. Counts are stored non-cumulatively for cheap
/// observation; `snapshot()` returns cumulative counts so the result
/// drops directly into Prometheus's `_bucket{le="..."}` lines.
pub const Histogram = struct {
    /// Upper bounds of each non-+Inf bucket, in nanoseconds. The
    /// implicit +Inf bucket at index `bucket_bounds_nanos.len` catches
    /// every observation that exceeds the largest bound.
    pub const bucket_bounds_nanos = [_]u64{
        5_000_000, //    5 ms
        10_000_000, //   10 ms
        25_000_000, //   25 ms
        50_000_000, //   50 ms
        100_000_000, //  100 ms
        250_000_000, //  250 ms
        500_000_000, //  500 ms
        1_000_000_000, //  1 s
        2_500_000_000, //  2.5 s
        5_000_000_000, //  5 s
        10_000_000_000, // 10 s
    };
    pub const bucket_count = bucket_bounds_nanos.len + 1; // includes +Inf

    buckets: [bucket_count]std.atomic.Value(u64) = @splat(std.atomic.Value(u64).init(0)),
    sum_nanos: std.atomic.Value(u64) = .init(0),

    pub fn observe(self: *Histogram, nanos: u64) void {
        var bucket_idx: usize = bucket_bounds_nanos.len; // +Inf default
        var i: usize = 0;
        while (i < bucket_bounds_nanos.len) : (i += 1) {
            if (nanos <= bucket_bounds_nanos[i]) {
                bucket_idx = i;
                break;
            }
        }
        _ = self.buckets[bucket_idx].fetchAdd(1, .monotonic);
        _ = self.sum_nanos.fetchAdd(nanos, .monotonic);
    }

    fn snapshot(self: *const Histogram) HistogramSnapshot {
        var snap: HistogramSnapshot = .{
            .buckets = undefined,
            .sum_nanos = self.sum_nanos.load(.acquire),
            .count = 0,
        };
        var cum: u64 = 0;
        var i: usize = 0;
        while (i < bucket_count) : (i += 1) {
            cum += self.buckets[i].load(.acquire);
            snap.buckets[i] = cum;
        }
        snap.count = cum;
        return snap;
    }
};

/// Point-in-time copy of a Histogram. `buckets` is cumulative (matches
/// Prometheus's bucket convention): `buckets[i]` is the number of
/// observations whose value was ≤ `Histogram.bucket_bounds_nanos[i]`,
/// and `buckets[bucket_count - 1]` is the +Inf bucket = total count.
pub const HistogramSnapshot = struct {
    buckets: [Histogram.bucket_count]u64,
    sum_nanos: u64,
    count: u64,
};

/// Per-thread shard for the hottest counters. Each shard occupies a
/// full cache line so adjacent shards never share one — and threads
/// map to shards via TLS-cached `gettid() & (HOT_SHARDS - 1)`, so a
/// given thread always hits the same shard. Snapshot sums across all
/// shards.
///
/// Sharded counters here are the ones called per-API-op
/// (put / delete / get / bytes_put). Less-frequent counters (txn
/// commit/rollback, lifecycle, durabilize, gauges) live unsharded on
/// `Metrics` directly — sharding them would just waste memory.
///
/// Note: `active_leases` and `active_snapshots` aren't stored as
/// gauges; they're derived from `leases_acquired - leases_released`
/// (and similarly for snapshots) at snapshot time. Two monotonic
/// counters shard cleanly; a fetchSub-style gauge does not.
pub const HotShard = extern struct {
    put: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(0),
    bytes_put: std.atomic.Value(u64) = .init(0),
    get: std.atomic.Value(u64) = .init(0),
    delete: std.atomic.Value(u64) = .init(0),
    acquire: std.atomic.Value(u64) = .init(0),
    try_acquire: std.atomic.Value(u64) = .init(0),
    try_acquire_contended: std.atomic.Value(u64) = .init(0),
    leases_acquired: std.atomic.Value(u64) = .init(0),
    leases_released: std.atomic.Value(u64) = .init(0),
    txn_commit: std.atomic.Value(u64) = .init(0),
    txn_rollback: std.atomic.Value(u64) = .init(0),
    savepoint_commit: std.atomic.Value(u64) = .init(0),
    savepoint_rollback: std.atomic.Value(u64) = .init(0),
    _pad: [hot_shard_padding]u8 = @splat(0),

    const counter_bytes = 13 * @sizeOf(u64);
    const total_size = std.mem.alignForward(usize, counter_bytes, std.atomic.cache_line);
    const hot_shard_padding = total_size - counter_bytes;
};

comptime {
    if (@sizeOf(HotShard) != HotShard.total_size) {
        @compileError("HotShard size mismatch");
    }
    if (@sizeOf(HotShard) % std.atomic.cache_line != 0) {
        @compileError("HotShard must be a multiple of cache_line");
    }
}

/// Power-of-two count; thread→shard mapping uses `tid & (HOT_SHARDS - 1)`.
/// 64 is generous for any thread pool size we'd encounter and costs
/// ~4 KiB per Manifest, which is negligible.
pub const HOT_SHARDS: usize = 64;

// Per-thread cached shard index. Computed once per thread on first
// metric increment; subsequent ops are a TLS load + array offset.
// Shared across all Manifests in the same process (different Manifests
// have their own shard arrays, but the *index* mapping per thread is
// the same — that's fine).
threadlocal var tls_hot_shard_idx: usize = 0;
threadlocal var tls_hot_shard_mapped: bool = false;

inline fn currentHotShardIdx() usize {
    if (!tls_hot_shard_mapped) {
        const tid: u64 = @intCast(std.Thread.getCurrentId());
        tls_hot_shard_idx = @intCast(tid & (HOT_SHARDS - 1));
        tls_hot_shard_mapped = true;
    }
    return tls_hot_shard_idx;
}

/// Atomic counters and gauges for production observability. Each
/// counter is monotonically increasing; gauges go up and down. Reading
/// individual fields is lock-free; reading the full snapshot via
/// `Manifest.metricsSnapshot()` is point-in-time per-field but not
/// linearized across fields (which is fine for monitoring).
///
/// Counter naming follows Prometheus convention: `*_total` for monotonic
/// counters, no suffix for gauges.
pub const Metrics = struct {
    // Hot (sharded across cache lines): per-API-op and per-lease-cycle
    // counters. See HotShard for the full set.
    hot_shards: [HOT_SHARDS]HotShard align(std.atomic.cache_line) = @splat(.{}),

    // Cold (single atomic): lifecycle, durability, snapshot opens,
    // poison. These fire at "every checkpoint" frequency or rarer.
    create_store_total: std.atomic.Value(u64) = .init(0),
    drop_store_total: std.atomic.Value(u64) = .init(0),
    durabilize_total: std.atomic.Value(u64) = .init(0),
    durabilize_failed_total: std.atomic.Value(u64) = .init(0),
    snapshot_open_total: std.atomic.Value(u64) = .init(0),
    snapshot_close_total: std.atomic.Value(u64) = .init(0),
    poison_total: std.atomic.Value(u64) = .init(0),

    // Duration distributions. durabilize is the main one (one fsync
    // boundary per checkpoint); snapshot_open captures every
    // openSnapshot, useful for tracking state-transfer overhead.
    durabilize_duration: Histogram = .{},
    snapshot_open_duration: Histogram = .{},

    // ── hot-path helpers (sharded) ─────────────────────────────────

    inline fn currentShard(self: *Metrics) *HotShard {
        return &self.hot_shards[currentHotShardIdx()];
    }

    pub inline fn recordPut(self: *Metrics, bytes: u64) void {
        const s = self.currentShard();
        _ = s.put.fetchAdd(1, .monotonic);
        _ = s.bytes_put.fetchAdd(bytes, .monotonic);
    }

    pub inline fn recordDelete(self: *Metrics) void {
        _ = self.currentShard().delete.fetchAdd(1, .monotonic);
    }

    pub inline fn recordGet(self: *Metrics) void {
        _ = self.currentShard().get.fetchAdd(1, .monotonic);
    }

    pub inline fn recordAcquire(self: *Metrics) void {
        const s = self.currentShard();
        _ = s.acquire.fetchAdd(1, .monotonic);
        _ = s.leases_acquired.fetchAdd(1, .monotonic);
    }

    pub inline fn recordTryAcquire(self: *Metrics) void {
        const s = self.currentShard();
        _ = s.try_acquire.fetchAdd(1, .monotonic);
        _ = s.leases_acquired.fetchAdd(1, .monotonic);
    }

    pub inline fn recordTryAcquireContended(self: *Metrics) void {
        _ = self.currentShard().try_acquire_contended.fetchAdd(1, .monotonic);
    }

    pub inline fn recordRelease(self: *Metrics) void {
        _ = self.currentShard().leases_released.fetchAdd(1, .monotonic);
    }

    pub inline fn recordTxnCommit(self: *Metrics) void {
        _ = self.currentShard().txn_commit.fetchAdd(1, .monotonic);
    }

    pub inline fn recordTxnRollback(self: *Metrics) void {
        _ = self.currentShard().txn_rollback.fetchAdd(1, .monotonic);
    }

    pub inline fn recordSavepointCommit(self: *Metrics) void {
        _ = self.currentShard().savepoint_commit.fetchAdd(1, .monotonic);
    }

    pub inline fn recordSavepointRollback(self: *Metrics) void {
        _ = self.currentShard().savepoint_rollback.fetchAdd(1, .monotonic);
    }

    fn snapshot(self: *const Metrics) MetricsSnapshot {
        var put_total: u64 = 0;
        var bytes_put_total: u64 = 0;
        var get_total: u64 = 0;
        var delete_total: u64 = 0;
        var acquire_total: u64 = 0;
        var try_acquire_total: u64 = 0;
        var try_acquire_contended_total: u64 = 0;
        var leases_acquired: u64 = 0;
        var leases_released: u64 = 0;
        var txn_commit_total: u64 = 0;
        var txn_rollback_total: u64 = 0;
        var savepoint_commit_total: u64 = 0;
        var savepoint_rollback_total: u64 = 0;
        for (&self.hot_shards) |*s| {
            put_total += s.put.load(.monotonic);
            bytes_put_total += s.bytes_put.load(.monotonic);
            get_total += s.get.load(.monotonic);
            delete_total += s.delete.load(.monotonic);
            acquire_total += s.acquire.load(.monotonic);
            try_acquire_total += s.try_acquire.load(.monotonic);
            try_acquire_contended_total += s.try_acquire_contended.load(.monotonic);
            leases_acquired += s.leases_acquired.load(.monotonic);
            leases_released += s.leases_released.load(.monotonic);
            txn_commit_total += s.txn_commit.load(.monotonic);
            txn_rollback_total += s.txn_rollback.load(.monotonic);
            savepoint_commit_total += s.savepoint_commit.load(.monotonic);
            savepoint_rollback_total += s.savepoint_rollback.load(.monotonic);
        }
        const open = self.snapshot_open_total.load(.monotonic);
        const closed = self.snapshot_close_total.load(.monotonic);
        return .{
            .create_store_total = self.create_store_total.load(.monotonic),
            .drop_store_total = self.drop_store_total.load(.monotonic),
            .acquire_total = acquire_total,
            .try_acquire_total = try_acquire_total,
            .try_acquire_contended_total = try_acquire_contended_total,
            .txn_commit_total = txn_commit_total,
            .txn_rollback_total = txn_rollback_total,
            .savepoint_commit_total = savepoint_commit_total,
            .savepoint_rollback_total = savepoint_rollback_total,
            .put_total = put_total,
            .delete_total = delete_total,
            .get_total = get_total,
            .bytes_put_total = bytes_put_total,
            .durabilize_total = self.durabilize_total.load(.monotonic),
            .durabilize_failed_total = self.durabilize_failed_total.load(.monotonic),
            .snapshot_open_total = open,
            .poison_total = self.poison_total.load(.monotonic),
            // Gauges derived from monotonic counters: subtract released
            // from acquired. Atomic per-shard reads aren't linearized,
            // so under heavy contention this can momentarily go
            // negative for a few ns. Acceptable for monitoring.
            .active_leases = @as(i64, @intCast(leases_acquired)) -
                @as(i64, @intCast(leases_released)),
            .active_snapshots = @as(i64, @intCast(open)) -
                @as(i64, @intCast(closed)),
            .durabilize_duration = self.durabilize_duration.snapshot(),
            .snapshot_open_duration = self.snapshot_open_duration.snapshot(),
        };
    }
};

/// A point-in-time copy of `Metrics`. Plain values, safe to print, log,
/// or ship to a metrics backend.
pub const MetricsSnapshot = struct {
    create_store_total: u64,
    drop_store_total: u64,
    acquire_total: u64,
    try_acquire_total: u64,
    try_acquire_contended_total: u64,
    txn_commit_total: u64,
    txn_rollback_total: u64,
    savepoint_commit_total: u64,
    savepoint_rollback_total: u64,
    put_total: u64,
    delete_total: u64,
    get_total: u64,
    bytes_put_total: u64,
    durabilize_total: u64,
    durabilize_failed_total: u64,
    snapshot_open_total: u64,
    poison_total: u64,
    active_leases: i64,
    active_snapshots: i64,
    durabilize_duration: HistogramSnapshot,
    snapshot_open_duration: HistogramSnapshot,
};

// ─── Manifest ───────────────────────────────────────────────────────

pub const Manifest = struct {
    allocator: std.mem.Allocator,
    env: lmdb.Env,
    meta_dbi: lmdb.Dbi,
    stores_dbi: lmdb.Dbi,

    /// store_id → DBI handle for durably-registered tenants.
    dbis: std.AutoHashMapUnmanaged(u64, lmdb.Dbi) = .empty,
    pending_creates: std.AutoHashMapUnmanaged(u64, void) = .empty,
    pending_drops: std.AutoHashMapUnmanaged(u64, void) = .empty,
    dbis_lock: std.Thread.Mutex = .{},

    /// store_id → per-tenant in-memory state (blessed Layer stack +
    /// chain of open Txns). Lazily created on first acquire /
    /// lease.beginTxn / write.
    tenants: std.AutoHashMapUnmanaged(u64, *TenantState) = .empty,
    tenants_lock: std.Thread.Mutex = .{},

    poisoned: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Single-caller serializer for durabilize / openSnapshot.
    durabilize_lock: std.Thread.Mutex = .{},

    /// Atomic counters/gauges. Read via `metricsSnapshot()` for a
    /// consistent point-in-time view; the underlying fields are atomic
    /// but reading them individually is not coordinated across fields.
    metrics: Metrics = .{},

    /// See `InitOptions.max_overlay_bytes_per_store`. 0 = unlimited.
    max_overlay_bytes_per_store: usize = 0,

    /// Test-only seam. When set, `durabilize` invokes this once after
    /// every tenant's `main_overlay` has been moved into its draining
    /// slot but before the LMDB write txn commits — i.e. parked inside
    /// the handoff window. Lets tests drive a concurrent read into the
    /// exact instant a key is mid-flight. Always null in production
    /// (zero cost; never written outside the test section).
    durabilize_window_hook: ?*const fn (ctx: *anyopaque) void = null,
    durabilize_window_hook_ctx: ?*anyopaque = null,

    pub fn init(
        self: *Manifest,
        allocator: std.mem.Allocator,
        path: [:0]const u8,
        options: InitOptions,
    ) !void {
        self.* = .{
            .allocator = allocator,
            .env = undefined,
            .meta_dbi = undefined,
            .stores_dbi = undefined,
            .max_overlay_bytes_per_store = options.max_overlay_bytes_per_store,
        };
        self.env = try lmdb.Env.open(path, .{
            .max_dbs = options.max_stores + 2,
            .max_map_size = options.max_map_size,
            .no_meta_sync = options.no_meta_sync,
            .no_sync = options.no_sync,
        });
        errdefer self.env.close();

        // Bootstrap _meta and _stores.
        {
            var txn = try lmdb.Txn.beginWrite(&self.env);
            errdefer txn.abort();
            self.meta_dbi = try txn.openDbi(META_DBI_NAME, true);
            self.stores_dbi = try txn.openDbi(STORES_DBI_NAME, true);
            try txn.commit();
        }
        errdefer self.deinitMaps();

        // Populate `dbis` from `_stores`.
        {
            var txn = try lmdb.Txn.beginWrite(&self.env);
            errdefer txn.abort();
            self.stores_dbi = try txn.openDbi(STORES_DBI_NAME, false);
            self.meta_dbi = try txn.openDbi(META_DBI_NAME, false);

            var cur = try txn.openCursor(self.stores_dbi);
            defer cur.close();
            var pair = try cur.first();
            while (pair) |p| : (pair = try cur.next()) {
                const id = decodeStoreIdKey(p.key);
                var name_buf: [19]u8 = undefined;
                const name = storeDbiName(id, &name_buf);
                const dbi = try txn.openDbi(name, false);
                self.dbis.put(self.allocator, id, dbi) catch
                    @panic("OOM populating dbis map at init");
            }
            try txn.commit();
        }
    }

    fn deinitMaps(self: *Manifest) void {
        self.dbis.deinit(self.allocator);
        self.pending_creates.deinit(self.allocator);
        self.pending_drops.deinit(self.allocator);
        // Drop every tenant's chain (Txns) and then drop the map's
        // reference to each TenantState. If a caller leaked a lease
        // past deinit, the TenantState lingers (refcount > 1) — that's
        // a caller bug; we prefer the leak to a UAF.
        var it = self.tenants.iterator();
        while (it.next()) |entry| {
            const ts = entry.value_ptr.*;
            var cur = ts.chain_head;
            while (cur) |c| {
                const next = c.chain_next;
                c.freeSubtreeLocked();
                cur = next;
            }
            ts.chain_head = null;
            ts.chain_tail = null;
            ts.releaseRef(self.allocator);
        }
        self.tenants.deinit(self.allocator);
    }

    pub fn deinit(self: *Manifest) void {
        self.deinitMaps();
        self.env.close();
        self.* = undefined;
    }

    // ── metrics ─────────────────────────────────────────────────────

    pub fn metricsSnapshot(self: *const Manifest) MetricsSnapshot {
        return self.metrics.snapshot();
    }

    // ── poison ──────────────────────────────────────────────────────

    pub fn isPoisoned(self: *const Manifest) bool {
        return self.poisoned.load(.monotonic);
    }

    fn poison(self: *Manifest) void {
        self.poisoned.store(true, .monotonic);
        _ = self.metrics.poison_total.fetchAdd(1, .monotonic);
    }

    pub fn _testPoison(self: *Manifest) void {
        self.poison();
    }

    inline fn checkAlive(self: *const Manifest) !void {
        if (self.isPoisoned()) return error.ManifestPoisoned;
    }

    // ── stores (durable lifecycle, buffered) ────────────────────────

    pub fn createStore(self: *Manifest, id: u64) !void {
        try self.checkAlive();
        self.dbis_lock.lock();
        defer self.dbis_lock.unlock();
        if (self.hasStoreLocked(id)) return error.StoreAlreadyExists;
        self.pending_creates.put(self.allocator, id, {}) catch
            @panic("OOM in createStore.pending_creates.put");
        _ = self.metrics.create_store_total.fetchAdd(1, .monotonic);
    }

    pub fn dropStore(self: *Manifest, id: u64) !bool {
        try self.checkAlive();

        // Remove the tenants-map entry up front so concurrent acquires
        // start fresh TenantStates (and so we can free this one once
        // every outstanding lease releases). We hold a transient
        // reference to the removed ts via `ts_for_drop`; the defer at
        // the bottom drops that reference, and if no lease holder is
        // outstanding, the TenantState is freed there.
        const ts_for_drop: ?*TenantState = blk: {
            self.tenants_lock.lock();
            defer self.tenants_lock.unlock();
            const kv = self.tenants.fetchRemove(id) orelse break :blk null;
            break :blk kv.value;
        };
        defer if (ts_for_drop) |ts| ts.releaseRef(self.allocator);

        // Wait for any active lease holder. After this lock, no other
        // dispatch path can be operating on this ts.
        //
        // Callers must not hold a lease on `id` from the same thread
        // (would self-deadlock). Per-thread caveat documented in the
        // README.
        if (ts_for_drop) |ts| ts.dispatch_lock.lock();
        defer if (ts_for_drop) |ts| ts.dispatch_lock.unlock();

        self.dbis_lock.lock();
        defer self.dbis_lock.unlock();
        if (!self.hasStoreLocked(id)) return false;

        // Cancel a pending_create that hasn't been durabilized yet.
        if (self.pending_creates.remove(id)) {
            // If the store is also durable (a drop-recreate-drop cycle
            // on the same id), the underlying durable DBI also needs
            // emptying at next durabilize.
            if (self.dbis.contains(id)) {
                self.pending_drops.put(self.allocator, id, {}) catch
                    @panic("OOM in dropStore.pending_drops.put");
            }
        } else {
            // Durable store: queue the drop.
            self.pending_drops.put(self.allocator, id, {}) catch
                @panic("OOM in dropStore.pending_drops.put");
        }

        // Tear down the chain + drop blessed layers. Callers holding
        // pointers to these Txns now hold dangling pointers — the
        // explicit-drop-from-under-you case documented in the README.
        // A snapshot that retained any of these blessed layers keeps
        // them alive past this call via its own refcounts (the
        // operational hazard, not a correctness bug).
        if (ts_for_drop) |ts| {
            ts.lock.lock();
            defer ts.lock.unlock();
            var cur = ts.chain_head;
            while (cur) |c| {
                const next = c.chain_next;
                c.freeSubtreeLocked();
                cur = next;
            }
            ts.chain_head = null;
            ts.chain_tail = null;
            for (ts.blessed.items) |layer| layer.release();
            ts.blessed.clearRetainingCapacity();
            ts.blessed_bytes = 0;
            if (ts.parked_read_txn) |*p| {
                p.abort();
                ts.parked_read_txn = null;
            }
        }
        _ = self.metrics.drop_store_total.fetchAdd(1, .monotonic);
        return true;
    }

    pub fn hasStore(self: *Manifest, id: u64) !bool {
        self.dbis_lock.lock();
        defer self.dbis_lock.unlock();
        return self.hasStoreLocked(id);
    }

    fn hasStoreLocked(self: *const Manifest, id: u64) bool {
        if (self.pending_creates.contains(id)) return true;
        if (self.pending_drops.contains(id)) return false;
        return self.dbis.contains(id);
    }

    pub fn listStores(self: *Manifest, allocator: std.mem.Allocator) ![]u64 {
        self.dbis_lock.lock();
        defer self.dbis_lock.unlock();
        var list: std.ArrayListUnmanaged(u64) = .empty;
        errdefer list.deinit(allocator);
        var it = self.dbis.keyIterator();
        while (it.next()) |id_ptr| {
            if (self.pending_drops.contains(id_ptr.*)) continue;
            try list.append(allocator, id_ptr.*);
        }
        var pc_it = self.pending_creates.keyIterator();
        while (pc_it.next()) |id_ptr| try list.append(allocator, id_ptr.*);
        std.mem.sort(u64, list.items, {}, std.sort.asc(u64));
        return try list.toOwnedSlice(allocator);
    }

    fn lookupDbi(self: *Manifest, id: u64) ?lmdb.Dbi {
        self.dbis_lock.lock();
        defer self.dbis_lock.unlock();
        if (self.pending_drops.contains(id)) return null;
        return self.dbis.get(id);
    }

    // ── tenant state ────────────────────────────────────────────────

    fn getOrCreateTenantState(self: *Manifest, id: u64) !*TenantState {
        self.tenants_lock.lock();
        defer self.tenants_lock.unlock();
        if (self.tenants.get(id)) |ts| {
            ts.retain();
            return ts;
        }
        // Allocate the TenantState before inserting the map entry so a
        // mid-create OOM can't leave the map with a slot whose
        // value_ptr is undefined. (And we crash hard on OOM here
        // anyway — see CLAUDE.md: kvexp sits under raft, so OOM in
        // internal bookkeeping means the process is gone, full stop.)
        const ts = self.allocator.create(TenantState) catch
            @panic("OOM allocating TenantState");
        ts.* = .{};
        // refcount initialized to 1 (the map's reference); retain once
        // more for the caller.
        ts.retain();
        self.tenants.put(self.allocator, id, ts) catch
            @panic("OOM inserting TenantState into tenants map");
        return ts;
    }

    // ── acquire / tryAcquire ────────────────────────────────────────

    /// Take exclusive dispatch ownership of `tenant_id`. Blocks until
    /// any current lease holder releases. The returned `StoreLease` is
    /// the only handle through which `beginTxn`, `get`, or `scanPrefix`
    /// can be issued for this tenant.
    ///
    /// Returns `error.StoreNotFound` if the tenant doesn't exist.
    ///
    /// The lease holder must call `release` to unlock. Other operations
    /// that touch the tenant (durabilize, openSnapshot, lockless cross-
    /// tenant reads) run concurrently — the lease only serializes
    /// dispatch.
    pub fn acquire(self: *Manifest, tenant_id: u64) !StoreLease {
        try self.checkAlive();
        if (!try self.hasStore(tenant_id)) return error.StoreNotFound;
        const ts = try self.getOrCreateTenantState(tenant_id);
        // ts is retained for us; if we exit without producing a lease,
        // we must drop that reference.
        errdefer ts.releaseRef(self.allocator);
        ts.dispatch_lock.lock();
        self.metrics.recordAcquire();
        return .{
            .manifest = self,
            .tenant_id = tenant_id,
            .tenant_state = ts,
        };
    }

    /// Non-blocking variant of `acquire`. Returns null if another
    /// holder already owns the lease.
    pub fn tryAcquire(self: *Manifest, tenant_id: u64) !?StoreLease {
        try self.checkAlive();
        if (!try self.hasStore(tenant_id)) return error.StoreNotFound;
        const ts = try self.getOrCreateTenantState(tenant_id);
        errdefer ts.releaseRef(self.allocator);
        if (!ts.dispatch_lock.tryLock()) {
            ts.releaseRef(self.allocator);
            self.metrics.recordTryAcquireContended();
            return null;
        }
        self.metrics.recordTryAcquire();
        return StoreLease{
            .manifest = self,
            .tenant_id = tenant_id,
            .tenant_state = ts,
        };
    }

    // ── durabilize ──────────────────────────────────────────────────

    pub fn durabilize(self: *Manifest, raft_idx: u64) !void {
        try self.checkAlive();
        self.durabilize_lock.lock();
        defer self.durabilize_lock.unlock();
        errdefer {
            _ = self.metrics.durabilize_failed_total.fetchAdd(1, .monotonic);
            self.poison();
        }
        const start = std.time.Instant.now() catch null;

        // 1. Snapshot pending creates/drops.
        var creates_to_apply: std.ArrayListUnmanaged(u64) = .empty;
        defer creates_to_apply.deinit(self.allocator);
        var drops_to_apply: std.ArrayListUnmanaged(struct { id: u64, dbi: lmdb.Dbi }) = .empty;
        defer drops_to_apply.deinit(self.allocator);
        {
            self.dbis_lock.lock();
            defer self.dbis_lock.unlock();
            var pc_it = self.pending_creates.keyIterator();
            while (pc_it.next()) |id_ptr| creates_to_apply.append(self.allocator, id_ptr.*) catch
                @panic("OOM building creates_to_apply in durabilize");
            var pd_it = self.pending_drops.keyIterator();
            while (pd_it.next()) |id_ptr| {
                const dbi = self.dbis.get(id_ptr.*) orelse continue;
                drops_to_apply.append(self.allocator, .{ .id = id_ptr.*, .dbi = dbi }) catch
                    @panic("OOM building drops_to_apply in durabilize");
            }
        }

        // 2. Enumerate every tenant.
        const TenantPair = struct { id: u64, ts: *TenantState };
        var tenant_pairs: std.ArrayListUnmanaged(TenantPair) = .empty;
        defer tenant_pairs.deinit(self.allocator);
        {
            self.tenants_lock.lock();
            defer self.tenants_lock.unlock();
            var it = self.tenants.iterator();
            while (it.next()) |entry| {
                tenant_pairs.append(self.allocator, .{
                    .id = entry.key_ptr.*,
                    .ts = entry.value_ptr.*,
                }) catch @panic("OOM building tenant_pairs in durabilize");
            }
        }

        // 3. Per-tenant: record the current blessed stack length. The
        //    layers at indices 0..count are this durabilize's payload;
        //    concurrent commits during step 4 will append at indices
        //    >= count and roll into the next cycle.
        //
        //    Phase 2c: no move into a draining slot — the layers stay
        //    in `blessed` and remain visible to readers via the
        //    normal walk (blessed before LMDB). Continuity across the
        //    LMDB commit gap is structural: even after LMDB lands the
        //    data, the read walk keeps returning the blessed copy
        //    until step 5 removes the refs (any concurrent reader in
        //    that window observes data in both blessed and LMDB and
        //    blessed wins, returning the same value).
        const FoldUnit = struct { id: u64, ts: *TenantState, count: usize };
        var to_fold: std.ArrayListUnmanaged(FoldUnit) = .empty;
        defer to_fold.deinit(self.allocator);
        for (tenant_pairs.items) |t| {
            t.ts.lock.lock();
            const n = t.ts.blessed.items.len;
            t.ts.lock.unlock();
            if (n == 0) continue;
            to_fold.append(self.allocator, .{ .id = t.id, .ts = t.ts, .count = n }) catch
                @panic("OOM building to_fold list in durabilize");
        }

        // Test seam: parked in the handoff window — blessed snapshot
        // recorded, LMDB not yet committed.
        if (self.durabilize_window_hook) |hook| hook(self.durabilize_window_hook_ctx.?);

        // 4. Apply everything in one LMDB write txn.
        var txn = try lmdb.Txn.beginWrite(&self.env);
        errdefer txn.abort();

        for (drops_to_apply.items) |d| {
            try txn.dropDbi(d.dbi, false);
            var id_key_buf: [8]u8 = undefined;
            _ = try txn.del(self.stores_dbi, encodeStoreIdKey(d.id, &id_key_buf));
        }

        var new_dbis: std.ArrayListUnmanaged(NewDbi) = .empty;
        defer new_dbis.deinit(self.allocator);
        for (creates_to_apply.items) |id| {
            var name_buf: [19]u8 = undefined;
            const name = storeDbiName(id, &name_buf);
            const dbi = try txn.openDbi(name, true);
            var id_key_buf: [8]u8 = undefined;
            try txn.put(self.stores_dbi, encodeStoreIdKey(id, &id_key_buf), &.{});
            new_dbis.append(self.allocator, .{ .id = id, .dbi = dbi }) catch
                @panic("OOM building new_dbis in durabilize");
        }

        // Per tenant: write each blessed Layer's entries into LMDB.
        // Iterate oldest → newest so the LMDB write txn's last
        // operation per key is the newest blessed value — same final
        // state as the today's drain-then-write. Layers are immutable
        // and pinned by the stack; no lock needed for the iterate.
        for (to_fold.items) |t| {
            const dbi = self.lookupDbiForApply(t.id, new_dbis.items) orelse continue;
            for (t.ts.blessed.items[0..t.count]) |layer| {
                var it = layer.entries.iterator();
                while (it.next()) |e| {
                    switch (e.value_ptr.*) {
                        .value => |v| try txn.put(dbi, e.key_ptr.*, v),
                        .tombstone => _ = try txn.del(dbi, e.key_ptr.*),
                    }
                }
            }
        }

        if (raft_idx != 0) {
            var idx_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &idx_buf, raft_idx, .little);
            try txn.put(self.meta_dbi, META_RAFT_APPLY_KEY, &idx_buf);
        }

        try txn.commit();

        // 5. Bookkeeping + remove folded layers from each tenant's
        //    blessed stack. After this, reads route to LMDB for the
        //    folded keys (the stack no longer has them); any
        //    snapshot opened before this durabilize still holds its
        //    own refs and keeps reading the layered view.
        {
            self.dbis_lock.lock();
            defer self.dbis_lock.unlock();
            for (drops_to_apply.items) |d| {
                _ = self.dbis.remove(d.id);
                _ = self.pending_drops.remove(d.id);
            }
            for (new_dbis.items) |n| {
                self.dbis.put(self.allocator, n.id, n.dbi) catch
                    @panic("OOM in durabilize bookkeeping dbis.put");
                _ = self.pending_creates.remove(n.id);
            }
        }
        for (to_fold.items) |t| {
            t.ts.lock.lock();
            defer t.ts.lock.unlock();
            std.debug.assert(t.ts.blessed.items.len >= t.count);
            var bytes_removed: usize = 0;
            for (t.ts.blessed.items[0..t.count]) |layer| {
                bytes_removed += layer.bytes;
                layer.release();
            }
            const remaining = t.ts.blessed.items.len - t.count;
            // Concurrent commits during step 4 appended at indices
            // >= count; shift them down so blessed[0..remaining] holds
            // the un-folded suffix and the indices line up for the
            // next durabilize.
            std.mem.copyForwards(*Layer, t.ts.blessed.items[0..remaining], t.ts.blessed.items[t.count..]);
            t.ts.blessed.shrinkRetainingCapacity(remaining);
            t.ts.blessed_bytes -= bytes_removed;
        }
        if (start) |s| {
            if (std.time.Instant.now()) |now| {
                self.metrics.durabilize_duration.observe(now.since(s));
            } else |_| {}
        }
        _ = self.metrics.durabilize_total.fetchAdd(1, .monotonic);
    }

    /// Convenience: durabilize without disturbing the raft watermark.
    /// Named `flush` (rather than `commit`) to avoid collision with
    /// `Txn.commit`, which means something completely different.
    pub fn flush(self: *Manifest) !void {
        return self.durabilize(0);
    }

    /// Read the durable raft watermark from LMDB. Returns 0 if no
    /// durabilize has ever written one.
    pub fn durableRaftIdx(self: *Manifest) !u64 {
        var txn = try lmdb.Txn.beginRead(&self.env);
        defer txn.abort();
        const bytes = (try txn.get(self.meta_dbi, META_RAFT_APPLY_KEY)) orelse return 0;
        if (bytes.len != 8) return 0;
        return std.mem.readInt(u64, bytes[0..8], .little);
    }

    const NewDbi = struct { id: u64, dbi: lmdb.Dbi };

    fn lookupDbiForApply(self: *Manifest, id: u64, new_dbis: []const NewDbi) ?lmdb.Dbi {
        for (new_dbis) |n| if (n.id == id) return n.dbi;
        self.dbis_lock.lock();
        defer self.dbis_lock.unlock();
        return self.dbis.get(id);
    }

    // ── checkpoint (Phase 2e.D) ─────────────────────────────────────
    //
    // A *checkpoint blob* is one self-contained byte sequence holding
    // every blessed Layer for one tenant, plus a manifest of layer
    // sizes and a trailing integrity hash. aria treats it as an
    // opaque artifact: it uploads it via its `Sink` (Phase 2e.aria.B),
    // content-addresses it by `Layer.hash` per layer, and uses
    // `installCheckpoint` to restore.
    //
    // The format is deterministic — two manifests with identical
    // blessed stacks produce byte-identical blobs, so two replicas
    // can compare checkpoint blob hashes as a coarse divergence
    // tripwire complementing the per-layer one (2e.aria.A).

    /// Concatenated multi-Layer blob covering an entire tenant's
    /// blessed stack at the moment of capture. Plus the per-layer
    /// content hashes, extracted in pass for aria's index.
    pub const CheckpointBlob = struct {
        /// Owns the bytes (allocator below).
        blob: []u8,
        /// Per-layer `Layer.hash()` values, in stack order
        /// (oldest first). Allows aria to build its sync-table
        /// entry without re-deserializing.
        layer_hashes: []const [32]u8,
        allocator: std.mem.Allocator,

        pub fn deinit(self: *CheckpointBlob) void {
            self.allocator.free(self.blob);
            self.allocator.free(self.layer_hashes);
            self.* = undefined;
        }
    };

    pub const CheckpointBlobError = error{
        CheckpointBlobTruncated,
        CheckpointBlobBadMagic,
        CheckpointBlobUnsupportedVersion,
        CheckpointBlobCorrupt,
        CheckpointTargetNotEmpty,
    };

    /// Serialize the current blessed Layer stack for `tenant` into
    /// one self-contained blob (Phase 2e.D). Holds `durabilize_lock`
    /// so no concurrent fold can shrink the stack mid-serialize; the
    /// blob captures whatever was blessed at entry.
    ///
    /// Format:
    ///
    ///     Header (25 bytes):
    ///         u32  CHECKPOINT_BLOB_MAGIC      (little-endian)
    ///         u8   CHECKPOINT_BLOB_VERSION
    ///         u64  tenant_id                  (informational)
    ///         u32  layer_count
    ///         u64  total_layer_bytes          (sanity sum)
    ///
    ///     Size table (8·layer_count bytes):
    ///         u64  size of each layer blob, oldest first
    ///
    ///     Layer blobs (concatenated):
    ///         each is a full `Layer.serialize` blob — magic,
    ///         version, entries, its own trailing integrity hash
    ///
    ///     Trailer (32 bytes):
    ///         [32]u8  SHA-256(header || size table || layer blobs)
    ///
    /// Returns `error.StoreNotFound` if the tenant doesn't exist.
    /// An empty blessed stack returns a valid blob with
    /// `layer_count = 0` — aria can sniff that and skip uploading.
    pub fn serializeBlessed(self: *Manifest, tenant: u64, allocator: std.mem.Allocator) !CheckpointBlob {
        try self.checkAlive();
        self.durabilize_lock.lock();
        defer self.durabilize_lock.unlock();

        // The tenant must exist durably; the in-memory TenantState
        // may or may not be allocated yet (it's lazy — only created
        // on the first `acquire`). A tenant with no TenantState has
        // an empty blessed stack by construction.
        if (!try self.hasStore(tenant)) return error.StoreNotFound;

        const ts_opt: ?*TenantState = blk: {
            self.tenants_lock.lock();
            defer self.tenants_lock.unlock();
            if (self.tenants.get(tenant)) |ts_ptr| {
                ts_ptr.retain();
                break :blk ts_ptr;
            }
            break :blk null;
        };
        defer if (ts_opt) |ts| ts.releaseRef(self.allocator);

        // Snapshot the blessed stack under tenant lock; retain each
        // Layer so a concurrent commit appending above can't shift
        // them under us. (durabilize_lock blocks fold; commit-side
        // append is still possible, but appends at index >= n so the
        // 0..n prefix is stable.) If there's no TenantState the
        // stack is empty.
        var n: usize = 0;
        var layers: []*Layer = &.{};
        var layers_owned = false;
        if (ts_opt) |ts| {
            ts.lock.lock();
            n = ts.blessed.items.len;
            if (n > 0) {
                layers = try allocator.alloc(*Layer, n);
                layers_owned = true;
                for (ts.blessed.items, 0..) |l, i| layers[i] = l.retain();
            }
            ts.lock.unlock();
        }
        defer if (layers_owned) {
            for (layers) |l| l.release();
            allocator.free(layers);
        };

        // Per-layer: serialize once, hash once. Build the size table
        // + hash list in pass.
        const layer_blobs = try allocator.alloc([]u8, n);
        defer {
            for (layer_blobs) |b| allocator.free(b);
            allocator.free(layer_blobs);
        }
        var hashes = try allocator.alloc([32]u8, n);
        errdefer allocator.free(hashes);

        var total_layer_bytes: u64 = 0;
        for (layers, 0..) |l, i| {
            layer_blobs[i] = try l.serialize(allocator);
            hashes[i] = l.hash();
            total_layer_bytes += layer_blobs[i].len;
        }

        const header_size: usize = CHECKPOINT_BLOB_HEADER_SIZE;
        const size_table_size: usize = 8 * n;
        const trailer_size: usize = CHECKPOINT_BLOB_TRAILER_SIZE;
        const total_size: usize = header_size + size_table_size + @as(usize, @intCast(total_layer_bytes)) + trailer_size;

        const out = try allocator.alloc(u8, total_size);
        errdefer allocator.free(out);

        var pos: usize = 0;
        std.mem.writeInt(u32, out[pos..][0..4], CHECKPOINT_BLOB_MAGIC, .little);
        pos += 4;
        out[pos] = CHECKPOINT_BLOB_VERSION;
        pos += 1;
        std.mem.writeInt(u64, out[pos..][0..8], tenant, .little);
        pos += 8;
        std.mem.writeInt(u32, out[pos..][0..4], @intCast(n), .little);
        pos += 4;
        std.mem.writeInt(u64, out[pos..][0..8], total_layer_bytes, .little);
        pos += 8;
        std.debug.assert(pos == header_size);

        for (layer_blobs) |b| {
            std.mem.writeInt(u64, out[pos..][0..8], @intCast(b.len), .little);
            pos += 8;
        }

        for (layer_blobs) |b| {
            @memcpy(out[pos..][0..b.len], b);
            pos += b.len;
        }
        std.debug.assert(pos == total_size - trailer_size);

        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        sha.update(out[0..pos]);
        sha.final(out[pos..][0..32]);

        return .{
            .blob = out,
            .layer_hashes = hashes,
            .allocator = allocator,
        };
    }

    /// Restore a checkpoint produced by `serializeBlessed` into
    /// `tenant`'s blessed stack. Requires the destination tenant's
    /// blessed stack to be empty (caller's responsibility to ensure
    /// — typically a freshly opened Manifest on cold recovery, or a
    /// tenant that's been folded clean). Returns
    /// `error.CheckpointTargetNotEmpty` otherwise; partial-install
    /// is never possible (errdefer rolls the stack back on any
    /// failure mid-load).
    ///
    /// The restored Layers keep their original ids; the tenant's
    /// `next_layer_id` is advanced past the max installed id so
    /// future seals don't collide. The next `durabilize` folds the
    /// restored layers into LMDB, putting the tenant back on the
    /// pre-checkpoint trajectory.
    pub fn installCheckpoint(self: *Manifest, tenant: u64, blob: []const u8) !void {
        try self.checkAlive();
        self.durabilize_lock.lock();
        defer self.durabilize_lock.unlock();

        const header_size: usize = CHECKPOINT_BLOB_HEADER_SIZE;
        const trailer_size: usize = CHECKPOINT_BLOB_TRAILER_SIZE;
        if (blob.len < header_size + trailer_size) return error.CheckpointBlobTruncated;

        var pos: usize = 0;
        const magic = std.mem.readInt(u32, blob[pos..][0..4], .little);
        if (magic != CHECKPOINT_BLOB_MAGIC) return error.CheckpointBlobBadMagic;
        pos += 4;
        const version = blob[pos];
        if (version != CHECKPOINT_BLOB_VERSION) return error.CheckpointBlobUnsupportedVersion;
        pos += 1;
        // Embedded tenant_id is informational; aria can sanity-check
        // against its own routing if it wants. We don't enforce
        // because aria may legitimately install a blob into a
        // different tenant id (e.g. tenant re-numbering during
        // restore).
        _ = std.mem.readInt(u64, blob[pos..][0..8], .little);
        pos += 8;
        const layer_count = std.mem.readInt(u32, blob[pos..][0..4], .little);
        pos += 4;
        const total_layer_bytes = std.mem.readInt(u64, blob[pos..][0..8], .little);
        pos += 8;
        std.debug.assert(pos == header_size);

        const size_table_start = pos;
        const size_table_size: usize = 8 *% @as(usize, layer_count);
        const trailer_start = blob.len - trailer_size;
        if (size_table_start + size_table_size > trailer_start) return error.CheckpointBlobTruncated;
        pos += size_table_size;
        const layer_blobs_start = pos;

        // Verify trailer first — any structural error past this
        // point implies the body is corrupt, not just oddly shaped.
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        sha.update(blob[0..trailer_start]);
        var computed_trailer: [32]u8 = undefined;
        sha.final(&computed_trailer);
        if (!std.mem.eql(u8, &computed_trailer, blob[trailer_start..][0..32]))
            return error.CheckpointBlobCorrupt;

        // Verify size-table sum matches the body extent.
        var sum_sizes: u64 = 0;
        for (0..layer_count) |i| {
            const sz = std.mem.readInt(u64, blob[size_table_start + 8 * i ..][0..8], .little);
            sum_sizes += sz;
        }
        if (sum_sizes != total_layer_bytes) return error.CheckpointBlobCorrupt;
        if (layer_blobs_start + sum_sizes != trailer_start) return error.CheckpointBlobTruncated;

        // Get or create the tenant state, then check it's empty.
        const ts = try self.getOrCreateTenantState(tenant);
        defer ts.releaseRef(self.allocator);

        ts.lock.lock();
        defer ts.lock.unlock();

        if (ts.blessed.items.len > 0) return error.CheckpointTargetNotEmpty;

        // Pre-reserve so the appends below can use
        // appendAssumeCapacity — keeps the errdefer clean.
        try ts.blessed.ensureTotalCapacity(self.allocator, layer_count);

        var installed: usize = 0;
        errdefer {
            // Roll back any layers we managed to install.
            for (ts.blessed.items[0..installed]) |l| l.release();
            ts.blessed.shrinkRetainingCapacity(0);
            ts.blessed_bytes = 0;
        }

        var layer_pos = layer_blobs_start;
        var max_id_plus_one: u64 = 0;
        for (0..layer_count) |i| {
            const sz_u64 = std.mem.readInt(u64, blob[size_table_start + 8 * i ..][0..8], .little);
            const sz: usize = @intCast(sz_u64);
            const layer_blob = blob[layer_pos..][0..sz];
            const layer = try overlay_mod.deserializeLayer(self.allocator, layer_blob);
            errdefer layer.release();
            ts.blessed.appendAssumeCapacity(layer);
            ts.blessed_bytes += layer.bytes;
            if (layer.id + 1 > max_id_plus_one) max_id_plus_one = layer.id + 1;
            installed += 1;
            layer_pos += sz;
        }

        if (ts.next_layer_id < max_id_plus_one) ts.next_layer_id = max_id_plus_one;
    }

    // ── snapshot ────────────────────────────────────────────────────

    pub fn openSnapshot(self: *Manifest) !Snapshot {
        // Serialize against durabilize so we get a coherent moment.
        self.durabilize_lock.lock();
        defer self.durabilize_lock.unlock();
        const start = std.time.Instant.now() catch null;

        var read_txn = try lmdb.Txn.beginRead(&self.env);
        errdefer read_txn.abort();

        // Capture each tenant's blessed stack by refcount-bumping
        // every Layer (open txn state is NOT captured — snapshots see
        // committed-but-not-durabilized state, never speculation).
        // The Snapshot owns the bumps; reads
        // walk these pinned layers (newest first) before LMDB. A
        // concurrent `durabilize` is impossible (durabilize_lock is
        // held above), so the blessed slice is stable across this
        // capture; we just retain it. After this returns, the
        // Snapshot's refs survive any subsequent durabilize that
        // removes the stack's own refs — that's the whole point of
        // refcount-bump snapshots.
        var captured: std.AutoHashMapUnmanaged(u64, []*Layer) = .empty;
        errdefer freeSnapshotLayers(self.allocator, &captured);

        const TenantPair = struct { id: u64, ts: *TenantState };
        var pairs: std.ArrayListUnmanaged(TenantPair) = .empty;
        defer pairs.deinit(self.allocator);
        {
            self.tenants_lock.lock();
            defer self.tenants_lock.unlock();
            var it = self.tenants.iterator();
            while (it.next()) |entry| {
                pairs.append(self.allocator, .{
                    .id = entry.key_ptr.*,
                    .ts = entry.value_ptr.*,
                }) catch @panic("OOM building tenant pairs in openSnapshot");
            }
        }
        for (pairs.items) |p| {
            p.ts.lock.lock();
            defer p.ts.lock.unlock();
            if (p.ts.blessed.items.len == 0) continue;
            const refs = self.allocator.alloc(*Layer, p.ts.blessed.items.len) catch
                @panic("OOM allocating snapshot layer refs");
            for (p.ts.blessed.items, 0..) |layer, i| refs[i] = layer.retain();
            captured.put(self.allocator, p.id, refs) catch
                @panic("OOM storing snapshot layer refs");
        }

        if (start) |s| {
            if (std.time.Instant.now()) |now| {
                self.metrics.snapshot_open_duration.observe(now.since(s));
            } else |_| {}
        }
        _ = self.metrics.snapshot_open_total.fetchAdd(1, .monotonic);
        return .{
            .manifest = self,
            .read_txn = read_txn,
            .layers = captured,
        };
    }

    /// Open `n` Snapshots that all observe the *identical* committed
    /// moment. One coherent capture of every tenant's blessed stack
    /// under a single `durabilize_lock` acquisition, plus `n`
    /// independent LMDB read txns. Each returned Snapshot is fully
    /// self-contained (its own `read_txn`, its own retained Layer
    /// refs) and may be `close`d in any order.
    ///
    /// This is the multi-reader primitive for a parallel OCC drain:
    /// W worker threads each need their own Snapshot — one LMDB read
    /// txn is not safe to share across threads — but they must all
    /// see the same pre-bag state. Calling `openSnapshot` W times
    /// would take `durabilize_lock` W times and, worse, let a commit
    /// landing between calls leave the W snapshots disagreeing.
    /// Here `ts.blessed.items` is read exactly once per tenant and
    /// fanned out, so all `n` agree by construction.
    ///
    /// `allocator` owns only the returned `[]Snapshot` container;
    /// each Snapshot's internal layer arrays are manifest-owned and
    /// released by `Snapshot.close`. Caller contract: `close` every
    /// Snapshot, then free the slice.
    pub fn openSnapshotGroup(
        self: *Manifest,
        allocator: std.mem.Allocator,
        n: usize,
    ) ![]Snapshot {
        const out = try allocator.alloc(Snapshot, n);
        errdefer allocator.free(out);
        // Minimal init so every error path below sees a coherent
        // struct (empty layers need no free; read_txn is only
        // touched for indices that successfully began).
        for (out) |*s| s.* = .{
            .manifest = self,
            .read_txn = undefined,
            .layers = .empty,
            .capture = null,
        };
        if (n == 0) return out;

        // Serialize against durabilize for a coherent moment — same
        // as openSnapshot.
        self.durabilize_lock.lock();
        defer self.durabilize_lock.unlock();
        const start = std.time.Instant.now() catch null;

        // One read txn per Snapshot. On a mid-loop failure, abort
        // the ones already begun; the layers maps are still empty at
        // this point so there is nothing else to unwind.
        var begun: usize = 0;
        errdefer for (out[0..begun]) |*s| s.read_txn.abort();
        for (out) |*s| {
            s.read_txn = try lmdb.Txn.beginRead(&self.env);
            begun += 1;
        }

        // Capture every tenant's blessed stack ONCE and fan the refs
        // out to all n Snapshots. Reading `ts.blessed.items` a single
        // time per tenant is what makes the n snapshots agree. OOM
        // here is a panic (matches openSnapshot — capture is not a
        // recoverable path), so no partial-layers errdefer is needed.
        const TenantPair = struct { id: u64, ts: *TenantState };
        var pairs: std.ArrayListUnmanaged(TenantPair) = .empty;
        defer pairs.deinit(self.allocator);
        {
            self.tenants_lock.lock();
            defer self.tenants_lock.unlock();
            var it = self.tenants.iterator();
            while (it.next()) |entry| {
                pairs.append(self.allocator, .{
                    .id = entry.key_ptr.*,
                    .ts = entry.value_ptr.*,
                }) catch @panic("OOM building tenant pairs in openSnapshotGroup");
            }
        }
        for (pairs.items) |p| {
            p.ts.lock.lock();
            defer p.ts.lock.unlock();
            const blessed = p.ts.blessed.items;
            if (blessed.len == 0) continue;
            for (out) |*s| {
                const refs = self.allocator.alloc(*Layer, blessed.len) catch
                    @panic("OOM allocating snapshot layer refs");
                for (blessed, 0..) |layer, i| refs[i] = layer.retain();
                s.layers.put(self.allocator, p.id, refs) catch
                    @panic("OOM storing snapshot layer refs");
            }
        }

        if (start) |st| {
            if (std.time.Instant.now()) |now| {
                self.metrics.snapshot_open_duration.observe(now.since(st));
            } else |_| {}
        }
        _ = self.metrics.snapshot_open_total.fetchAdd(@intCast(n), .monotonic);
        return out;
    }

};

// ─── TenantState ────────────────────────────────────────────────────

const TenantState = struct {
    /// Internal serialization for blessed stack + chain mutations
    /// (taken briefly inside individual API calls).
    lock: std.Thread.Mutex = .{},
    /// Application-level dispatch lock: held by a StoreLease holder
    /// across many API calls. Top of the lock stack; never taken from
    /// inside kvexp's internal lock paths.
    dispatch_lock: std.Thread.Mutex = .{},

    /// Phase 2c: blessed-but-not-yet-durable writes, structured as a
    /// stack of immutable per-commit Layers. Oldest at index 0,
    /// newest at the end. Each successful top-level `Txn.commit`
    /// slow-path appends the Txn's sealed Layer here (no data copy —
    /// pointer move, refcount transferred). `durabilize` writes the
    /// entries of every blessed Layer into LMDB, commits, and only
    /// then removes the corresponding refs from the bottom of the
    /// stack — so the data is continuously visible to readers across
    /// the commit gap (the read walk consults blessed before LMDB).
    /// The old `draining_overlay` move-then-commit-then-clear dance
    /// is structurally absorbed: a Layer simply stays in the stack
    /// (via the stack's refcount) until LMDB confirms.
    ///
    /// Snapshots refcount-bump every Layer here at open time, so a
    /// long-lived snapshot keeps its blessed layers alive even after
    /// durabilize removes the stack's refs. That makes a forgotten
    /// snapshot a memory issue, not a correctness one — the
    /// CLAUDE.md "oldest live cursor" operational concern.
    blessed: std.ArrayListUnmanaged(*Layer) = .empty,

    /// Running sum of `bytes` across every Layer in `blessed`.
    /// Maintained under `lock` at every append/clear; the `Txn.put`
    /// cap check reads it without re-summing the stack.
    blessed_bytes: usize = 0,

    chain_head: ?*Txn = null,
    chain_tail: ?*Txn = null,

    /// Monotone per-tenant counter used as the id of the next sealed
    /// Layer. Bumped under `lock` at every seal point (`beginTxn`'s
    /// seal-the-predecessor step and the solo-Txn seal at
    /// `Txn.commit` slow path). Phase 2c onwards uses the id as the
    /// cursor / snapshot anchor; today it is informational +
    /// per-layer-hash key.
    next_layer_id: u64 = 0,

    /// Refcount = (1 if still in Manifest.tenants) + (1 per outstanding
    /// StoreLease). dropStore removes the map entry and drops the
    /// map's reference; the last lease holder's release() then frees.
    /// This is what lets dropStore reclaim memory without UAFing
    /// concurrent acquires that are between getOrCreateTenantState
    /// and dispatch_lock.lock().
    refcount: std.atomic.Value(u32) = std.atomic.Value(u32).init(1),

    /// One LMDB read txn parked (mdb_txn_reset) between batches and
    /// renewed (mdb_txn_renew) at the next beginReadView — skips the
    /// me_maxdbs-sized mdb_txn_begin memset after the first batch.
    /// Holds no reader slot / no snapshot while parked. Guarded by
    /// `lock`; one TrackedTxn per tenant at a time so no concurrent use.
    parked_read_txn: ?lmdb.Txn = null,

    fn retain(self: *TenantState) void {
        // Relaxed: subsequent ops on the TenantState are synchronized
        // by tenant_state.lock or dispatch_lock; the refcount itself
        // doesn't publish data.
        _ = self.refcount.fetchAdd(1, .monotonic);
    }

    /// Drop a reference. If we were the last, free the TenantState.
    /// Caller must not be holding any of this TenantState's locks.
    fn releaseRef(self: *TenantState, allocator: std.mem.Allocator) void {
        // acq_rel: the acquire half ensures any prior releaseRef's
        // writes (free'ing values on rolled-back Txns, clearing the
        // overlay during dropStore, etc.) are visible to us before
        // we tear the TenantState down at refcount == 1.
        if (self.refcount.fetchSub(1, .acq_rel) == 1) {
            // Abort the parked read txn before the env is closed. On the
            // normal teardown paths (Manifest.deinit→deinitMaps,
            // dropStore) this runs while the env is still alive. A
            // leaked lease (refcount never reaching 1 before env.close)
            // would strand it — the same documented "prefer the leak to
            // a UAF" caller-bug class as a leaked TenantState.
            if (self.parked_read_txn) |*p| {
                p.abort();
                self.parked_read_txn = null;
            }
            // Phase 2c: release the stack's ref on every blessed Layer.
            // If a snapshot is still pinning any of them, those refs
            // keep the Layer alive past this point — leaked-snapshot
            // memory hazard, not a correctness one.
            for (self.blessed.items) |layer| layer.release();
            self.blessed.deinit(allocator);
            allocator.destroy(self);
        }
    }
};

// ─── Txn ────────────────────────────────────────────────────────────

pub const Txn = struct {
    manifest: *Manifest,
    tenant_id: u64,
    tenant_state: *TenantState,
    /// null for top-level (chain entry); non-null for savepoint.
    parent: ?*Txn,
    /// Linked-list pointers for the per-tenant chain. Used only on
    /// top-level Txns (parent == null).
    chain_prev: ?*Txn,
    chain_next: ?*Txn,
    /// This Txn's own writes — the mutable side. Active only while
    /// this Txn is the current writer (chain tail and lease-holding,
    /// or a live savepoint). Once a *successor* top-level Txn opens
    /// above this one (or this one hits a commit slow path on its
    /// own), the writes are moved into `sealed` (Phase 2b) and this
    /// Overlay becomes empty; from then on reads route through the
    /// sealed Layer.
    overlay: Overlay,
    /// Phase 2b: an immutable, refcounted Layer holding this Txn's
    /// writes once it has been sealed. Set when:
    ///   * A new top-level Txn opens *above* this one in the chain
    ///     (predecessor seal at `beginTxn` time), or
    ///   * `Txn.commit` slow path runs on a Txn with writes that
    ///     never had a successor open above it (seal-then-bless).
    /// Stays `null` for savepoints (they merge into the parent's
    /// overlay before any chain-level seal can fire) and for top-
    /// level Txns whose overlay was empty at seal time (no Layer is
    /// allocated for empty writes — see the seal-only-if-non-empty
    /// invariant in `beginTxn`).
    /// When non-null, the read walk uses `Layer.get` for this node
    /// and the mutable `overlay` is empty.
    sealed: ?*Layer = null,
    /// The currently-open savepoint child, if any. LIFO: at most one.
    open_child: ?*Txn,
    /// Set when any read in this Txn (or in one of its savepoints)
    /// resolved against a chain-predecessor's overlay — i.e. saw
    /// speculative state from a Txn that hasn't yet committed. Only
    /// meaningful on the top-level Txn; savepoints propagate by
    /// calling markSawSpeculation() which walks up the parent chain.
    /// Blessed Layer / LMDB hits do NOT set this flag — those layers
    /// are raft-applied (or durable) and safe to depend on.
    ///
    /// Used by canSkipRaftPropose() and by commit()'s short-circuit:
    /// a top-level Txn with an empty overlay and saw_speculation=false
    /// can be detached from anywhere in the chain (no chain-head
    /// requirement) and the application can respond to its client
    /// without going through raft.
    saw_speculation: bool = false,

    /// Optional batch-scoped LMDB read handle. Only ever set on the
    /// top-level Txn (parent == null); savepoints resolve to it by
    /// walking up. When present, point reads reuse this one parked
    /// MDB_RDONLY txn instead of begin/abort per get — read-latest,
    /// re-snapshotted by refreshReadView(). Always torn down on
    /// commit/rollback even if endReadView() wasn't called.
    read_view: ?lmdb.Txn = null,

    /// Batch-scoped cache of this tenant's LMDB DBI. `tenant_id` is
    /// constant for a Txn's life and the dispatch lease blocks a
    /// concurrent dropStore, so the DBI is stable once resolved.
    /// Cached on the top-level Txn (savepoints resolve upward); only
    /// a successful lookup is cached — a not-yet-created store
    /// re-resolves next time rather than poisoning the cache with
    /// null. Removes the per-get `lookupDbi` (dbis_lock + hashmap).
    cached_dbi: ?lmdb.Dbi = null,

    /// Walk up to the top-level Txn (the chain entry). Savepoints
    /// delegate batch-scoped state (read_view, speculation) to it.
    /// Caller must hold tenant_state.lock.
    fn topLevelLocked(self: *Txn) *Txn {
        var t: *Txn = self;
        while (t.parent) |p| t = p;
        return t;
    }

    /// Phase 2b: at each chain node the live entries are in exactly
    /// one place — the sealed Layer if a successor has opened (or
    /// a solo commit slow path just sealed), otherwise the mutable
    /// overlay. Same `StringHashMapUnmanaged(OverlayEntry)` shape on
    /// both sides, so the read walk picks the right pointer once per
    /// node and treats it uniformly.
    inline fn nodeEntriesLocked(t: *const Txn) *const std.StringHashMapUnmanaged(OverlayEntry) {
        return if (t.sealed) |layer| &layer.entries else &t.overlay.entries;
    }

    /// Resolve this tenant's DBI, caching it on the top-level Txn so
    /// the per-op `manifest.lookupDbi` (dbis_lock + hashmap probe)
    /// runs once per batch instead of once per get. Caller must hold
    /// tenant_state.lock.
    fn dbiLocked(self: *Txn) ?lmdb.Dbi {
        const root = self.topLevelLocked();
        if (root.cached_dbi) |d| return d;
        const d = self.manifest.lookupDbi(self.tenant_id) orelse return null;
        root.cached_dbi = d;
        return d;
    }

    /// Resolve the LMDB read handle for a point read. If a batch read
    /// view is open, reuse it (not owned — never abort it here);
    /// otherwise mint a one-shot read txn the caller must release.
    /// Caller must hold tenant_state.lock.
    const LmdbRead = struct {
        txn: lmdb.Txn,
        owned: bool,
        fn release(self: *LmdbRead) void {
            if (self.owned) self.txn.abort();
        }
    };
    fn lmdbReadLocked(self: *Txn) !LmdbRead {
        if (self.topLevelLocked().read_view) |rv|
            return .{ .txn = rv, .owned = false };
        return .{ .txn = try lmdb.Txn.beginRead(&self.manifest.env), .owned = true };
    }

    // ── writes ──────────────────────────────────────────────────────

    pub fn put(self: *Txn, key: []const u8, value: []const u8) !void {
        try self.manifest.checkAlive();
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();
        if (self.open_child != null) return error.SavepointStillOpen;
        // Phase 2b tripwire: a sealed Txn means a successor top-level
        // Txn opened above this one — its lease holder has moved on
        // and this Txn's writes are frozen. A `put` here would land
        // in a buffer no read consults (reads route through `sealed`)
        // and would silently lose data. The lease + dispatch_lock
        // protocol forbids it; catch the violation in debug.
        std.debug.assert(self.sealed == null);
        // Per-store memory cap. Conservative — counts every blessed
        // Layer (sum maintained in `blessed_bytes`) + this Txn's
        // overlay + the new bytes, no dedup credit. The check has to
        // happen *before* putLocked mutates the overlay so the
        // caller's state is untouched on rejection.
        const cap = self.manifest.max_overlay_bytes_per_store;
        if (cap != 0) {
            const projected = self.tenant_state.blessed_bytes +
                self.overlay.bytes + key.len + value.len;
            if (projected > cap) return error.OverlayCapExceeded;
        }
        self.overlay.putLocked(key, value);
        self.manifest.metrics.recordPut(key.len + value.len);
    }

    pub fn delete(self: *Txn, key: []const u8) !bool {
        try self.manifest.checkAlive();
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();
        if (self.open_child != null) return error.SavepointStillOpen;
        std.debug.assert(self.sealed == null);
        const existed = try self.keyExistsLocked(key);
        self.overlay.tombstoneLocked(key);
        self.manifest.metrics.recordDelete();
        return existed;
    }

    // ── reads ───────────────────────────────────────────────────────

    /// Mark this Txn (or its enclosing top-level Txn, if self is a
    /// savepoint) as having observed speculative state from a chain
    /// predecessor. Caller must hold `tenant_state.lock`.
    fn markSawSpeculationLocked(self: *Txn) void {
        var t: *Txn = self;
        while (t.parent) |p| t = p;
        t.saw_speculation = true;
    }

    pub fn get(self: *Txn, allocator: std.mem.Allocator, key: []const u8) !?[]u8 {
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();
        self.manifest.metrics.recordGet();
        return self.getLocked(allocator, key);
    }

    fn getLocked(self: *Txn, allocator: std.mem.Allocator, key: []const u8) !?[]u8 {
        // Walk savepoint stack: self → parent → parent.parent → ...
        // After top-level, walk chain backward.
        // `in_predecessor` flips true once we cross from this Txn's own
        // savepoint/parent chain into the chain-predecessor portion: a
        // hit from then on is speculation (depends on a not-yet-
        // committed earlier Txn).
        var cur: ?*Txn = self;
        var in_predecessor = false;
        while (cur) |t| {
            if (t.nodeEntriesLocked().get(key)) |entry| {
                if (in_predecessor) self.markSawSpeculationLocked();
                switch (entry) {
                    .value => |v| return try allocator.dupe(u8, v),
                    .tombstone => return null,
                }
            }
            if (t.parent) |p| {
                cur = p;
            } else {
                cur = t.chain_prev;
                in_predecessor = true;
            }
        }
        // Blessed stack (Phase 2c): walk newest → oldest. A `durabilize`
        // in flight has the same layers still here — they leave the
        // stack only after LMDB commit lands. Reads consult the stack
        // before LMDB, so the data is continuously visible across the
        // commit gap (the slot the old draining_overlay used to fill
        // is now structural).
        {
            const blessed = self.tenant_state.blessed.items;
            var i: usize = blessed.len;
            while (i > 0) {
                i -= 1;
                if (blessed[i].get(key)) |entry| {
                    switch (entry) {
                        .value => |v| return try allocator.dupe(u8, v),
                        .tombstone => return null,
                    }
                }
            }
        }
        // LMDB (batch read view if open, else a one-shot read txn).
        const dbi = self.dbiLocked() orelse return null;
        var h = try self.lmdbReadLocked();
        defer h.release();
        if (try h.txn.get(dbi, key)) |bytes| {
            return try allocator.dupe(u8, bytes);
        }
        return null;
    }

    /// Like getLocked but only returns whether the key resolves to a
    /// value (true) or null/tombstone (false). Used by delete() to
    /// compute the return bool without allocating.
    fn keyExistsLocked(self: *Txn, key: []const u8) !bool {
        var cur: ?*Txn = self;
        var in_predecessor = false;
        while (cur) |t| {
            if (t.nodeEntriesLocked().get(key)) |entry| {
                if (in_predecessor) self.markSawSpeculationLocked();
                return switch (entry) {
                    .value => true,
                    .tombstone => false,
                };
            }
            if (t.parent) |p| {
                cur = p;
            } else {
                cur = t.chain_prev;
                in_predecessor = true;
            }
        }
        {
            const blessed = self.tenant_state.blessed.items;
            var i: usize = blessed.len;
            while (i > 0) {
                i -= 1;
                if (blessed[i].get(key)) |entry| {
                    return switch (entry) {
                        .value => true,
                        .tombstone => false,
                    };
                }
            }
        }
        const dbi = self.dbiLocked() orelse return false;
        var h = try self.lmdbReadLocked();
        defer h.release();
        return (try h.txn.get(dbi, key)) != null;
    }

    pub fn scanPrefix(self: *Txn, prefix: []const u8) !TxnPrefixCursor {
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();

        // Flatten the layered view into a sorted slice, with closer-
        // to-self layers winning collisions. Tombstones are preserved
        // as null values — needed during the LMDB merge to shadow
        // entries that have been deleted in any overlay layer.
        var dedup: std.StringHashMapUnmanaged(?[]u8) = .empty;
        defer dedup.deinit(self.manifest.allocator);
        // Track key ownership separately so we can transfer to the
        // cursor's final slice without re-cloning.
        var ordered_keys: std.ArrayListUnmanaged([]u8) = .empty;
        defer ordered_keys.deinit(self.manifest.allocator);

        var cur: ?*Txn = self;
        var in_predecessor = false;
        while (cur) |t| {
            const inserted = absorbEntriesLocked(self.manifest.allocator, t.nodeEntriesLocked(), prefix, &dedup, &ordered_keys);
            if (in_predecessor and inserted) self.markSawSpeculationLocked();
            if (t.parent) |p| {
                cur = p;
            } else {
                cur = t.chain_prev;
                in_predecessor = true;
            }
        }
        // Blessed stack: newest → oldest, so the closer-to-cursor
        // (newer) layer wins on key collisions (the same precedence
        // the chain has). LMDB sits below.
        {
            const blessed = self.tenant_state.blessed.items;
            var i: usize = blessed.len;
            while (i > 0) {
                i -= 1;
                _ = absorbEntriesLocked(self.manifest.allocator, &blessed[i].entries, prefix, &dedup, &ordered_keys);
            }
        }

        // Materialize sorted slice.
        var entries: std.ArrayListUnmanaged(TxnPrefixCursor.Entry) = .empty;
        errdefer {
            for (entries.items) |e| {
                self.manifest.allocator.free(e.key);
                if (e.value) |v| self.manifest.allocator.free(v);
            }
            entries.deinit(self.manifest.allocator);
        }
        entries.ensureTotalCapacity(self.manifest.allocator, ordered_keys.items.len) catch
            @panic("OOM reserving cursor entries");
        for (ordered_keys.items) |k| {
            const v = dedup.get(k).?;
            entries.appendAssumeCapacity(.{ .key = k, .value = v });
        }
        std.mem.sort(TxnPrefixCursor.Entry, entries.items, {}, TxnPrefixCursor.Entry.lessThan);
        const overlay_slice = entries.toOwnedSlice(self.manifest.allocator) catch
            @panic("OOM materializing cursor overlay slice");
        errdefer {
            for (overlay_slice) |e| {
                self.manifest.allocator.free(e.key);
                if (e.value) |v| self.manifest.allocator.free(v);
            }
            self.manifest.allocator.free(overlay_slice);
        }

        // LMDB cursor (if the tenant has a durable DBI).
        var read_txn: lmdb.Txn = .{ .ptr = null };
        var lmdb_cur: lmdb.Cursor = .{ .ptr = null };
        var has_lmdb = false;
        if (self.dbiLocked()) |dbi| {
            read_txn = try lmdb.Txn.beginRead(&self.manifest.env);
            errdefer read_txn.abort();
            lmdb_cur = try read_txn.openCursor(dbi);
            has_lmdb = true;
        }
        errdefer if (has_lmdb) {
            lmdb_cur.close();
            read_txn.abort();
        };

        var cursor: TxnPrefixCursor = .{
            .allocator = self.manifest.allocator,
            .overlay = overlay_slice,
            .ov_idx = 0,
            .read_txn = read_txn,
            .lmdb_cur = lmdb_cur,
            .has_lmdb = has_lmdb,
            .prefix = self.manifest.allocator.dupe(u8, prefix) catch
                @panic("OOM duping cursor prefix"),
            .have_tree = false,
            .tree_key = &.{},
            .tree_val = &.{},
            .out_key = &.{},
            .out_val = &.{},
        };
        try cursor.primeTree();
        return cursor;
    }

    // ── short-circuit predicate ─────────────────────────────────────

    /// True iff this top-level Txn did no writes and observed no
    /// speculative (chain-predecessor) state. The caller may respond
    /// to its client immediately — there is nothing for raft to do.
    /// The caller still must invoke `commit()` (which will take the
    /// fast path) to detach this Txn from the chain.
    ///
    /// Always false for savepoints; speculation flags are recorded on
    /// the enclosing top-level Txn, but writes-or-not is asked of the
    /// top-level too. If you want to short-circuit a Txn that is
    /// currently inside a savepoint, close (commit or rollback) the
    /// savepoint first and then ask the top-level.
    pub fn canSkipRaftPropose(self: *Txn) bool {
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();
        if (self.parent != null) return false;
        if (self.open_child != null) return false;
        return self.overlay.entries.count() == 0 and !self.saw_speculation;
    }

    // ── batch read view ────────────────────────────────────────────

    /// Open a batch-scoped LMDB read handle. While open, every point
    /// read in this Txn (and its savepoints) reuses one parked
    /// MDB_RDONLY txn instead of opening + aborting one per `get` —
    /// removing per-get reader-table slot churn across a request
    /// batch. The overlay walk (own → savepoints → chain →
    /// main_overlay → draining) is unchanged; only the durable-LMDB
    /// tail is amortized.
    ///
    /// This is *read-latest*, not a snapshot: a single read view does
    /// pin one LMDB snapshot, so call `refreshReadView()` at request
    /// boundaries to observe state durabilized since. Recorded on the
    /// top-level Txn; calling on a savepoint resolves upward.
    pub fn beginReadView(self: *Txn) !void {
        try self.manifest.checkAlive();
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();
        const root = self.topLevelLocked();
        if (root.read_view != null) return error.ReadViewAlreadyOpen;
        const ts = self.tenant_state;
        if (ts.parked_read_txn) |*p| {
            p.renewRead() catch {
                p.abort();
                ts.parked_read_txn = null;
                root.read_view = try lmdb.Txn.beginRead(&self.manifest.env);
                return;
            };
            root.read_view = ts.parked_read_txn; // move handle into the batch
            ts.parked_read_txn = null;
        } else {
            // First batch for this tenant: pay the memset once.
            root.read_view = try lmdb.Txn.beginRead(&self.manifest.env);
        }
    }

    /// Re-snapshot the read view: park the reader slot and re-acquire
    /// a fresh LMDB snapshot reusing it (no slot-table churn), so
    /// subsequent reads see the latest durabilized state. Call between
    /// batch requests. On renew failure the view is torn down (reads
    /// fall back to one-shot read txns) and the error is propagated.
    pub fn refreshReadView(self: *Txn) !void {
        try self.manifest.checkAlive();
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();
        const root = self.topLevelLocked();
        const rv = if (root.read_view) |*rv| rv else return error.NoReadView;
        rv.resetRead();
        rv.renewRead() catch |e| {
            rv.abort();
            root.read_view = null;
            return e;
        };
    }

    /// Close the read view, releasing its reader slot. Safe to call
    /// when none is open. Invoked automatically on commit/rollback, so
    /// an explicit call is optional (useful to release the slot early
    /// while keeping the Txn open).
    pub fn endReadView(self: *Txn) void {
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();
        self.endReadViewLocked();
    }

    /// Caller must hold tenant_state.lock. Idempotent.
    fn endReadViewLocked(self: *Txn) void {
        const root = self.topLevelLocked();
        if (root.read_view) |*rv| {
            rv.abort();
            root.read_view = null;
        }
    }

    /// Like endReadViewLocked but parks the txn for reuse instead of
    /// aborting it: mdb_txn_reset releases the reader lock + snapshot
    /// but keeps the handle for a cheap renew next batch. Caller holds
    /// tenant_state.lock. Idempotent. Used by the normal batch-lifecycle
    /// teardown (top-level commit / rollback); tenant-death teardown
    /// (dropStore, tail-rollback cascade) still aborts via
    /// freeSubtreeLocked.
    fn parkReadViewLocked(self: *Txn) void {
        const root = self.topLevelLocked();
        if (root.read_view) |*rv| {
            const ts = self.tenant_state;
            if (ts.parked_read_txn) |*old| old.abort(); // defensive; shouldn't happen
            rv.resetRead();
            ts.parked_read_txn = rv.*;
            root.read_view = null;
        }
    }

    // ── savepoint / commit / rollback ──────────────────────────────

    /// Push a new savepoint onto this Txn (or onto an existing chain
    /// of savepoints if there's already one open and you want to nest
    /// — but you'd call savepoint on the deepest open one, not on
    /// this Txn). Returns the child handle.
    pub fn savepoint(self: *Txn) !*Txn {
        try self.manifest.checkAlive();
        self.tenant_state.lock.lock();
        defer self.tenant_state.lock.unlock();
        if (self.open_child != null) return error.SavepointStillOpen;
        const child = self.manifest.allocator.create(Txn) catch
            @panic("OOM allocating savepoint Txn");
        child.* = .{
            .manifest = self.manifest,
            .tenant_id = self.tenant_id,
            .tenant_state = self.tenant_state,
            .parent = self,
            .chain_prev = null,
            .chain_next = null,
            .overlay = Overlay.init(self.manifest.allocator),
            // Savepoints never reach the chain-level seal point
            // (they merge into their parent's overlay at commit, or
            // are freed at rollback, both before any successor top-
            // level Txn can open).
            .sealed = null,
            .open_child = null,
            .saw_speculation = false,
        };
        self.open_child = child;
        return child;
    }

    pub fn commit(self: *Txn) !void {
        try self.manifest.checkAlive();
        // Capture tenant_state up front so the deferred unlock doesn't
        // dereference `self` after destroy(self) has freed it — under
        // multi-threaded contention the allocator can reuse that slot
        // before the defer runs.
        const ts = self.tenant_state;
        const manifest = self.manifest;
        ts.lock.lock();
        defer ts.lock.unlock();
        if (self.open_child != null) return error.SavepointStillOpen;
        const is_savepoint = self.parent != null;
        if (self.parent) |parent| {
            // Savepoint commit.
            Overlay.moveInto(&self.overlay, &parent.overlay);
            parent.open_child = null;
        } else {
            // Top-level commit. Two paths:
            //
            // Fast path — read-only AND speculation-free: nothing in
            // our overlay, no read ever resolved to a chain predecessor.
            // Predecessors don't depend on us (we wrote nothing) and
            // successors don't depend on us (we observed no speculation,
            // so nothing they may have read could have come from us).
            // Splice ourselves out of the chain wherever we sit — no
            // chain-head requirement. The application can short-circuit
            // raft propose for this Txn entirely.
            //
            // Slow path — normal commit: must be chain head, drain
            // overlay into main_overlay, advance head.
            // Phase 2b: "writes empty" must check both representations.
            // A predecessor sealed by `beginTxn` only allocates a Layer
            // when its overlay was non-empty, so `sealed != null` ⇒
            // had writes; `sealed == null` ⇒ writes (if any) still
            // live in the mutable overlay.
            const had_writes = self.sealed != null or self.overlay.entries.count() > 0;
            const fast_path = !had_writes and !self.saw_speculation;
            if (fast_path) {
                if (self.chain_prev) |prev| prev.chain_next = self.chain_next;
                if (self.chain_next) |next| next.chain_prev = self.chain_prev;
                if (ts.chain_head == self) ts.chain_head = self.chain_next;
                if (ts.chain_tail == self) ts.chain_tail = self.chain_prev;
            } else {
                if (ts.chain_head != self) return error.NotChainHead;
                // Slow path = today's "bless". Two sub-cases:
                //   * Predecessor of some later Txn: `sealed` already
                //     holds the writes (sealed at the successor's
                //     `beginTxn`). Drain the Layer into main_overlay
                //     and release it.
                //   * Solo / current writer: writes live in `overlay`.
                //     Seal now (so the bless step goes through the
                //     same Layer-mediated path uniformly), then drain.
                //     Empty-overlay slow path (saw_speculation=true
                //     with no writes) skips the seal — there is no
                //     data to bless.
                if (self.sealed == null and self.overlay.entries.count() > 0) {
                    self.sealed = self.overlay.sealLocked(ts.next_layer_id);
                    ts.next_layer_id += 1;
                }
                if (self.sealed) |layer| {
                    // Phase 2c: bless = append to the per-tenant
                    // blessed stack. Pointer move, refcount preserved
                    // (the stack inherits the Txn's ref). No data
                    // copy, no merge with prior blessed layers — they
                    // sit beneath this one and the read walk descends
                    // them in newest→oldest order.
                    ts.blessed.append(manifest.allocator, layer) catch
                        @panic("OOM appending blessed layer in Txn.commit");
                    ts.blessed_bytes += layer.bytes;
                    self.sealed = null;
                }
                if (self.chain_next) |next| {
                    next.chain_prev = null;
                    ts.chain_head = next;
                } else {
                    ts.chain_head = null;
                    ts.chain_tail = null;
                }
            }
        }
        // Top-level commit frees this Txn; park any batch read view it
        // owns for reuse by the next batch on this tenant. (Savepoint
        // commit leaves the top-level — and its read view — alive.)
        if (!is_savepoint) self.parkReadViewLocked();
        self.overlay.deinit();
        manifest.allocator.destroy(self);
        if (is_savepoint) {
            manifest.metrics.recordSavepointCommit();
        } else {
            manifest.metrics.recordTxnCommit();
        }
    }

    pub fn rollback(self: *Txn) void {
        // Same hazard as commit: capture tenant_state before freeing self.
        const ts = self.tenant_state;
        const manifest = self.manifest;
        ts.lock.lock();
        defer ts.lock.unlock();
        const is_savepoint = self.parent != null;
        if (self.parent == null) {
            // Top-level: park this Txn's own batch read view for reuse
            // (its result didn't depend on any speculative predecessor —
            // a tail rollback can't invalidate the durable snapshot).
            // Park *before* the cascade so freeSubtreeLocked sees a null
            // read_view on self and its abort block stays a pure safety
            // net for successors / tenant-death teardown.
            self.parkReadViewLocked();
            // Detach the tail of the chain at self, then free self + all
            // successors.
            if (self.chain_prev) |prev| {
                prev.chain_next = null;
                ts.chain_tail = prev;
            } else {
                ts.chain_head = null;
                ts.chain_tail = null;
            }
            var cur: ?*Txn = self;
            while (cur) |c| {
                const next = c.chain_next;
                c.freeSubtreeLocked();
                cur = next;
            }
        } else {
            // Savepoint: detach from parent + free subtree.
            self.parent.?.open_child = null;
            self.freeSubtreeLocked();
        }
        if (is_savepoint) {
            manifest.metrics.recordSavepointRollback();
        } else {
            manifest.metrics.recordTxnRollback();
        }
    }

    /// Recursively free self + any open_child subtree. Caller holds
    /// tenant_state.lock. Does not touch the chain (caller has
    /// already detached this Txn from the chain if needed).
    fn freeSubtreeLocked(self: *Txn) void {
        if (self.open_child) |child| child.freeSubtreeLocked();
        // read_view is only ever set on a top-level Txn; release its
        // reader slot before freeing (covers tail-rollback cascade and
        // dropStore teardown). Children carry null — a no-op there.
        if (self.read_view) |*rv| {
            rv.abort();
            self.read_view = null;
        }
        // Phase 2b: a sealed Layer holds this Txn's writes if a
        // successor opened above it (or a solo commit slow path
        // sealed-then-was-cancelled, which doesn't occur today but
        // the unconditional release stays correct regardless). The
        // 1→0 transition frees every key/value buffer; the unsealed
        // overlay below still gets `deinit`'d to free any retained
        // hashmap capacity (its entries map was moved out at seal,
        // so the iterate-and-free in deinit is a no-op on entries
        // and only releases the map's backing storage).
        if (self.sealed) |layer| {
            layer.release();
            self.sealed = null;
        }
        self.overlay.deinit();
        self.manifest.allocator.destroy(self);
    }
};

/// Add prefix-matching entries from `entries` into `dedup`,
/// transferring ownership of newly-cloned key bytes into
/// `ordered_keys`. Caller owns the dedup map and the ordered_keys
/// list; both are freed by the caller. Closer-to-cursor layers should
/// be called first; entries already in `dedup` are skipped. Returns
/// true iff at least one prefix-matching entry was actually inserted
/// (not deduped against a closer layer) — used by `Txn.scanPrefix` to
/// detect whether a chain-predecessor contributed to the merged
/// result.
///
/// Phase 2b: takes the raw entries map by pointer so the same routine
/// absorbs both sealed `Layer.entries` and mutable `Overlay.entries`
/// — they share `StringHashMapUnmanaged(OverlayEntry)` shape.
fn absorbEntriesLocked(
    allocator: std.mem.Allocator,
    entries: *const std.StringHashMapUnmanaged(OverlayEntry),
    prefix: []const u8,
    dedup: *std.StringHashMapUnmanaged(?[]u8),
    ordered_keys: *std.ArrayListUnmanaged([]u8),
) bool {
    // Internal bookkeeping: panic on OOM rather than propagate. The
    // caller's `defer dedup.deinit(...)` only frees map storage, not
    // duped values — and an error path with N-1 successful dupes plus
    // 1 failure would leak those values. Sidestep the whole class of
    // problems: kvexp's recovery story is "process dies → raft
    // replays from durable watermark," so OOM in scan setup means we
    // crash hard and the host restarts.
    var inserted_any = false;
    var it = entries.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (!std.mem.startsWith(u8, k, prefix)) continue;
        const gop = dedup.getOrPut(allocator, k) catch
            @panic("OOM in absorbEntriesLocked.getOrPut");
        if (gop.found_existing) continue;
        const key_copy = allocator.dupe(u8, k) catch
            @panic("OOM duping key in absorbEntriesLocked");
        const val_copy: ?[]u8 = switch (e.value_ptr.*) {
            .value => |v| allocator.dupe(u8, v) catch
                @panic("OOM duping value in absorbEntriesLocked"),
            .tombstone => null,
        };
        gop.key_ptr.* = key_copy;
        gop.value_ptr.* = val_copy;
        ordered_keys.append(allocator, key_copy) catch
            @panic("OOM appending to ordered_keys in absorbEntriesLocked");
        inserted_any = true;
    }
    return inserted_any;
}

// ─── TxnPrefixCursor ────────────────────────────────────────────────

pub const TxnPrefixCursor = struct {
    allocator: std.mem.Allocator,
    read_txn: lmdb.Txn,
    lmdb_cur: lmdb.Cursor,
    has_lmdb: bool,
    prefix: []u8,
    overlay: []Entry,
    ov_idx: usize,
    have_tree: bool,
    tree_key: []const u8,
    tree_val: []const u8,
    out_key: []const u8,
    out_val: []const u8,

    pub const Entry = struct {
        key: []u8,
        value: ?[]u8,
        pub fn lessThan(_: void, a: Entry, b: Entry) bool {
            return std.mem.lessThan(u8, a.key, b.key);
        }
    };

    fn primeTree(self: *TxnPrefixCursor) !void {
        if (!self.has_lmdb) {
            self.have_tree = false;
            return;
        }
        const pair = if (self.prefix.len == 0)
            try self.lmdb_cur.first()
        else
            try self.lmdb_cur.seekGe(self.prefix);
        if (pair) |p| {
            if (std.mem.startsWith(u8, p.key, self.prefix)) {
                self.tree_key = p.key;
                self.tree_val = p.value;
                self.have_tree = true;
                return;
            }
        }
        self.have_tree = false;
    }

    fn advanceTree(self: *TxnPrefixCursor) !void {
        if (!self.has_lmdb) {
            self.have_tree = false;
            return;
        }
        const pair = try self.lmdb_cur.next();
        if (pair) |p| {
            if (std.mem.startsWith(u8, p.key, self.prefix)) {
                self.tree_key = p.key;
                self.tree_val = p.value;
                self.have_tree = true;
                return;
            }
        }
        self.have_tree = false;
    }

    pub fn next(self: *TxnPrefixCursor) !bool {
        while (true) {
            const have_ov = self.ov_idx < self.overlay.len;
            if (!self.have_tree and !have_ov) return false;
            if (self.have_tree and have_ov) {
                const ord = std.mem.order(u8, self.tree_key, self.overlay[self.ov_idx].key);
                switch (ord) {
                    .lt => {
                        self.out_key = self.tree_key;
                        self.out_val = self.tree_val;
                        try self.advanceTree();
                        return true;
                    },
                    .gt => {
                        const e = self.overlay[self.ov_idx];
                        self.ov_idx += 1;
                        if (e.value) |v| {
                            self.out_key = e.key;
                            self.out_val = v;
                            return true;
                        }
                        continue;
                    },
                    .eq => {
                        const e = self.overlay[self.ov_idx];
                        self.ov_idx += 1;
                        try self.advanceTree();
                        if (e.value) |v| {
                            self.out_key = e.key;
                            self.out_val = v;
                            return true;
                        }
                        continue;
                    },
                }
            } else if (self.have_tree) {
                self.out_key = self.tree_key;
                self.out_val = self.tree_val;
                try self.advanceTree();
                return true;
            } else {
                const e = self.overlay[self.ov_idx];
                self.ov_idx += 1;
                if (e.value) |v| {
                    self.out_key = e.key;
                    self.out_val = v;
                    return true;
                }
                continue;
            }
        }
    }

    pub fn key(self: *const TxnPrefixCursor) []const u8 {
        return self.out_key;
    }
    pub fn value(self: *const TxnPrefixCursor) []const u8 {
        return self.out_val;
    }

    pub fn deinit(self: *TxnPrefixCursor) void {
        if (self.has_lmdb) {
            self.lmdb_cur.close();
            self.read_txn.abort();
        }
        for (self.overlay) |e| {
            self.allocator.free(e.key);
            if (e.value) |v| self.allocator.free(v);
        }
        self.allocator.free(self.overlay);
        self.allocator.free(self.prefix);
        self.* = undefined;
    }
};

// ─── StoreLease ─────────────────────────────────────────────────────

/// Exclusive dispatch handle for a tenant. While held, no other thread
/// can begin Txns for this tenant. Reads through the lease see only
/// `main_overlay` + LMDB — never an in-flight chain (those are this
/// lease holder's own; read through the Txn handle for that).
///
/// Release is mandatory; the lease drops the dispatch_lock on
/// `release`. A Txn obtained via `beginTxn` outlives the lease — the
/// speculative-apply recipe releases the lease as soon as dispatch is
/// done, while the Txn stays in the chain until raft commits or
/// rejects.
pub const StoreLease = struct {
    manifest: *Manifest,
    tenant_id: u64,
    tenant_state: *TenantState,

    /// Open a new top-level Txn at the tail of this tenant's chain.
    /// Reads through the Txn see its own writes + older chain entries
    /// + the tenant's main_overlay + LMDB.
    ///
    /// Phase 2b: opening a new tail also **seals the previous tail**'s
    /// mutable overlay into an immutable Layer (if it has writes).
    /// The protocol invariant — only the current lease holder writes
    /// to a Txn, and the previous lease must have released before this
    /// call could acquire the dispatch lock — makes this safe: no
    /// thread is racing puts against the seal.
    pub fn beginTxn(self: *StoreLease) !*Txn {
        try self.manifest.checkAlive();
        const ts = self.tenant_state;
        ts.lock.lock();
        defer ts.lock.unlock();

        // Seal the predecessor's writes (if any) before linking the
        // new tail. Empty-overlay predecessors stay unsealed —
        // `sealed` remains null and reads short-circuit through the
        // empty overlay map; no Layer allocated for a no-op Txn.
        //
        // A predecessor may *already* be sealed: if a fast-path Txn
        // sat above this one and spliced itself out (read-only,
        // speculation-free), the seal performed at that fast-path
        // open is sticky. Skip in that case — the writes are already
        // in the Layer and re-sealing would double-seal an empty
        // overlay.
        if (ts.chain_tail) |prev| {
            if (prev.sealed == null and prev.overlay.entries.count() > 0) {
                prev.sealed = prev.overlay.sealLocked(ts.next_layer_id);
                ts.next_layer_id += 1;
            }
        }

        const txn = self.manifest.allocator.create(Txn) catch
            @panic("OOM allocating Txn in beginTxn");
        txn.* = .{
            .manifest = self.manifest,
            .tenant_id = self.tenant_id,
            .tenant_state = ts,
            .parent = null,
            .chain_prev = ts.chain_tail,
            .chain_next = null,
            .overlay = Overlay.init(self.manifest.allocator),
            .sealed = null,
            .open_child = null,
            .saw_speculation = false,
        };
        if (ts.chain_tail) |tail| {
            tail.chain_next = txn;
        } else {
            ts.chain_head = txn;
        }
        ts.chain_tail = txn;
        return txn;
    }

    /// Point-read against committed state (blessed stack + LMDB).
    /// Does NOT see this lease's in-flight Txns.
    pub fn get(self: *StoreLease, allocator: std.mem.Allocator, key: []const u8) !?[]u8 {
        const ts = self.tenant_state;
        ts.lock.lock();
        defer ts.lock.unlock();
        self.manifest.metrics.recordGet();
        {
            const blessed = ts.blessed.items;
            var i: usize = blessed.len;
            while (i > 0) {
                i -= 1;
                if (blessed[i].get(key)) |entry| {
                    switch (entry) {
                        .value => |v| return try allocator.dupe(u8, v),
                        .tombstone => return null,
                    }
                }
            }
        }
        const dbi = self.manifest.lookupDbi(self.tenant_id) orelse return null;
        var txn = try lmdb.Txn.beginRead(&self.manifest.env);
        defer txn.abort();
        if (try txn.get(dbi, key)) |bytes| return try allocator.dupe(u8, bytes);
        return null;
    }

    /// Prefix scan over committed state (blessed stack + LMDB).
    pub fn scanPrefix(self: *StoreLease, prefix: []const u8) !TxnPrefixCursor {
        var entries: std.ArrayListUnmanaged(TxnPrefixCursor.Entry) = .empty;
        errdefer {
            for (entries.items) |e| {
                self.manifest.allocator.free(e.key);
                if (e.value) |v| self.manifest.allocator.free(v);
            }
            entries.deinit(self.manifest.allocator);
        }
        {
            const ts = self.tenant_state;
            ts.lock.lock();
            defer ts.lock.unlock();
            // Newer blessed Layer wins on key collisions (closer to
            // the cursor). `seen` enforces dedup across layers.
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            defer seen.deinit(self.manifest.allocator);
            var i: usize = ts.blessed.items.len;
            while (i > 0) {
                i -= 1;
                var it = ts.blessed.items[i].entries.iterator();
                while (it.next()) |e| {
                    const k = e.key_ptr.*;
                    if (!std.mem.startsWith(u8, k, prefix)) continue;
                    const gop = seen.getOrPut(self.manifest.allocator, k) catch
                        @panic("OOM in StoreLease.scanPrefix dedup");
                    if (gop.found_existing) continue;
                    const k_copy = self.manifest.allocator.dupe(u8, k) catch
                        @panic("OOM duping key in StoreLease.scanPrefix");
                    gop.key_ptr.* = k_copy; // own the dedup key
                    const v_copy: ?[]u8 = switch (e.value_ptr.*) {
                        .value => |v| self.manifest.allocator.dupe(u8, v) catch
                            @panic("OOM duping value in StoreLease.scanPrefix"),
                        .tombstone => null,
                    };
                    entries.append(self.manifest.allocator, .{ .key = k_copy, .value = v_copy }) catch
                        @panic("OOM appending entry in StoreLease.scanPrefix");
                }
            }
        }
        std.mem.sort(TxnPrefixCursor.Entry, entries.items, {}, TxnPrefixCursor.Entry.lessThan);
        const overlay_slice = entries.toOwnedSlice(self.manifest.allocator) catch
            @panic("OOM materializing slice in StoreLease.scanPrefix");
        errdefer {
            for (overlay_slice) |e| {
                self.manifest.allocator.free(e.key);
                if (e.value) |v| self.manifest.allocator.free(v);
            }
            self.manifest.allocator.free(overlay_slice);
        }

        var read_txn: lmdb.Txn = .{ .ptr = null };
        var lmdb_cur: lmdb.Cursor = .{ .ptr = null };
        var has_lmdb = false;
        if (self.manifest.lookupDbi(self.tenant_id)) |dbi| {
            read_txn = try lmdb.Txn.beginRead(&self.manifest.env);
            errdefer read_txn.abort();
            lmdb_cur = try read_txn.openCursor(dbi);
            has_lmdb = true;
        }
        errdefer if (has_lmdb) {
            lmdb_cur.close();
            read_txn.abort();
        };

        var cur: TxnPrefixCursor = .{
            .allocator = self.manifest.allocator,
            .read_txn = read_txn,
            .lmdb_cur = lmdb_cur,
            .has_lmdb = has_lmdb,
            .prefix = self.manifest.allocator.dupe(u8, prefix) catch
                @panic("OOM duping prefix in StoreLease.scanPrefix"),
            .overlay = overlay_slice,
            .ov_idx = 0,
            .have_tree = false,
            .tree_key = &.{},
            .tree_val = &.{},
            .out_key = &.{},
            .out_val = &.{},
        };
        try cur.primeTree();
        return cur;
    }

    /// Drop the dispatch lock. Required. Any Txns this lease opened
    /// remain in the chain until their own commit / rollback.
    pub fn release(self: *StoreLease) void {
        const ts = self.tenant_state;
        const manifest = self.manifest;
        ts.dispatch_lock.unlock();
        manifest.metrics.recordRelease();
        // Drop the reference we took in acquire / tryAcquire. If this
        // tenant was dropped (so the tenants map no longer holds a
        // reference) and we were the last lease holder, this frees
        // the TenantState.
        ts.releaseRef(manifest.allocator);
        self.* = undefined;
    }
};

// ─── Snapshot ───────────────────────────────────────────────────────

/// Release every Layer ref held by a captured snapshot, then free the
/// backing arrays. Called on `Snapshot.close` and on the errdefer path
/// of `openSnapshot`.
fn freeSnapshotLayers(
    allocator: std.mem.Allocator,
    map: *std.AutoHashMapUnmanaged(u64, []*Layer),
) void {
    var it = map.iterator();
    while (it.next()) |entry| {
        for (entry.value_ptr.*) |layer| layer.release();
        allocator.free(entry.value_ptr.*);
    }
    map.deinit(allocator);
}

// ─── Read-set capture (Phase 2e.C) ───────────────────────────────────
//
// A `Snapshot` can be put into capture mode (`beginCapture` /
// `takeCapture`). While capture is active, every `Snapshot.get` and
// `Snapshot.scanPrefix` records what it observed into a per-snapshot
// buffer; `takeCapture` transfers ownership of the captured data
// into a `ReadSet` the caller can hold past `Snapshot.close`.
//
// The ReadSet is the substrate-level primitive for the aria-side
// hermetic-replay tape (Phase 2e.aria.C). kvexp produces faithful
// recorded observations; aria wraps them with `(request, envelope)`
// to assemble the full per-request artifact and drives the replay.

/// One observed key in a captured `ReadSet`. The value field is
/// `null` for both tombstone-shadowed reads and true-absence reads
/// — replay only needs to know what the handler observed, which is
/// "not found" in both cases. `layer_id` distinguishes the
/// provenance for audit / pinning purposes:
///   * `Some(id)` — observation resolved in the blessed Layer with
///                  that id (either a value hit or a tombstone hit).
///   * `null`     — observation resolved in LMDB, or no source
///                  contained the key (true absence).
pub const ReadRecord = struct {
    key: []const u8,
    value: ?[]const u8,
    layer_id: ?u64,
};

/// One captured point-read: which store, and what was observed.
pub const PointRead = struct {
    store_id: u64,
    record: ReadRecord,
};

/// One captured `scanPrefix` invocation: the prefix that was asked
/// for, plus every key the cursor would have enumerated (sorted
/// ascending by key). This records the *full* result set rather
/// than just what the caller iterated — needed so replay catches
/// "scan range with no matches" / "scan that stopped early"
/// distinctions deterministically.
///
/// Phase 2e.C ships scan capture with `layer_id = null` for every
/// entry — the merge across blessed layers + LMDB loses per-entry
/// attribution and threading it through is a future enhancement.
/// Replay correctness doesn't need layer_id; the value is what
/// matters.
pub const ScanCapture = struct {
    store_id: u64,
    prefix: []const u8,
    entries: []const ReadRecord,
};

/// The captured set returned by `Snapshot.takeCapture`. Owns all
/// the key / value / prefix bytes; can outlive the Snapshot it was
/// captured against.
pub const ReadSet = struct {
    points: []const PointRead,
    scans: []const ScanCapture,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *ReadSet) void {
        for (self.points) |p| {
            self.allocator.free(p.record.key);
            if (p.record.value) |v| self.allocator.free(v);
        }
        self.allocator.free(self.points);
        for (self.scans) |s| {
            self.allocator.free(s.prefix);
            for (s.entries) |e| {
                self.allocator.free(e.key);
                if (e.value) |v| self.allocator.free(v);
            }
            self.allocator.free(s.entries);
        }
        self.allocator.free(self.scans);
        self.* = undefined;
    }
};

/// Internal capture state held on the Snapshot while capture is
/// active. Records pointers / clones into its own allocator;
/// `takeCapture` transfers the storage to the public `ReadSet`.
const CaptureBuffer = struct {
    allocator: std.mem.Allocator,
    points: std.ArrayListUnmanaged(PointRead) = .empty,
    scans: std.ArrayListUnmanaged(ScanCapture) = .empty,

    fn deinit(self: *CaptureBuffer) void {
        for (self.points.items) |p| {
            self.allocator.free(p.record.key);
            if (p.record.value) |v| self.allocator.free(v);
        }
        self.points.deinit(self.allocator);
        for (self.scans.items) |s| {
            self.allocator.free(s.prefix);
            for (s.entries) |e| {
                self.allocator.free(e.key);
                if (e.value) |v| self.allocator.free(v);
            }
            self.allocator.free(@constCast(s.entries));
        }
        self.scans.deinit(self.allocator);
    }

    /// Record an observation from `Snapshot.get`. Clones key + value
    /// into the buffer's allocator so the capture is independent of
    /// the original Snapshot / Layer lifetime.
    fn recordPoint(
        self: *CaptureBuffer,
        store_id: u64,
        key: []const u8,
        value_alias: ?[]const u8,
        layer_id: ?u64,
    ) std.mem.Allocator.Error!void {
        const k = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(k);
        const v: ?[]const u8 = if (value_alias) |va|
            try self.allocator.dupe(u8, va)
        else
            null;
        errdefer if (v) |vv| self.allocator.free(vv);
        try self.points.append(self.allocator, .{
            .store_id = store_id,
            .record = .{ .key = k, .value = v, .layer_id = layer_id },
        });
    }
};

pub const Snapshot = struct {
    manifest: *Manifest,
    read_txn: lmdb.Txn,
    /// Per-tenant captured blessed stack. Each slice is newest-last
    /// (matching `TenantState.blessed`), each Layer holds a snapshot-
    /// owned refcount unit. Reads walk newest → oldest, then descend
    /// to the captured `read_txn`.
    layers: std.AutoHashMapUnmanaged(u64, []*Layer),
    /// Phase 2e.C: opt-in read-set capture. `null` for the
    /// (default) capture-off case; `Some` when `beginCapture` has
    /// been called and not yet matched by `takeCapture`.
    capture: ?CaptureBuffer = null,

    pub fn close(self: *Snapshot) void {
        _ = self.manifest.metrics.snapshot_close_total.fetchAdd(1, .monotonic);
        if (self.capture) |*buf| buf.deinit();
        self.capture = null;
        freeSnapshotLayers(self.manifest.allocator, &self.layers);
        self.read_txn.abort();
        self.* = undefined;
    }

    /// Turn on read-set capture for this Snapshot (Phase 2e.C).
    /// Subsequent `get` / `scanPrefix` calls record what they
    /// observed into a per-snapshot buffer; `takeCapture` later
    /// transfers the captured data into a `ReadSet` the caller can
    /// hold past `Snapshot.close`. The `allocator` argument owns the
    /// captured key / value / prefix bytes — typically the host's
    /// long-lived arena, distinct from the per-call short-term
    /// allocator passed to `get`.
    ///
    /// Returns `error.CaptureAlreadyOpen` if capture is already on
    /// (one capture session at a time per Snapshot).
    pub fn beginCapture(self: *Snapshot, allocator: std.mem.Allocator) !void {
        if (self.capture != null) return error.CaptureAlreadyOpen;
        self.capture = .{ .allocator = allocator };
    }

    /// Stop capturing and transfer ownership of the recorded data
    /// to the caller. The returned `ReadSet` outlives the Snapshot
    /// — close the Snapshot at any time after, freeing the ReadSet
    /// via `ReadSet.deinit` when done.
    ///
    /// Returns `error.NoActiveCapture` if `beginCapture` was never
    /// called (or has already been matched by a `takeCapture`).
    pub fn takeCapture(self: *Snapshot) !ReadSet {
        if (self.capture == null) return error.NoActiveCapture;
        var buf = self.capture.?;
        self.capture = null;
        const points = try buf.points.toOwnedSlice(buf.allocator);
        const scans = try buf.scans.toOwnedSlice(buf.allocator);
        return .{
            .points = points,
            .scans = scans,
            .allocator = buf.allocator,
        };
    }

    pub fn get(
        self: *Snapshot,
        allocator: std.mem.Allocator,
        store_id: u64,
        key: []const u8,
    ) !?[]u8 {
        self.manifest.metrics.recordGet();

        // Walk newest → oldest, recording the source on hit. The
        // result is either:
        //   * a value alias into Layer or LMDB memory + `found_layer`
        //     set to the producing layer (null for LMDB),
        //   * a tombstone observation + `found_layer` set to the
        //     layer that contained it (caller sees null),
        //   * true absence — neither blessed nor LMDB had the key.
        var found_value_alias: ?[]const u8 = null;
        var found_layer: ?u64 = null;
        var saw_tombstone = false;

        if (self.layers.get(store_id)) |refs| {
            var i: usize = refs.len;
            while (i > 0) {
                i -= 1;
                if (refs[i].get(key)) |entry| {
                    switch (entry) {
                        .value => |v| {
                            found_value_alias = v;
                            found_layer = refs[i].id;
                        },
                        .tombstone => {
                            saw_tombstone = true;
                            found_layer = refs[i].id;
                        },
                    }
                    break;
                }
            }
        }
        if (found_value_alias == null and !saw_tombstone) {
            if (self.manifest.lookupDbi(store_id)) |dbi| {
                if (try self.read_txn.get(dbi, key)) |bytes| {
                    found_value_alias = bytes;
                }
            }
        }

        // Record into capture, if active. Tombstone observations
        // collapse to `value = null` since the handler sees null in
        // both cases; `layer_id` preserves the distinction for
        // consumers that care.
        if (self.capture) |*buf| {
            const observed_value: ?[]const u8 =
                if (saw_tombstone) null else found_value_alias;
            try buf.recordPoint(store_id, key, observed_value, found_layer);
        }

        if (saw_tombstone) return null;
        if (found_value_alias) |v| return try allocator.dupe(u8, v);
        return null;
    }

    pub fn scanPrefix(self: *Snapshot, store_id: u64, prefix: []const u8) !SnapshotPrefixCursor {
        var entries: std.ArrayListUnmanaged(TxnPrefixCursor.Entry) = .empty;
        errdefer {
            for (entries.items) |e| {
                self.manifest.allocator.free(e.key);
                if (e.value) |v| self.manifest.allocator.free(v);
            }
            entries.deinit(self.manifest.allocator);
        }
        if (self.layers.get(store_id)) |refs| {
            // Newest → oldest so the closer-to-cursor layer wins. The
            // dedup map ensures each key is materialized once; the
            // sort at the end gives the cursor merge its precondition.
            var dedup: std.StringHashMapUnmanaged(?[]u8) = .empty;
            defer dedup.deinit(self.manifest.allocator);
            var ordered_keys: std.ArrayListUnmanaged([]u8) = .empty;
            defer ordered_keys.deinit(self.manifest.allocator);
            var i: usize = refs.len;
            while (i > 0) {
                i -= 1;
                _ = absorbEntriesLocked(self.manifest.allocator, &refs[i].entries, prefix, &dedup, &ordered_keys);
            }
            entries.ensureTotalCapacity(self.manifest.allocator, ordered_keys.items.len) catch
                @panic("OOM reserving cursor entries in Snapshot.scanPrefix");
            for (ordered_keys.items) |k| {
                const v = dedup.get(k).?;
                entries.appendAssumeCapacity(.{ .key = k, .value = v });
            }
        }
        std.mem.sort(TxnPrefixCursor.Entry, entries.items, {}, TxnPrefixCursor.Entry.lessThan);
        const overlay_slice = entries.toOwnedSlice(self.manifest.allocator) catch
            @panic("OOM materializing slice in Snapshot.scanPrefix");
        errdefer {
            for (overlay_slice) |e| {
                self.manifest.allocator.free(e.key);
                if (e.value) |v| self.manifest.allocator.free(v);
            }
            self.manifest.allocator.free(overlay_slice);
        }

        var lmdb_cur: lmdb.Cursor = .{ .ptr = null };
        var has_lmdb = false;
        if (self.manifest.lookupDbi(store_id)) |dbi| {
            lmdb_cur = try self.read_txn.openCursor(dbi);
            has_lmdb = true;
        }
        errdefer if (has_lmdb) lmdb_cur.close();

        var cur: SnapshotPrefixCursor = .{
            .allocator = self.manifest.allocator,
            .lmdb_cur = lmdb_cur,
            .has_lmdb = has_lmdb,
            .prefix = self.manifest.allocator.dupe(u8, prefix) catch
                @panic("OOM duping prefix in Snapshot.scanPrefix"),
            .overlay = overlay_slice,
            .ov_idx = 0,
            .have_tree = false,
            .tree_key = &.{},
            .tree_val = &.{},
            .out_key = &.{},
            .out_val = &.{},
        };
        try cur.primeTree();

        // Capture-on path (Phase 2e.C): eagerly drain the live cursor
        // into a sorted full result set, record it in the capture
        // buffer, and return a pre-materialized cursor over the same
        // data so the caller's iteration produces identical output.
        //
        // The eager drain is the only way to capture the *full* set —
        // a lazy cursor would let the caller stop early and lose
        // tail entries, which would break replay determinism. Cost:
        // an extra pass + a clone per entry; opt-in via beginCapture.
        if (self.capture != null) {
            return try self.scanPrefixDrainForCapture(store_id, prefix, &cur);
        }
        return cur;
    }

    /// Helper for `scanPrefix` capture mode (Phase 2e.C). Drains the
    /// live merge cursor into a fresh sorted slice, records it in
    /// the capture buffer (separate clones), and returns a new
    /// cursor that walks the captured slice with `has_lmdb = false`.
    /// The live cursor is consumed + deinited; the returned cursor
    /// is independent.
    fn scanPrefixDrainForCapture(
        self: *Snapshot,
        store_id: u64,
        prefix: []const u8,
        live: *SnapshotPrefixCursor,
    ) !SnapshotPrefixCursor {
        // The live cursor is mid-prime. Drain it, collecting one
        // independent clone per entry for the new (pre-materialized)
        // cursor (owned by the manifest's allocator), and a second
        // clone for the capture buffer (owned by the *capture's*
        // allocator so the ReadSet can be freed independently).
        const alloc = self.manifest.allocator;
        const cap_alloc = self.capture.?.allocator;
        var captured_entries: std.ArrayListUnmanaged(ReadRecord) = .empty;
        var cursor_overlay: std.ArrayListUnmanaged(TxnPrefixCursor.Entry) = .empty;
        // On any failure, free everything we've cloned so far —
        // captured_entries via cap_alloc, cursor_overlay via alloc.
        errdefer {
            for (captured_entries.items) |e| {
                cap_alloc.free(e.key);
                if (e.value) |v| cap_alloc.free(v);
            }
            captured_entries.deinit(cap_alloc);
            for (cursor_overlay.items) |e| {
                alloc.free(e.key);
                if (e.value) |v| alloc.free(v);
            }
            cursor_overlay.deinit(alloc);
        }

        while (try live.next()) {
            const k = live.key();
            const v = live.value();
            try captured_entries.append(cap_alloc, .{
                .key = try cap_alloc.dupe(u8, k),
                .value = try cap_alloc.dupe(u8, v),
                // Phase 2e.C ships scan capture without per-entry
                // layer attribution — see ScanCapture's doc comment.
                .layer_id = null,
            });
            try cursor_overlay.append(alloc, .{
                .key = try alloc.dupe(u8, k),
                .value = try alloc.dupe(u8, v),
            });
        }
        live.deinit();

        // Stash the captured set in the buffer. The entries slice +
        // every key/value byte is owned by `cap_alloc`; the buffer's
        // own bookkeeping (the ScanCapture struct in the scans list)
        // is also `cap_alloc`.
        const cap_buf = &self.capture.?;
        try cap_buf.scans.append(cap_alloc, .{
            .store_id = store_id,
            .prefix = try cap_alloc.dupe(u8, prefix),
            .entries = try captured_entries.toOwnedSlice(cap_alloc),
        });

        // Build a fresh cursor over our owned-overlay slice. No
        // LMDB-side iteration needed — the drained list already
        // covers the LMDB merge.
        var out: SnapshotPrefixCursor = .{
            .allocator = alloc,
            .lmdb_cur = .{ .ptr = null },
            .has_lmdb = false,
            .prefix = try alloc.dupe(u8, prefix),
            .overlay = try cursor_overlay.toOwnedSlice(alloc),
            .ov_idx = 0,
            .have_tree = false,
            .tree_key = &.{},
            .tree_val = &.{},
            .out_key = &.{},
            .out_val = &.{},
        };
        try out.primeTree();
        return out;
    }

    pub fn listStores(self: *Snapshot, allocator: std.mem.Allocator) ![]u64 {
        var list: std.ArrayListUnmanaged(u64) = .empty;
        errdefer list.deinit(allocator);
        var cur = try self.read_txn.openCursor(self.manifest.stores_dbi);
        defer cur.close();
        var pair = try cur.first();
        while (pair) |p| : (pair = try cur.next()) {
            try list.append(allocator, decodeStoreIdKey(p.key));
        }
        return try list.toOwnedSlice(allocator);
    }
};

/// SnapshotPrefixCursor uses TxnPrefixCursor's merge logic; the only
/// difference is it doesn't own the read_txn (the Snapshot does).
pub const SnapshotPrefixCursor = struct {
    allocator: std.mem.Allocator,
    lmdb_cur: lmdb.Cursor,
    has_lmdb: bool,
    prefix: []u8,
    overlay: []TxnPrefixCursor.Entry,
    ov_idx: usize,
    have_tree: bool,
    tree_key: []const u8,
    tree_val: []const u8,
    out_key: []const u8,
    out_val: []const u8,

    fn primeTree(self: *SnapshotPrefixCursor) !void {
        if (!self.has_lmdb) {
            self.have_tree = false;
            return;
        }
        const pair = if (self.prefix.len == 0)
            try self.lmdb_cur.first()
        else
            try self.lmdb_cur.seekGe(self.prefix);
        if (pair) |p| {
            if (std.mem.startsWith(u8, p.key, self.prefix)) {
                self.tree_key = p.key;
                self.tree_val = p.value;
                self.have_tree = true;
                return;
            }
        }
        self.have_tree = false;
    }

    fn advanceTree(self: *SnapshotPrefixCursor) !void {
        if (!self.has_lmdb) {
            self.have_tree = false;
            return;
        }
        const pair = try self.lmdb_cur.next();
        if (pair) |p| {
            if (std.mem.startsWith(u8, p.key, self.prefix)) {
                self.tree_key = p.key;
                self.tree_val = p.value;
                self.have_tree = true;
                return;
            }
        }
        self.have_tree = false;
    }

    pub fn next(self: *SnapshotPrefixCursor) !bool {
        while (true) {
            const have_ov = self.ov_idx < self.overlay.len;
            if (!self.have_tree and !have_ov) return false;
            if (self.have_tree and have_ov) {
                const ord = std.mem.order(u8, self.tree_key, self.overlay[self.ov_idx].key);
                switch (ord) {
                    .lt => {
                        self.out_key = self.tree_key;
                        self.out_val = self.tree_val;
                        try self.advanceTree();
                        return true;
                    },
                    .gt => {
                        const e = self.overlay[self.ov_idx];
                        self.ov_idx += 1;
                        if (e.value) |v| {
                            self.out_key = e.key;
                            self.out_val = v;
                            return true;
                        }
                        continue;
                    },
                    .eq => {
                        const e = self.overlay[self.ov_idx];
                        self.ov_idx += 1;
                        try self.advanceTree();
                        if (e.value) |v| {
                            self.out_key = e.key;
                            self.out_val = v;
                            return true;
                        }
                        continue;
                    },
                }
            } else if (self.have_tree) {
                self.out_key = self.tree_key;
                self.out_val = self.tree_val;
                try self.advanceTree();
                return true;
            } else {
                const e = self.overlay[self.ov_idx];
                self.ov_idx += 1;
                if (e.value) |v| {
                    self.out_key = e.key;
                    self.out_val = v;
                    return true;
                }
                continue;
            }
        }
    }

    pub fn key(self: *const SnapshotPrefixCursor) []const u8 {
        return self.out_key;
    }
    pub fn value(self: *const SnapshotPrefixCursor) []const u8 {
        return self.out_val;
    }

    pub fn deinit(self: *SnapshotPrefixCursor) void {
        if (self.has_lmdb) self.lmdb_cur.close();
        for (self.overlay) |e| {
            self.allocator.free(e.key);
            if (e.value) |v| self.allocator.free(v);
        }
        self.allocator.free(self.overlay);
        self.allocator.free(self.prefix);
        self.* = undefined;
    }
};

// ─── State transfer dump/load ──────────────────────────────────────

pub const SNAPSHOT_MAGIC: u32 = 0x4B565853;
pub const SNAPSHOT_VERSION: u8 = 1;
pub const SNAP_TAG_KV: u8 = 1;
pub const SNAP_TAG_END: u8 = 2;

pub fn dumpSnapshot(snap: *Snapshot, writer: anytype) !void {
    try writer.writeInt(u32, SNAPSHOT_MAGIC, .little);
    try writer.writeByte(SNAPSHOT_VERSION);
    try writer.writeInt(u64, 0, .little); // reserved
    try writer.writeInt(u64, try snap.manifest.durableRaftIdx(), .little);

    const stores = try snap.listStores(snap.manifest.allocator);
    defer snap.manifest.allocator.free(stores);

    for (stores) |id| {
        var cur = try snap.scanPrefix(id, "");
        defer cur.deinit();
        while (try cur.next()) {
            const k = cur.key();
            const v = cur.value();
            try writer.writeByte(SNAP_TAG_KV);
            try writer.writeInt(u64, id, .little);
            try writer.writeInt(u16, @intCast(k.len), .little);
            try writer.writeInt(u16, @intCast(v.len), .little);
            try writer.writeAll(k);
            try writer.writeAll(v);
        }
    }
    try writer.writeByte(SNAP_TAG_END);
}

pub fn loadSnapshot(manifest: *Manifest, reader: anytype) !u64 {
    const magic = try reader.readInt(u32, .little);
    if (magic != SNAPSHOT_MAGIC) return error.InvalidSnapshotFormat;
    const version = try reader.readByte();
    if (version != SNAPSHOT_VERSION) return error.UnsupportedSnapshotVersion;
    _ = try reader.readInt(u64, .little);
    const last_applied = try reader.readInt(u64, .little);

    const KMAX = 256;
    const VMAX = 1 << 20;
    var key_buf: [KMAX]u8 = undefined;
    var val_buf: [VMAX]u8 = undefined;

    // One lease + one Txn per tenant. Leases are released at the end;
    // Txns commit at the end. Both maps share the same key set.
    var leases: std.AutoHashMapUnmanaged(u64, StoreLease) = .empty;
    defer {
        var lit = leases.iterator();
        while (lit.next()) |entry| entry.value_ptr.release();
        leases.deinit(manifest.allocator);
    }
    var txns: std.AutoHashMapUnmanaged(u64, *Txn) = .empty;
    defer txns.deinit(manifest.allocator);
    errdefer {
        var it = txns.iterator();
        while (it.next()) |entry| entry.value_ptr.*.rollback();
    }

    while (true) {
        const tag = try reader.readByte();
        switch (tag) {
            SNAP_TAG_END => break,
            SNAP_TAG_KV => {
                const id = try reader.readInt(u64, .little);
                const klen = try reader.readInt(u16, .little);
                const vlen = try reader.readInt(u16, .little);
                if (klen > key_buf.len or vlen > val_buf.len) return error.InvalidSnapshotFormat;
                try reader.readNoEof(key_buf[0..klen]);
                try reader.readNoEof(val_buf[0..vlen]);
                if (!(try manifest.hasStore(id))) try manifest.createStore(id);
                const lease_gop = leases.getOrPut(manifest.allocator, id) catch
                    @panic("OOM in loadSnapshot.leases.getOrPut");
                if (!lease_gop.found_existing) {
                    lease_gop.value_ptr.* = try manifest.acquire(id);
                }
                const txn_gop = txns.getOrPut(manifest.allocator, id) catch
                    @panic("OOM in loadSnapshot.txns.getOrPut");
                if (!txn_gop.found_existing) {
                    txn_gop.value_ptr.* = try lease_gop.value_ptr.beginTxn();
                }
                try txn_gop.value_ptr.*.put(key_buf[0..klen], val_buf[0..vlen]);
            },
            else => return error.InvalidSnapshotFormat,
        }
    }
    // Commit all txns. Each tenant's chain has exactly one entry (we
    // created it at first put for that tenant), so each commit is the
    // chain head. After this, the txns map holds dangling pointers
    // — clear it so the errdefer above doesn't double-free.
    var it = txns.iterator();
    while (it.next()) |entry| try entry.value_ptr.*.commit();
    txns.clearRetainingCapacity();
    return last_applied;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

const testing = std.testing;

const Harness = struct {
    tmp: std.testing.TmpDir,
    // Heap-allocated so the path pointer is stable across Harness moves.
    // Earlier versions stored path as a slice into an in-struct array;
    // since `init()` returns by value, the slice's pointer kept pointing
    // at init's stack-local copy of that array — silently corrupted by
    // any later caller whose stack happened to overwrite that slot.
    path: [:0]u8,
    manifest: *Manifest,

    fn init() !Harness {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_path = try tmp.dir.realpath(".", &dir_buf);
        const tmp_path = try std.fmt.allocPrint(testing.allocator, "{s}/kvexp-test.mdb", .{dir_path});
        defer testing.allocator.free(tmp_path);
        const path = try testing.allocator.dupeZ(u8, tmp_path);
        errdefer testing.allocator.free(path);
        const manifest = try testing.allocator.create(Manifest);
        errdefer testing.allocator.destroy(manifest);
        try manifest.init(testing.allocator, path, .{
            .max_map_size = 32 * 1024 * 1024,
            .max_stores = 256,
        });
        return .{ .tmp = tmp, .path = path, .manifest = manifest };
    }

    fn deinit(self: *Harness) void {
        self.manifest.deinit();
        testing.allocator.destroy(self.manifest);
        testing.allocator.free(self.path);
        self.tmp.cleanup();
    }

    fn cycle(self: *Harness) !void {
        self.manifest.deinit();
        try self.manifest.init(testing.allocator, self.path, .{
            .max_map_size = 32 * 1024 * 1024,
            .max_stores = 256,
        });
    }

    /// Test helper: acquire the lease, begin a Txn, release the lease.
    /// Mirrors the speculative-apply pattern where the lease is held
    /// only for dispatch and the Txn outlives it. Caller is responsible
    /// for committing or rolling back the returned Txn.
    fn quickTxn(self: *Harness, tenant_id: u64) !*Txn {
        var lease = try self.manifest.acquire(tenant_id);
        defer lease.release();
        return try lease.beginTxn();
    }
};

test "Manifest: create + reopen survives" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(7);
    try h.manifest.flush();
    try h.cycle();
    try testing.expect(try h.manifest.hasStore(7));
}

test "Txn: simple put then commit appends to blessed stack, reads see it" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var txn = try h.quickTxn(1);
    try txn.put("k", "v");
    try txn.commit();

    var s = try h.manifest.acquire(1);
    defer s.release();
    const got = (try s.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("v", got);
}

test "Txn: rollback drops writes; blessed stack untouched" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var txn = try h.quickTxn(1);
    try txn.put("k", "v");
    txn.rollback();

    var s = try h.manifest.acquire(1);
    defer s.release();
    try testing.expect((try s.get(testing.allocator, "k")) == null);
}

test "Txn: reads see its own writes before commit" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var txn = try h.quickTxn(1);
    defer txn.rollback();
    try txn.put("k", "v");
    const got = (try txn.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("v", got);
}

test "Txn: chain reads see earlier txns' writes" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    var t2 = try h.quickTxn(1);
    // t2 should see t1's writes (chain reads backward).
    const got = (try t2.get(testing.allocator, "a")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("1", got);

    t2.rollback();
    t1.rollback();
}

test "Txn: top-level rollback cascades to successors" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    var t2 = try h.quickTxn(1);
    try t2.put("b", "2");
    var t3 = try h.quickTxn(1);
    try t3.put("c", "3");

    // Rollback t2 → t2 and t3 are dropped.
    t2.rollback();

    // Chain head is t1; only t1 remains open.
    try testing.expect(h.manifest.tenants.get(1).?.chain_head == t1);
    try testing.expect(h.manifest.tenants.get(1).?.chain_tail == t1);

    try t1.commit();

    var s = try h.manifest.acquire(1);
    defer s.release();
    const got = (try s.get(testing.allocator, "a")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("1", got);
    try testing.expect((try s.get(testing.allocator, "b")) == null);
    try testing.expect((try s.get(testing.allocator, "c")) == null);
}

// ── Phase 2b: seal-at-beginTxn behaviour ──────────────────────────────

test "Phase 2b: predecessor with writes is sealed when a successor opens" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    // Pre-successor: t1 still mutable; sealed is null.
    try testing.expect(t1.sealed == null);

    var t2 = try h.quickTxn(1);
    // Opening t2 sealed t1's overlay into a Layer.
    try testing.expect(t1.sealed != null);
    try testing.expectEqual(@as(usize, 0), t1.overlay.entries.count());
    try testing.expectEqual(@as(usize, 1), t1.sealed.?.count());
    // t2 reads through the sealed predecessor.
    const got = (try t2.get(testing.allocator, "a")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("1", got);

    t2.rollback();
    t1.rollback();
}

test "Phase 2b: empty predecessor stays unsealed; no Layer allocated" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1); // no writes
    var t2 = try h.quickTxn(1);
    // Empty predecessor → still unsealed (no Layer allocated for a
    // no-op Txn; the read walk short-circuits through the empty
    // overlay map).
    try testing.expect(t1.sealed == null);
    try testing.expectEqual(@as(usize, 0), t1.overlay.entries.count());
    t2.rollback();
    t1.rollback();
}

test "Phase 2b: tombstones survive seal; successor sees deletion" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    // Get a durable value under the chain so the tombstone has
    // something to shadow.
    {
        var t = try h.quickTxn(1);
        try t.put("k", "durable");
        try t.commit();
        try h.manifest.flush();
    }
    var t1 = try h.quickTxn(1);
    _ = try t1.delete("k");
    var t2 = try h.quickTxn(1);
    try testing.expect(t1.sealed != null);
    // t2 reads through Layer.get → tombstone → returns null without
    // descending to main_overlay / LMDB.
    try testing.expect((try t2.get(testing.allocator, "k")) == null);
    t2.rollback();
    t1.rollback();
}

test "Phase 2b: fast-path commit leaves sealed predecessor intact (no double-seal)" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t_writer = try h.quickTxn(1);
    try t_writer.put("k", "v");
    var t_ro = try h.quickTxn(1); // sealed t_writer on open
    try testing.expect(t_writer.sealed != null);
    const layer_before = t_writer.sealed.?;
    try t_ro.commit(); // fast path splices t_ro out; t_writer.sealed unchanged

    // Open another Txn — predecessor t_writer is already sealed; the
    // beginTxn seal step must NOT re-seal (would double-allocate and
    // strand the original Layer).
    var t_after = try h.quickTxn(1);
    try testing.expect(t_writer.sealed != null);
    try testing.expect(t_writer.sealed.? == layer_before);

    t_after.rollback();
    t_writer.rollback();
}

test "Phase 2b/2c: slow-path commit of a sealed Txn appends Layer to blessed stack" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    try t1.put("b", "2");
    var t2 = try h.quickTxn(1);
    try testing.expect(t1.sealed != null);

    // Commit t1 (chain head). Slow path (Phase 2c): sealed Layer is
    // moved by pointer onto the blessed stack — no data drain, no
    // copy. After commit, t1 is freed, the blessed stack has one
    // Layer with t1's writes.
    try t1.commit();

    const ts = h.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 1), ts.blessed.items.len);
    try testing.expectEqual(@as(usize, 2), ts.blessed.items[0].count());
    // t2 still reads through the blessed stack now (its sealed
    // predecessor is gone).
    const a = (try t2.get(testing.allocator, "a")).?;
    defer testing.allocator.free(a);
    try testing.expectEqualStrings("1", a);

    t2.rollback();
}

test "Phase 2b: rollback cascade releases sealed Layers (no leaks)" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    var t2 = try h.quickTxn(1); // seals t1
    try t2.put("b", "2");
    var t3 = try h.quickTxn(1); // seals t2
    try t3.put("c", "3");
    try testing.expect(t1.sealed != null);
    try testing.expect(t2.sealed != null);
    try testing.expect(t3.sealed == null); // still tail

    // Roll back t1: cascade frees t1 (sealed), t2 (sealed), t3
    // (unsealed). GPA in the testing allocator catches any leak.
    t1.rollback();

    const ts = h.manifest.tenants.get(1).?;
    try testing.expect(ts.chain_head == null);
    try testing.expect(ts.chain_tail == null);
}

// ── Phase 2c: blessed stack + refcount snapshots ───────────────────────

test "Phase 2c: multiple commits stack as separate blessed Layers; newer wins" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    // Three successive commits, each writing the same key. Each
    // appends its own Layer; no merge into a shared overlay.
    var t1 = try h.quickTxn(1);
    try t1.put("k", "v1");
    try t1.commit();
    var t2 = try h.quickTxn(1);
    try t2.put("k", "v2");
    try t2.commit();
    var t3 = try h.quickTxn(1);
    try t3.put("k", "v3");
    try t3.commit();

    const ts = h.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 3), ts.blessed.items.len);

    // Newest wins: a fresh lease.get returns "v3" (walks newest →
    // oldest, hits L_2 first).
    var s = try h.manifest.acquire(1);
    defer s.release();
    const got = (try s.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("v3", got);
}

test "Phase 2c: durabilize folds the stack into LMDB and releases the stack's refs" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    try t1.commit();
    var t2 = try h.quickTxn(1);
    try t2.put("b", "2");
    try t2.commit();

    const ts = h.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 2), ts.blessed.items.len);
    try testing.expect(ts.blessed_bytes > 0);

    try h.manifest.flush();

    // After fold: stack empty, bytes 0, data readable from LMDB.
    try testing.expectEqual(@as(usize, 0), ts.blessed.items.len);
    try testing.expectEqual(@as(usize, 0), ts.blessed_bytes);

    var s = try h.manifest.acquire(1);
    defer s.release();
    const a = (try s.get(testing.allocator, "a")).?;
    defer testing.allocator.free(a);
    try testing.expectEqualStrings("1", a);
    const b = (try s.get(testing.allocator, "b")).?;
    defer testing.allocator.free(b);
    try testing.expectEqualStrings("2", b);
}

test "Phase 2c: snapshot pins blessed Layers across durabilize (refcount survives fold)" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    try t.put("k", "v-before");
    try t.commit();

    // Open snapshot before the fold. It refcount-bumps the blessed
    // Layer; the stack's ref is independent.
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    // Add a second write *after* the snapshot — the snapshot must
    // not see it.
    var t2 = try h.quickTxn(1);
    try t2.put("k", "v-after");
    try t2.commit();

    // Fold the stack. The snapshot's ref keeps the original Layer
    // alive; the read walk descends the snapshot's captured layers
    // (not the now-empty stack).
    try h.manifest.flush();

    const ts = h.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 0), ts.blessed.items.len);

    const got = (try snap.get(testing.allocator, 1, "k")).?;
    defer testing.allocator.free(got);
    // Snapshot opened at the v-before moment — must NOT see v-after,
    // and the layer it pinned is still alive even after the fold.
    try testing.expectEqualStrings("v-before", got);
}

test "Phase 2c: durabilize preserves commits that arrived during the fold prefix" {
    // A commit between durabilize's "record count" step and the LMDB
    // commit appends to the stack at index >= count. Step 5 only
    // removes the recorded prefix; later commits survive into the
    // next fold. We don't have a concurrent commit here (the test
    // harness is single-threaded), so we emulate by manually
    // appending after capturing the count — but the easier
    // observable proof is: after a fold, a subsequent commit lands
    // back on the stack with bytes accounted, then folds clean on
    // the next durabilize.
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    try t1.commit();
    try h.manifest.flush(); // fold

    const ts = h.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 0), ts.blessed.items.len);

    var t2 = try h.quickTxn(1);
    try t2.put("b", "2");
    try t2.commit();
    try testing.expectEqual(@as(usize, 1), ts.blessed.items.len);
    try testing.expect(ts.blessed_bytes > 0);

    try h.manifest.flush();
    try testing.expectEqual(@as(usize, 0), ts.blessed.items.len);
    try testing.expectEqual(@as(usize, 0), ts.blessed_bytes);
}

test "Phase 2b: next_layer_id is monotone per tenant" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    var t2 = try h.quickTxn(1); // seals t1 → id 0
    try t2.put("b", "2");
    var t3 = try h.quickTxn(1); // seals t2 → id 1
    try testing.expectEqual(@as(u64, 0), t1.sealed.?.id);
    try testing.expectEqual(@as(u64, 1), t2.sealed.?.id);
    const ts = h.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(u64, 2), ts.next_layer_id);

    t3.rollback();
    t2.rollback();
    t1.rollback();
}

test "Txn: commit must be chain head" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    var t2 = try h.quickTxn(1);
    // t2 has writes, so it's not eligible for the read-only fast path
    // and must wait for chain-head ordering.
    try t2.put("x", "y");
    try testing.expectError(error.NotChainHead, t2.commit());
    t2.rollback();
    try t1.commit();
}

test "ReadOnly: pure read-only Txn behind a pending writer takes the fast path" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    // Pre-populate a durable value so reads can hit LMDB.
    {
        var seed = try h.quickTxn(1);
        try seed.put("k", "durable");
        try seed.commit();
        try h.manifest.flush();
    }

    var writer = try h.quickTxn(1);
    try writer.put("other", "speculative");

    // Read-only Txn opened after writer. Reads a key writer didn't
    // touch — should resolve via main_overlay/LMDB, not predecessor.
    var ro = try h.quickTxn(1);
    const got = (try ro.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("durable", got);
    try testing.expect(ro.canSkipRaftPropose());
    // Fast-path commit succeeds even though `ro` is not the chain head.
    try ro.commit();
    // Writer is still committable as the (now only) chain head.
    try writer.commit();
}

test "ReadOnly: speculation hit blocks the fast path" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var writer = try h.quickTxn(1);
    try writer.put("k", "speculative");
    defer writer.rollback();

    var ro = try h.quickTxn(1);
    defer ro.rollback();
    const got = (try ro.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("speculative", got);
    try testing.expect(!ro.canSkipRaftPropose());
    // Slow-path commit hits NotChainHead because writer is ahead of us.
    try testing.expectError(error.NotChainHead, ro.commit());
}

test "ReadOnly: scanPrefix with no predecessor overlap stays clean" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    {
        var seed = try h.quickTxn(1);
        try seed.put("a/1", "v1");
        try seed.put("a/2", "v2");
        try seed.commit();
        try h.manifest.flush();
    }

    var writer = try h.quickTxn(1);
    try writer.put("b/1", "out-of-prefix");

    var ro = try h.quickTxn(1);
    var cur = try ro.scanPrefix("a/");
    defer cur.deinit();
    var n: usize = 0;
    while (try cur.next()) : (n += 1) {}
    try testing.expectEqual(@as(usize, 2), n);
    try testing.expect(ro.canSkipRaftPropose());
    try ro.commit();
    try writer.commit();
}

test "ReadOnly: scanPrefix with predecessor overlap taints" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var writer = try h.quickTxn(1);
    try writer.put("a/1", "speculative");
    defer writer.rollback();

    var ro = try h.quickTxn(1);
    defer ro.rollback();
    var cur = try ro.scanPrefix("a/");
    defer cur.deinit();
    while (try cur.next()) {}
    try testing.expect(!ro.canSkipRaftPropose());
}

test "ReadOnly: speculation observed in a savepoint propagates to top-level" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var writer = try h.quickTxn(1);
    try writer.put("k", "speculative");
    defer writer.rollback();

    var ro = try h.quickTxn(1);
    defer ro.rollback();
    var sp = try ro.savepoint();
    const got = (try sp.get(testing.allocator, "k")).?;
    testing.allocator.free(got);
    sp.rollback();
    // Even though the savepoint rolled back, the top-level Txn
    // already observed speculative state and must not short-circuit.
    try testing.expect(!ro.canSkipRaftPropose());
}

test "ReadOnly: fast-path commit detaches from chain; tail rollback skips it" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t_writer = try h.quickTxn(1);
    try t_writer.put("k", "from-writer");

    var t_ro = try h.quickTxn(1); // read-only, in chain after writer
    // Don't read any predecessor state — stay clean.
    try testing.expect(t_ro.canSkipRaftPropose());
    try t_ro.commit(); // fast-path splice-out

    // Open another Txn after the fast-path commit; chain is now
    // {t_writer, t_after}. Rollback of t_writer must cascade to
    // t_after but not "back to" t_ro (it's already gone).
    var t_after = try h.quickTxn(1);
    try t_after.put("late", "x");

    // Rolling back the head cascades to t_after. If t_ro were still
    // tracked anywhere, freeing it again would double-free.
    t_writer.rollback();

    // After cascade, the chain is empty.
    var s = try h.manifest.acquire(1);
    defer s.release();
    try testing.expect((try s.get(testing.allocator, "k")) == null);
    try testing.expect((try s.get(testing.allocator, "late")) == null);
}

test "ReadOnly: canSkipRaftPropose returns false with an open savepoint" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    defer t.rollback();
    try testing.expect(t.canSkipRaftPropose());
    var sp = try t.savepoint();
    defer sp.rollback();
    // While sp is open, t's top-level commit would error
    // (SavepointStillOpen). canSkipRaftPropose reflects that.
    try testing.expect(!t.canSkipRaftPropose());
}

test "ReadOnly: write taints even with no speculative reads" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    defer t.rollback();
    try t.put("k", "v");
    try testing.expect(!t.canSkipRaftPropose());
}

test "Savepoint: commit merges into parent overlay" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    defer t.rollback();
    try t.put("a", "1");
    var sp = try t.savepoint();
    try sp.put("b", "2");
    try sp.commit();
    // After sp.commit(), b is in t.overlay.
    const got = (try t.get(testing.allocator, "b")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("2", got);
}

test "Savepoint: rollback drops only the savepoint's writes" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    defer t.rollback();
    try t.put("a", "1");
    var sp = try t.savepoint();
    try sp.put("b", "2");
    sp.rollback();
    // a still present, b gone.
    const ga = (try t.get(testing.allocator, "a")).?;
    defer testing.allocator.free(ga);
    try testing.expectEqualStrings("1", ga);
    try testing.expect((try t.get(testing.allocator, "b")) == null);
}

test "Savepoint: nested savepoints LIFO" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    defer t.rollback();
    var sp1 = try t.savepoint();
    try sp1.put("a", "1");
    var sp2 = try sp1.savepoint();
    try sp2.put("b", "2");
    try sp2.commit();      // b merges into sp1
    try sp1.commit();      // a, b merge into t

    const ga = (try t.get(testing.allocator, "a")).?;
    defer testing.allocator.free(ga);
    try testing.expectEqualStrings("1", ga);
    const gb = (try t.get(testing.allocator, "b")).?;
    defer testing.allocator.free(gb);
    try testing.expectEqualStrings("2", gb);
}

test "Savepoint: commit/rollback while inner savepoint open errors" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    defer t.rollback();
    var sp = try t.savepoint();
    try testing.expectError(error.SavepointStillOpen, t.commit());
    try testing.expectError(error.SavepointStillOpen, t.put("x", "y"));
    sp.rollback();
    try t.put("x", "y"); // works after closing the savepoint
}

test "durabilize: folds blessed stack into LMDB; in-flight txn stays" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t1 = try h.quickTxn(1);
    try t1.put("durable", "yes");
    try t1.commit(); // → main_overlay

    var t2 = try h.quickTxn(1);
    try t2.put("inflight", "maybe");

    try h.manifest.flush();    // drains main_overlay; t2 untouched

    // After commit, t2 still sees its own write.
    const got = (try t2.get(testing.allocator, "inflight")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("maybe", got);

    // A fresh Store sees the durable value, not t2's in-flight one.
    var s = try h.manifest.acquire(1);
    defer s.release();
    const dg = (try s.get(testing.allocator, "durable")).?;
    defer testing.allocator.free(dg);
    try testing.expectEqualStrings("yes", dg);
    try testing.expect((try s.get(testing.allocator, "inflight")) == null);

    t2.rollback();
}

test "durabilize: a read in the handoff window sees committed data, not null" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    // Commit "k" so it lives on the blessed stack, pending durabilize.
    var t = try h.quickTxn(1);
    try t.put("k", "committed");
    try t.commit();

    const Ctx = struct {
        manifest: *Manifest,
        saw_value: ?[64]u8 = null,
        saw_len: usize = 0,
        saw_null: bool = false,

        // Runs on the durabilize thread, parked after the per-tenant
        // fold prefix has been recorded and before the LMDB commit.
        // Phase 2c: the blessed Layer is still in the stack
        // (continuity is structural), so a fresh lease read must
        // still resolve the key.
        fn hook(opaque_ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(opaque_ctx));
            var lease = self.manifest.acquire(1) catch unreachable;
            defer lease.release();
            const v = lease.get(testing.allocator, "k") catch unreachable;
            if (v) |bytes| {
                defer testing.allocator.free(bytes);
                var buf: [64]u8 = undefined;
                @memcpy(buf[0..bytes.len], bytes);
                self.saw_value = buf;
                self.saw_len = bytes.len;
            } else {
                self.saw_null = true;
            }
        }
    };

    var ctx = Ctx{ .manifest = h.manifest };
    h.manifest.durabilize_window_hook = Ctx.hook;
    h.manifest.durabilize_window_hook_ctx = &ctx;
    defer {
        h.manifest.durabilize_window_hook = null;
        h.manifest.durabilize_window_hook_ctx = null;
    }

    try h.manifest.flush(); // durabilize; hook fires mid-handoff

    try testing.expect(!ctx.saw_null);
    try testing.expect(ctx.saw_value != null);
    try testing.expectEqualStrings("committed", ctx.saw_value.?[0..ctx.saw_len]);
}

test "ReadView: overlay, chain and LMDB all visible through the parked txn" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);

    var seed = try h.quickTxn(1);
    try seed.put("dur", "v0");
    try seed.commit(); // → main_overlay
    try h.manifest.flush(); // → LMDB

    var t = try h.quickTxn(1);
    try t.beginReadView();
    try t.put("spec", "s1"); // own overlay

    const a = (try t.get(testing.allocator, "spec")).?;
    defer testing.allocator.free(a);
    try testing.expectEqualStrings("s1", a);

    const b = (try t.get(testing.allocator, "dur")).?; // LMDB via parked txn
    defer testing.allocator.free(b);
    try testing.expectEqualStrings("v0", b);

    try testing.expect((try t.get(testing.allocator, "absent")) == null);

    t.endReadView();
    t.rollback();
}

test "ReadView: pinned within the view, read-latest after refreshReadView" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    // w opened first → chain head; t second → chain tail. quickTxn
    // releases the lease but the Txns live on (speculative-apply).
    var w = try h.quickTxn(1);
    var t = try h.quickTxn(1);

    try t.beginReadView();
    try testing.expect((try t.get(testing.allocator, "k")) == null);

    try w.put("k", "new");
    try w.commit(); // w is chain head → drains to main_overlay
    try h.manifest.flush(); // → LMDB k=new

    // The view's snapshot predates the commit: still null.
    try testing.expect((try t.get(testing.allocator, "k")) == null);

    try t.refreshReadView();
    const got = (try t.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("new", got);

    t.rollback(); // also auto-ends the read view
}

test "ReadView: error cases and idempotent teardown" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);

    var t = try h.quickTxn(1);
    try testing.expectError(error.NoReadView, t.refreshReadView());
    try t.beginReadView();
    try testing.expectError(error.ReadViewAlreadyOpen, t.beginReadView());
    t.endReadView();
    t.endReadView(); // idempotent
    try t.beginReadView(); // reopen ok
    t.rollback(); // auto-teardown
}

test "ReadView: a savepoint resolves to the top-level's view" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    var seed = try h.quickTxn(1);
    try seed.put("d", "x");
    try seed.commit();
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    try t.beginReadView();
    var sp = try t.savepoint();
    try testing.expectError(error.ReadViewAlreadyOpen, sp.beginReadView());

    const got = (try sp.get(testing.allocator, "d")).?; // via top-level view
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("x", got);

    sp.endReadView(); // tears down the top-level's view
    try testing.expectError(error.NoReadView, t.refreshReadView());

    sp.rollback();
    t.rollback();
}

test "ReadView: top-level commit tears the view down (read-only fast path)" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    try t.beginReadView();
    try testing.expect((try t.get(testing.allocator, "nope")) == null);
    try t.commit(); // read-only + speculation-free fast path; view must be aborted

    // A leaked/double-freed reader slot would surface here.
    var t2 = try h.quickTxn(1);
    try t2.beginReadView();
    try t2.refreshReadView();
    t2.endReadView();
    t2.rollback();
}

test "Txn.scanPrefix: merges chain + main + LMDB in order" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("a", "lmdb-a");
        try t.put("c", "lmdb-c");
        try t.commit();
    }
    try h.manifest.flush(); // a, c are in LMDB now

    var t1 = try h.quickTxn(1);
    defer t1.rollback();
    try t1.put("b", "t1-b");
    var t2 = try h.quickTxn(1);
    defer t2.rollback();
    try t2.put("d", "t2-d");
    try t2.put("a", "t2-a"); // override LMDB's a

    var cur = try t2.scanPrefix("");
    defer cur.deinit();
    var collected: [4]struct { k: []const u8, v: []const u8 } = undefined;
    var n: usize = 0;
    while (try cur.next()) : (n += 1) {
        collected[n] = .{ .k = cur.key(), .v = cur.value() };
    }
    try testing.expectEqual(@as(usize, 4), n);
    try testing.expectEqualStrings("a", collected[0].k);
    try testing.expectEqualStrings("t2-a", collected[0].v);
    try testing.expectEqualStrings("b", collected[1].k);
    try testing.expectEqualStrings("t1-b", collected[1].v);
    try testing.expectEqualStrings("c", collected[2].k);
    try testing.expectEqualStrings("lmdb-c", collected[2].v);
    try testing.expectEqualStrings("d", collected[3].k);
    try testing.expectEqualStrings("t2-d", collected[3].v);
}

test "Txn: delete tombstone shadows everything below" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "lmdb");
        try t.commit();
    }
    try h.manifest.flush();

    var t = try h.quickTxn(1);
    defer t.rollback();
    try testing.expect(try t.delete("k"));
    try testing.expect((try t.get(testing.allocator, "k")) == null);
}

test "durableRaftIdx: durabilize(idx) stamps; survives reopen" {
    var h = try Harness.init();
    defer h.deinit();
    try testing.expectEqual(@as(u64, 0), try h.manifest.durableRaftIdx());
    try h.manifest.durabilize(42);
    try testing.expectEqual(@as(u64, 42), try h.manifest.durableRaftIdx());
    try h.cycle();
    try testing.expectEqual(@as(u64, 42), try h.manifest.durableRaftIdx());
    // commit() preserves the watermark.
    try h.manifest.flush();
    try testing.expectEqual(@as(u64, 42), try h.manifest.durableRaftIdx());
}

test "poison blocks writes; reopen clears" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    h.manifest._testPoison();
    try testing.expect(h.manifest.isPoisoned());
    try testing.expectError(error.ManifestPoisoned, h.manifest.durabilize(0));
    try testing.expectError(error.ManifestPoisoned, h.manifest.createStore(2));
    try testing.expectError(error.ManifestPoisoned, h.quickTxn(1));

    try h.cycle();
    try testing.expect(!h.manifest.isPoisoned());
    try testing.expect(try h.manifest.hasStore(1));
}

// ── Phase 2e.C: Snapshot read-set capture ─────────────────────────────

test "Snapshot.capture: point read records (key, value, layer_id)" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try snap.beginCapture(testing.allocator);
    const got = (try snap.get(testing.allocator, 1, "k")).?;
    testing.allocator.free(got);

    var rs = try snap.takeCapture();
    defer rs.deinit();

    try testing.expectEqual(@as(usize, 1), rs.points.len);
    try testing.expectEqual(@as(u64, 1), rs.points[0].store_id);
    try testing.expectEqualStrings("k", rs.points[0].record.key);
    try testing.expectEqualStrings("v", rs.points[0].record.value.?);
    // Layer id was assigned by Txn.commit (the first sealed layer in
    // a fresh tenant gets id 0).
    try testing.expectEqual(@as(?u64, 0), rs.points[0].record.layer_id);
}

test "Snapshot.capture: tombstone observation records value=null, layer_id=Some" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        // First write the key durably, then tombstone it in a second
        // commit so the tombstone is in a blessed Layer and shadows
        // LMDB.
        var t = try h.quickTxn(1);
        try t.put("doomed", "still here");
        try t.commit();
        try h.manifest.flush();
        var t2 = try h.quickTxn(1);
        _ = try t2.delete("doomed");
        try t2.commit();
    }
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try snap.beginCapture(testing.allocator);
    const got = try snap.get(testing.allocator, 1, "doomed");
    try testing.expect(got == null);

    var rs = try snap.takeCapture();
    defer rs.deinit();

    try testing.expectEqual(@as(usize, 1), rs.points.len);
    try testing.expectEqualStrings("doomed", rs.points[0].record.key);
    try testing.expect(rs.points[0].record.value == null); // tombstone collapses to null
    try testing.expect(rs.points[0].record.layer_id != null); // provenance preserved
}

test "Snapshot.capture: absence records value=null, layer_id=null" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try snap.beginCapture(testing.allocator);
    const got = try snap.get(testing.allocator, 1, "absent");
    try testing.expect(got == null);

    var rs = try snap.takeCapture();
    defer rs.deinit();

    try testing.expectEqual(@as(usize, 1), rs.points.len);
    try testing.expect(rs.points[0].record.value == null);
    try testing.expect(rs.points[0].record.layer_id == null);
}

test "Snapshot.capture: LMDB hit records layer_id=null" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("durable", "yes");
        try t.commit();
    }
    try h.manifest.flush(); // fold so the value lives in LMDB
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try snap.beginCapture(testing.allocator);
    const got = (try snap.get(testing.allocator, 1, "durable")).?;
    testing.allocator.free(got);

    var rs = try snap.takeCapture();
    defer rs.deinit();

    try testing.expectEqual(@as(usize, 1), rs.points.len);
    try testing.expectEqualStrings("yes", rs.points[0].record.value.?);
    try testing.expect(rs.points[0].record.layer_id == null);
}

test "Snapshot.capture: beginCapture twice returns CaptureAlreadyOpen" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try snap.beginCapture(testing.allocator);
    try testing.expectError(error.CaptureAlreadyOpen, snap.beginCapture(testing.allocator));

    var rs = try snap.takeCapture(); // drain so deinit is clean
    rs.deinit();
}

test "Snapshot.capture: takeCapture without begin returns NoActiveCapture" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try testing.expectError(error.NoActiveCapture, snap.takeCapture());
}

test "Snapshot.capture: ReadSet outlives the Snapshot it was captured against" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    var rs: ReadSet = blk: {
        var snap = try h.manifest.openSnapshot();
        defer snap.close();
        try snap.beginCapture(testing.allocator);
        const got = (try snap.get(testing.allocator, 1, "k")).?;
        testing.allocator.free(got);
        break :blk try snap.takeCapture();
    };
    defer rs.deinit();
    // Snapshot is closed; ReadSet's owned bytes still valid.
    try testing.expectEqualStrings("k", rs.points[0].record.key);
    try testing.expectEqualStrings("v", rs.points[0].record.value.?);
}

test "Snapshot.capture: multiple gets accumulate into one ReadSet" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("a", "1");
        try t.put("b", "2");
        try t.commit();
    }
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try snap.beginCapture(testing.allocator);
    const va = (try snap.get(testing.allocator, 1, "a")).?;
    testing.allocator.free(va);
    const vb = (try snap.get(testing.allocator, 1, "b")).?;
    testing.allocator.free(vb);
    const vmissing = try snap.get(testing.allocator, 1, "c");
    try testing.expect(vmissing == null);

    var rs = try snap.takeCapture();
    defer rs.deinit();
    try testing.expectEqual(@as(usize, 3), rs.points.len);
    try testing.expectEqualStrings("a", rs.points[0].record.key);
    try testing.expectEqualStrings("b", rs.points[1].record.key);
    try testing.expectEqualStrings("c", rs.points[2].record.key);
    try testing.expect(rs.points[2].record.value == null);
}

test "Snapshot.capture: scanPrefix records the full sorted result set" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("user/alice", "1");
        try t.put("user/bob", "2");
        try t.put("user/carol", "3");
        try t.put("other/x", "ignored");
        try t.commit();
    }
    try h.manifest.flush(); // mix overlay + LMDB
    {
        var t = try h.quickTxn(1);
        try t.put("user/dave", "4"); // stays on the blessed stack
        try t.commit();
    }
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try snap.beginCapture(testing.allocator);
    var cur = try snap.scanPrefix(1, "user/");
    defer cur.deinit();
    // Iterate to ensure the cursor still works post-drain.
    var iterated_count: usize = 0;
    while (try cur.next()) iterated_count += 1;
    try testing.expectEqual(@as(usize, 4), iterated_count);

    var rs = try snap.takeCapture();
    defer rs.deinit();

    try testing.expectEqual(@as(usize, 1), rs.scans.len);
    const scan = rs.scans[0];
    try testing.expectEqual(@as(u64, 1), scan.store_id);
    try testing.expectEqualStrings("user/", scan.prefix);
    try testing.expectEqual(@as(usize, 4), scan.entries.len);
    // Sorted ascending; mixes LMDB-side (alice, bob, carol) + blessed
    // (dave).
    try testing.expectEqualStrings("user/alice", scan.entries[0].key);
    try testing.expectEqualStrings("1", scan.entries[0].value.?);
    try testing.expectEqualStrings("user/bob", scan.entries[1].key);
    try testing.expectEqualStrings("user/carol", scan.entries[2].key);
    try testing.expectEqualStrings("user/dave", scan.entries[3].key);
    try testing.expectEqualStrings("4", scan.entries[3].value.?);
}

test "Snapshot.capture: empty scanPrefix records prefix + empty entries" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();
    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    try snap.beginCapture(testing.allocator);
    var cur = try snap.scanPrefix(1, "absent/");
    defer cur.deinit();
    try testing.expect(!(try cur.next()));

    var rs = try snap.takeCapture();
    defer rs.deinit();
    try testing.expectEqual(@as(usize, 1), rs.scans.len);
    try testing.expectEqualStrings("absent/", rs.scans[0].prefix);
    try testing.expectEqual(@as(usize, 0), rs.scans[0].entries.len);
}

test "Snapshot.capture: close-with-active-capture frees the buffer" {
    // No leak under the testing allocator if Snapshot.close drops
    // the capture state cleanly.
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    var snap = try h.manifest.openSnapshot();
    try snap.beginCapture(testing.allocator);
    const got = (try snap.get(testing.allocator, 1, "k")).?;
    testing.allocator.free(got);
    // No takeCapture — close has to free the buffer's contents.
    snap.close();
}

test "Snapshot: sees blessed stack + LMDB; not in-flight Txn" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("durable", "yes");
        try t.commit();
    }
    try h.manifest.flush();

    // Now a committed-but-not-durabilized write:
    {
        var t = try h.quickTxn(1);
        try t.put("commitnotdurable", "yes");
        try t.commit();
    }
    // And an open Txn:
    var inflight = try h.quickTxn(1);
    defer inflight.rollback();
    try inflight.put("inflight", "no");

    var snap = try h.manifest.openSnapshot();
    defer snap.close();

    const a = (try snap.get(testing.allocator, 1, "durable")).?;
    defer testing.allocator.free(a);
    try testing.expectEqualStrings("yes", a);
    const b = (try snap.get(testing.allocator, 1, "commitnotdurable")).?;
    defer testing.allocator.free(b);
    try testing.expectEqualStrings("yes", b);
    try testing.expect((try snap.get(testing.allocator, 1, "inflight")) == null);
}

// ── Phase 2e.D: Manifest.serializeBlessed / installCheckpoint ─────────

test "Checkpoint: empty blessed stack serializes to a valid layer_count=0 blob" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    var cp = try h.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();
    try testing.expectEqual(@as(usize, 0), cp.layer_hashes.len);
    // Header is still present + valid trailer.
    try testing.expect(cp.blob.len >= 25 + 32);
    try testing.expectEqual(CHECKPOINT_BLOB_MAGIC, std.mem.readInt(u32, cp.blob[0..4], .little));
}

test "Checkpoint: single-layer round trip across a fresh manifest reproduces reads" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    {
        var t = try src.quickTxn(1);
        try t.put("k", "v");
        try t.put("k2", "v2");
        try t.commit();
    }

    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();
    try testing.expectEqual(@as(usize, 1), cp.layer_hashes.len);

    // Install into a fresh manifest. Need to createStore first so
    // the dbi exists when reads route to LMDB later.
    var dst = try Harness.init();
    defer dst.deinit();
    try dst.manifest.createStore(1);
    try dst.manifest.flush();
    try dst.manifest.installCheckpoint(1, cp.blob);

    // Reads see the restored data via the blessed stack.
    var lease = try dst.manifest.acquire(1);
    defer lease.release();
    const a = (try lease.get(testing.allocator, "k")).?;
    defer testing.allocator.free(a);
    try testing.expectEqualStrings("v", a);
    const b = (try lease.get(testing.allocator, "k2")).?;
    defer testing.allocator.free(b);
    try testing.expectEqualStrings("v2", b);
}

test "Checkpoint: multi-layer stack survives serialize+install with id ordering" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    // Three separate commits → three blessed Layers.
    {
        var t = try src.quickTxn(1);
        try t.put("a", "1");
        try t.commit();
    }
    {
        var t = try src.quickTxn(1);
        try t.put("b", "2");
        try t.commit();
    }
    {
        var t = try src.quickTxn(1);
        try t.put("c", "3");
        try t.commit();
    }
    const src_ts = src.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 3), src_ts.blessed.items.len);

    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();
    try testing.expectEqual(@as(usize, 3), cp.layer_hashes.len);

    var dst = try Harness.init();
    defer dst.deinit();
    try dst.manifest.createStore(1);
    try dst.manifest.flush();
    try dst.manifest.installCheckpoint(1, cp.blob);

    const dst_ts = dst.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 3), dst_ts.blessed.items.len);
    // Ids preserved through install.
    try testing.expectEqual(src_ts.blessed.items[0].id, dst_ts.blessed.items[0].id);
    try testing.expectEqual(src_ts.blessed.items[1].id, dst_ts.blessed.items[1].id);
    try testing.expectEqual(src_ts.blessed.items[2].id, dst_ts.blessed.items[2].id);
    // next_layer_id advanced past max installed id.
    try testing.expect(dst_ts.next_layer_id > dst_ts.blessed.items[2].id);
}

test "Checkpoint: per-layer hashes returned match Layer.hash()" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    {
        var t = try src.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();

    const ts = src.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 1), cp.layer_hashes.len);
    try testing.expectEqualSlices(u8, &cp.layer_hashes[0], &ts.blessed.items[0].hash());
}

test "Checkpoint: after install, durabilize folds restored layers into LMDB" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    {
        var t = try src.quickTxn(1);
        try t.put("restored", "yes");
        try t.commit();
    }
    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();

    var dst = try Harness.init();
    defer dst.deinit();
    try dst.manifest.createStore(1);
    try dst.manifest.flush();
    try dst.manifest.installCheckpoint(1, cp.blob);

    // Fold; now the data lives in LMDB and the blessed stack is empty.
    try dst.manifest.flush();
    const ts = dst.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 0), ts.blessed.items.len);

    var lease = try dst.manifest.acquire(1);
    defer lease.release();
    const got = (try lease.get(testing.allocator, "restored")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("yes", got);
}

test "Checkpoint: install into a non-empty tenant returns CheckpointTargetNotEmpty" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    {
        var t = try src.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();

    var dst = try Harness.init();
    defer dst.deinit();
    try dst.manifest.createStore(1);
    {
        var t = try dst.quickTxn(1);
        try t.put("preexisting", "data");
        try t.commit();
    }
    try testing.expectError(error.CheckpointTargetNotEmpty, dst.manifest.installCheckpoint(1, cp.blob));
}

test "installCheckpoint: rejects truncated blob" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    try src.manifest.flush();
    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();

    var dst = try Harness.init();
    defer dst.deinit();
    try dst.manifest.createStore(1);
    try dst.manifest.flush();
    try testing.expectError(error.CheckpointBlobTruncated, dst.manifest.installCheckpoint(1, cp.blob[0 .. cp.blob.len - 1]));
}

test "installCheckpoint: rejects wrong magic" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    try src.manifest.flush();
    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();
    const tampered = try testing.allocator.dupe(u8, cp.blob);
    defer testing.allocator.free(tampered);
    tampered[0] ^= 0xFF;

    var dst = try Harness.init();
    defer dst.deinit();
    try dst.manifest.createStore(1);
    try dst.manifest.flush();
    try testing.expectError(error.CheckpointBlobBadMagic, dst.manifest.installCheckpoint(1, tampered));
}

test "installCheckpoint: rejects bit-flipped layer payload via outer trailer" {
    // The outer checkpoint trailer covers the inner layer blobs, so
    // a bit flip in a layer blob is caught at the checkpoint level
    // before we even start parsing the layer.
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    {
        var t = try src.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();
    const tampered = try testing.allocator.dupe(u8, cp.blob);
    defer testing.allocator.free(tampered);
    // Flip a byte well inside the layer payload (skip past the size
    // table — header(25) + size_table(8) + layer header etc).
    tampered[60] ^= 0xFF;

    var dst = try Harness.init();
    defer dst.deinit();
    try dst.manifest.createStore(1);
    try dst.manifest.flush();
    try testing.expectError(error.CheckpointBlobCorrupt, dst.manifest.installCheckpoint(1, tampered));
}

test "Checkpoint: empty stack blob → empty stack install (no-op restore)" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(1);
    try src.manifest.flush();
    var cp = try src.manifest.serializeBlessed(1, testing.allocator);
    defer cp.deinit();

    var dst = try Harness.init();
    defer dst.deinit();
    try dst.manifest.createStore(1);
    try dst.manifest.flush();
    try dst.manifest.installCheckpoint(1, cp.blob);
    const ts = dst.manifest.tenants.get(1).?;
    try testing.expectEqual(@as(usize, 0), ts.blessed.items.len);
}

test "dumpSnapshot / loadSnapshot round-trip" {
    var src = try Harness.init();
    defer src.deinit();
    try src.manifest.createStore(10);
    {
        var t = try src.quickTxn(10);
        try t.put("a", "1");
        try t.put("b", "2");
        try t.commit();
    }
    try src.manifest.durabilize(99);

    var snap = try src.manifest.openSnapshot();
    defer snap.close();

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(testing.allocator);
    var writer_state = buf.writer(testing.allocator);
    try dumpSnapshot(&snap, &writer_state);

    var dst = try Harness.init();
    defer dst.deinit();
    var reader_state = std.io.fixedBufferStream(buf.items);
    const last = try loadSnapshot(dst.manifest, reader_state.reader());
    try testing.expectEqual(@as(u64, 99), last);
    try dst.manifest.durabilize(last);
    try testing.expectEqual(@as(u64, 99), try dst.manifest.durableRaftIdx());

    var s = try dst.manifest.acquire(10);
    defer s.release();
    const ga = (try s.get(testing.allocator, "a")).?;
    defer testing.allocator.free(ga);
    try testing.expectEqualStrings("1", ga);
}

test "openSnapshotGroup: every snapshot sees the identical coherent moment" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.createStore(2);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v1");
        try t.commit();
    }
    {
        var t = try h.quickTxn(2);
        try t.put("k", "v2");
        try t.commit();
    }

    const group = try h.manifest.openSnapshotGroup(testing.allocator, 4);
    defer testing.allocator.free(group);
    defer {
        for (group) |*s| s.close();
    }

    // All 4 snapshots observe the same committed state, both tenants.
    for (group) |*s| {
        const a = (try s.get(testing.allocator, 1, "k")).?;
        defer testing.allocator.free(a);
        try testing.expectEqualStrings("v1", a);
        const b = (try s.get(testing.allocator, 2, "k")).?;
        defer testing.allocator.free(b);
        try testing.expectEqualStrings("v2", b);
    }
}

test "openSnapshotGroup: frozen at open; snapshots close independently in any order" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "before");
        try t.commit();
    }

    const group = try h.manifest.openSnapshotGroup(testing.allocator, 3);
    defer testing.allocator.free(group);

    // A commit AFTER the group opened must not leak into it.
    {
        var t = try h.quickTxn(1);
        try t.put("k", "after");
        try t.commit();
    }

    // Close in a deliberately non-sequential order; each snapshot
    // stays readable until its own close (independent read txn +
    // independent Layer refs — closing one must not disturb a peer).
    const order = [_]usize{ 1, 0, 2 };
    for (order) |idx| {
        const v = (try group[idx].get(testing.allocator, 1, "k")).?;
        defer testing.allocator.free(v);
        try testing.expectEqualStrings("before", v); // frozen at open
        group[idx].close();
    }
}

test "openSnapshotGroup: n=0 yields an empty slice; n=1 reads like openSnapshot" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }

    const empty = try h.manifest.openSnapshotGroup(testing.allocator, 0);
    defer testing.allocator.free(empty);
    try testing.expectEqual(@as(usize, 0), empty.len);

    const one = try h.manifest.openSnapshotGroup(testing.allocator, 1);
    defer testing.allocator.free(one);
    defer one[0].close();
    const v = (try one[0].get(testing.allocator, 1, "k")).?;
    defer testing.allocator.free(v);
    try testing.expectEqualStrings("v", v);
}

test "dropStore: while txns open, drops everything cleanly" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush();

    // Open a txn, then drop the store. The txn's memory is freed.
    _ = try h.quickTxn(1);
    // Don't keep a handle past dropStore — that's the "explicit
    // drop-from-under-you" caveat.
    _ = try h.manifest.dropStore(1);
    try h.manifest.flush();
    try testing.expect(!try h.manifest.hasStore(1));
}

test "Property: random workload + simulated crash recovers durable prefix" {
    const runs: u64 = 30;
    var seed: u64 = 1;
    while (seed <= runs) : (seed += 1) {
        propRunOne(seed) catch |err| {
            std.debug.print("\n*** property test failed at seed {} : {} ***\n", .{ seed, err });
            return err;
        };
    }
}

const PROP_NUM_STORES: usize = 4;
const PROP_NUM_KEYS: usize = 10;

const PropModel = struct {
    store_exists: [PROP_NUM_STORES]bool = @splat(false),
    key_present: [PROP_NUM_STORES][PROP_NUM_KEYS]bool = @splat(@splat(false)),
    values: [PROP_NUM_STORES][PROP_NUM_KEYS]u8 = @splat(@splat(0)),
};

fn keyBuf(buf: *[3]u8, i: usize) []const u8 {
    buf[0] = 'k';
    buf[1] = '0' + @as(u8, @intCast(i / 10));
    buf[2] = '0' + @as(u8, @intCast(i % 10));
    return buf[0..3];
}

fn verifyAgainstModel(manifest: *Manifest, model: *const PropModel) !void {
    for (0..PROP_NUM_STORES) |sid_usize| {
        const sid: u64 = @intCast(sid_usize);
        const exists = try manifest.hasStore(sid);
        if (exists != model.store_exists[sid_usize]) return error.StoreExistenceMismatch;
        if (!exists) continue;
        var s = try manifest.acquire(sid);
        defer s.release();
        for (0..PROP_NUM_KEYS) |kid| {
            var kb: [3]u8 = undefined;
            const k = keyBuf(&kb, kid);
            const got_opt = try s.get(testing.allocator, k);
            defer if (got_opt) |g| testing.allocator.free(g);
            const expected_present = model.key_present[sid_usize][kid];
            if (expected_present and got_opt == null) return error.KeyMissing;
            if (!expected_present and got_opt != null) return error.KeyUnexpected;
            if (expected_present) {
                if (got_opt.?.len != 1) return error.ValueLenMismatch;
                if (got_opt.?[0] != model.values[sid_usize][kid]) return error.ValueMismatch;
            }
        }
    }
}

fn propRunOne(seed: u64) !void {
    var rng_state = std.Random.DefaultPrng.init(seed);
    const rng = rng_state.random();
    var h = try Harness.init();
    defer h.deinit();

    var model: PropModel = .{};
    var durable_model: PropModel = .{};
    const op_count: u32 = rng.intRangeAtMost(u32, 30, 80);
    const crash_at: u32 = rng.intRangeLessThan(u32, 0, op_count);

    var i: u32 = 0;
    while (i < op_count) : (i += 1) {
        if (i == crash_at) {
            try h.cycle();
            try verifyAgainstModel(h.manifest, &durable_model);
            return;
        }
        const choice = rng.intRangeLessThan(u32, 0, 100);
        if (choice < 55) {
            const sid_usize = rng.intRangeLessThan(usize, 0, PROP_NUM_STORES);
            if (!model.store_exists[sid_usize]) continue;
            const kid = rng.intRangeLessThan(usize, 0, PROP_NUM_KEYS);
            const v = rng.int(u8);
            var t = try h.quickTxn(@intCast(sid_usize));
            var kb: [3]u8 = undefined;
            var vb: [1]u8 = .{v};
            try t.put(keyBuf(&kb, kid), vb[0..1]);
            try t.commit();
            model.key_present[sid_usize][kid] = true;
            model.values[sid_usize][kid] = v;
        } else if (choice < 70) {
            const sid_usize = rng.intRangeLessThan(usize, 0, PROP_NUM_STORES);
            if (!model.store_exists[sid_usize]) continue;
            const kid = rng.intRangeLessThan(usize, 0, PROP_NUM_KEYS);
            var t = try h.quickTxn(@intCast(sid_usize));
            var kb: [3]u8 = undefined;
            const existed = try t.delete(keyBuf(&kb, kid));
            try t.commit();
            if (existed != model.key_present[sid_usize][kid]) return error.DeleteMismatch;
            model.key_present[sid_usize][kid] = false;
        } else if (choice < 82) {
            const sid_usize = rng.intRangeLessThan(usize, 0, PROP_NUM_STORES);
            if (model.store_exists[sid_usize]) continue;
            try h.manifest.createStore(@intCast(sid_usize));
            model.store_exists[sid_usize] = true;
        } else if (choice < 87) {
            const sid_usize = rng.intRangeLessThan(usize, 0, PROP_NUM_STORES);
            if (!model.store_exists[sid_usize]) continue;
            const dropped = try h.manifest.dropStore(@intCast(sid_usize));
            if (!dropped) return error.DropReturnedFalse;
            model.store_exists[sid_usize] = false;
            for (0..PROP_NUM_KEYS) |k| model.key_present[sid_usize][k] = false;
        } else {
            try h.manifest.flush();
            durable_model = model;
        }
    }
}

// ───────────────────────────────────────────────────────────────────────────
// Recovery contract: what survives a crash is exactly what the last
// successful durabilize wrote. h.cycle() simulates a crash by tearing down
// the in-memory manifest and reopening the same LMDB file.
// ───────────────────────────────────────────────────────────────────────────

test "Recovery: committed-but-not-flushed write is lost on crash" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.flush(); // store is durable; no keys yet

    {
        var t = try h.quickTxn(1);
        try t.put("k", "v"); // committed → main_overlay; NOT yet durable
        try t.commit();
    }

    try h.cycle();

    try testing.expect(try h.manifest.hasStore(1));
    var s = try h.manifest.acquire(1);
    defer s.release();
    try testing.expect((try s.get(testing.allocator, "k")) == null);
}

test "Recovery: in-flight Txn writes are lost on crash; earlier durable writes survive" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("durable", "yes");
        try t.commit();
    }
    try h.manifest.flush(); // "durable" is now in LMDB

    // Open a Txn that never commits or rolls back before the crash.
    var inflight = try h.quickTxn(1);
    try inflight.put("inflight", "no");

    try h.cycle(); // deinit tears down the open Txn; nothing reached LMDB

    var s = try h.manifest.acquire(1);
    defer s.release();
    const a = (try s.get(testing.allocator, "durable")).?;
    defer testing.allocator.free(a);
    try testing.expectEqualStrings("yes", a);
    try testing.expect((try s.get(testing.allocator, "inflight")) == null);
}

test "Recovery: createStore without flush does not survive crash" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(42);
    try testing.expect(try h.manifest.hasStore(42)); // pending; visible in-memory

    try h.cycle();

    try testing.expect(!try h.manifest.hasStore(42));
}

test "Recovery: dropStore without flush does not survive crash; store comes back with data" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    try h.manifest.flush(); // store + key durable

    _ = try h.manifest.dropStore(1); // pending drop, not flushed
    try testing.expect(!try h.manifest.hasStore(1));

    try h.cycle();

    try testing.expect(try h.manifest.hasStore(1));
    var s = try h.manifest.acquire(1);
    defer s.release();
    const got = (try s.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("v", got);
}

test "Recovery: flushed dropStore removes the tenant on reopen" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(7);
    {
        var t = try h.quickTxn(7);
        try t.put("k", "v");
        try t.commit();
    }
    try h.manifest.flush();
    _ = try h.manifest.dropStore(7);
    try h.manifest.flush(); // drop is now durable

    try h.cycle();

    try testing.expect(!try h.manifest.hasStore(7));
}

test "Recovery: flushed delete tombstone survives crash" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    try h.manifest.flush(); // k=v durable

    {
        var t = try h.quickTxn(1);
        try testing.expect(try t.delete("k"));
        try t.commit();
    }
    try h.manifest.flush(); // tombstone durable

    try h.cycle();

    var s = try h.manifest.acquire(1);
    defer s.release();
    try testing.expect((try s.get(testing.allocator, "k")) == null);
}

test "Recovery: durabilize across multiple tenants is atomic on reopen" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.createStore(2);
    try h.manifest.createStore(3);
    inline for (.{ .{ 1, "1-a" }, .{ 2, "2-a" }, .{ 3, "3-a" } }) |c| {
        var t = try h.quickTxn(c[0]);
        try t.put("a", c[1]);
        try t.commit();
    }
    try h.manifest.durabilize(100); // one atomic LMDB commit

    try h.cycle();

    try testing.expectEqual(@as(u64, 100), try h.manifest.durableRaftIdx());
    inline for (.{ .{ 1, "1-a" }, .{ 2, "2-a" }, .{ 3, "3-a" } }) |c| {
        try testing.expect(try h.manifest.hasStore(c[0]));
        var s = try h.manifest.acquire(c[0]);
        defer s.release();
        const got = (try s.get(testing.allocator, "a")).?;
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(c[1], got);
    }
}

test "Recovery: successive durabilizes — last state wins after reopen" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v1");
        try t.commit();
    }
    try h.manifest.durabilize(10);

    {
        var t = try h.quickTxn(1);
        try t.put("k", "v2");
        try t.commit();
    }
    try h.manifest.durabilize(20);

    try h.cycle();

    try testing.expectEqual(@as(u64, 20), try h.manifest.durableRaftIdx());
    var s = try h.manifest.acquire(1);
    defer s.release();
    const got = (try s.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("v2", got);
}

test "Recovery: flush() persists data without touching the watermark" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);
    try h.manifest.durabilize(50); // watermark=50

    {
        var t = try h.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    try h.manifest.flush(); // data durable; watermark unchanged

    try h.cycle();

    try testing.expectEqual(@as(u64, 50), try h.manifest.durableRaftIdx());
    var s = try h.manifest.acquire(1);
    defer s.release();
    const got = (try s.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("v", got);
}

test "Recovery: only committed Txns durabilize; rolled-back siblings don't" {
    var h = try Harness.init();
    defer h.deinit();
    try h.manifest.createStore(1);

    var t1 = try h.quickTxn(1);
    try t1.put("a", "1");
    var t2 = try h.quickTxn(1);
    try t2.put("b", "2");
    t2.rollback(); // drops t2
    try t1.commit(); // t1 → main_overlay
    try h.manifest.flush();

    try h.cycle();

    var s = try h.manifest.acquire(1);
    defer s.release();
    const ga = (try s.get(testing.allocator, "a")).?;
    defer testing.allocator.free(ga);
    try testing.expectEqualStrings("1", ga);
    try testing.expect((try s.get(testing.allocator, "b")) == null);
}

test "Recovery: snapshot install becomes durable through durabilize + reopen" {
    // Build the source state and serialize a snapshot, then tear src down
    // entirely so dst doesn't share an open LMDB env with anything else.
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(testing.allocator);
    {
        var src = try Harness.init();
        defer src.deinit();
        try src.manifest.createStore(5);
        {
            var t = try src.quickTxn(5);
            try t.put("k", "v");
            try t.commit();
        }
        try src.manifest.durabilize(77);

        var snap = try src.manifest.openSnapshot();
        defer snap.close();
        var w = buf.writer(testing.allocator);
        try dumpSnapshot(&snap, &w);
    }

    var dst = try Harness.init();
    defer dst.deinit();
    var stream = std.io.fixedBufferStream(buf.items);
    const last = try loadSnapshot(dst.manifest, stream.reader());
    try dst.manifest.durabilize(last);

    try dst.cycle();

    try testing.expectEqual(@as(u64, 77), try dst.manifest.durableRaftIdx());
    try testing.expect(try dst.manifest.hasStore(5));
    var s = try dst.manifest.acquire(5);
    defer s.release();
    const got = (try s.get(testing.allocator, "k")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("v", got);
}

test "Metrics: counters and gauges reflect hot-path activity" {
    var h = try Harness.init();
    defer h.deinit();

    // Baseline: nothing happened yet.
    {
        const m = h.manifest.metricsSnapshot();
        try testing.expectEqual(@as(u64, 0), m.create_store_total);
        try testing.expectEqual(@as(u64, 0), m.acquire_total);
        try testing.expectEqual(@as(u64, 0), m.put_total);
        try testing.expectEqual(@as(u64, 0), m.txn_commit_total);
        try testing.expectEqual(@as(u64, 0), m.durabilize_total);
        try testing.expectEqual(@as(i64, 0), m.active_leases);
        try testing.expectEqual(@as(i64, 0), m.active_snapshots);
    }

    try h.manifest.createStore(1);
    try h.manifest.createStore(2);
    try h.manifest.flush(); // counts as one durabilize

    // Two stores created, one durabilize, no leases yet.
    {
        const m = h.manifest.metricsSnapshot();
        try testing.expectEqual(@as(u64, 2), m.create_store_total);
        try testing.expectEqual(@as(u64, 1), m.durabilize_total);
        try testing.expectEqual(@as(u64, 0), m.durabilize_failed_total);
    }

    {
        var lease = try h.manifest.acquire(1);
        defer lease.release();

        // active_leases gauge tracks the held lease.
        try testing.expectEqual(@as(i64, 1), h.manifest.metricsSnapshot().active_leases);

        var t = try lease.beginTxn();
        try t.put("k", "abc");
        _ = try t.delete("nonexistent");
        try t.commit();
    }

    // After release: active_leases back to 0; counters reflect ops.
    {
        const m = h.manifest.metricsSnapshot();
        try testing.expectEqual(@as(u64, 1), m.acquire_total);
        try testing.expectEqual(@as(u64, 1), m.put_total);
        try testing.expectEqual(@as(u64, 1), m.delete_total);
        try testing.expectEqual(@as(u64, 1), m.txn_commit_total);
        // "k"=1 byte + "abc"=3 bytes = 4 bytes counted
        try testing.expectEqual(@as(u64, 4), m.bytes_put_total);
        try testing.expectEqual(@as(i64, 0), m.active_leases);
    }

    // Rollback path + savepoint counters.
    {
        var lease = try h.manifest.acquire(1);
        defer lease.release();
        var t = try lease.beginTxn();
        var sp = try t.savepoint();
        try sp.put("x", "y");
        sp.rollback();
        t.rollback();
    }
    {
        const m = h.manifest.metricsSnapshot();
        try testing.expectEqual(@as(u64, 1), m.txn_rollback_total);
        try testing.expectEqual(@as(u64, 1), m.savepoint_rollback_total);
    }

    // Snapshot open + close updates gauge.
    {
        var snap = try h.manifest.openSnapshot();
        try testing.expectEqual(@as(i64, 1), h.manifest.metricsSnapshot().active_snapshots);
        snap.close();
        try testing.expectEqual(@as(i64, 0), h.manifest.metricsSnapshot().active_snapshots);
    }
    try testing.expectEqual(@as(u64, 1), h.manifest.metricsSnapshot().snapshot_open_total);

    // Poison increments its counter.
    h.manifest._testPoison();
    try testing.expectEqual(@as(u64, 1), h.manifest.metricsSnapshot().poison_total);
}

test "Metrics: duration histograms record durabilize and snapshot timing" {
    var h = try Harness.init();
    defer h.deinit();

    try h.manifest.createStore(1);
    {
        var t = try h.quickTxn(1);
        try t.put("k", "v");
        try t.commit();
    }
    // One real durabilize + one openSnapshot/close pair.
    try h.manifest.durabilize(7);
    var snap = try h.manifest.openSnapshot();
    snap.close();

    const m = h.manifest.metricsSnapshot();

    // Durabilize histogram: one observation, bounded by +Inf, sum > 0.
    try testing.expectEqual(@as(u64, 1), m.durabilize_duration.count);
    try testing.expect(m.durabilize_duration.sum_nanos > 0);
    // The +Inf bucket (cumulative) sees every observation.
    try testing.expectEqual(
        @as(u64, 1),
        m.durabilize_duration.buckets[Histogram.bucket_count - 1],
    );
    // Cumulative: each bucket count is >= the previous.
    var i: usize = 1;
    while (i < Histogram.bucket_count) : (i += 1) {
        try testing.expect(m.durabilize_duration.buckets[i] >= m.durabilize_duration.buckets[i - 1]);
    }

    // Snapshot-open histogram: same shape.
    try testing.expectEqual(@as(u64, 1), m.snapshot_open_duration.count);
    try testing.expect(m.snapshot_open_duration.sum_nanos > 0);
    try testing.expectEqual(
        @as(u64, 1),
        m.snapshot_open_duration.buckets[Histogram.bucket_count - 1],
    );
}

test "Histogram.observe puts values in the right bucket" {
    var hist: Histogram = .{};
    // Force a known set of observations: one in each boundary range.
    hist.observe(1_000_000); //   1 ms → bucket 0 (≤ 5ms)
    hist.observe(7_000_000); //   7 ms → bucket 1 (≤ 10ms)
    hist.observe(20_000_000); //  20 ms → bucket 2 (≤ 25ms)
    hist.observe(20_000_000_000); // 20 s → +Inf bucket

    const snap = hist.snapshot();
    // Cumulative: ≤5ms = 1, ≤10ms = 2, ≤25ms = 3, all the way through
    // and the +Inf bucket picks up the 20s one for a total of 4.
    try testing.expectEqual(@as(u64, 1), snap.buckets[0]);
    try testing.expectEqual(@as(u64, 2), snap.buckets[1]);
    try testing.expectEqual(@as(u64, 3), snap.buckets[2]);
    try testing.expectEqual(@as(u64, 3), snap.buckets[Histogram.bucket_count - 2]); // last finite bound
    try testing.expectEqual(@as(u64, 4), snap.buckets[Histogram.bucket_count - 1]); // +Inf
    try testing.expectEqual(@as(u64, 4), snap.count);
    try testing.expectEqual(
        @as(u64, 1_000_000 + 7_000_000 + 20_000_000 + 20_000_000_000),
        snap.sum_nanos,
    );
}

// ───────────────────────────────────────────────────────────────────────────
// Failure injection: trigger a real LMDB error mid-durabilize (MapFull,
// from a deliberately tiny mmap), verify poison fires and recovery works.
// This exercises the `errdefer self.poison()` path with an actual LMDB
// error rather than _testPoison's fake one.
// ───────────────────────────────────────────────────────────────────────────

test "Failure: durabilize MapFull poisons manifest; reopen recovers durable prefix" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = try tmp.dir.realpath(".", &dir_buf);
    const tmp_path = try std.fmt.allocPrint(testing.allocator, "{s}/fail.mdb", .{dir_path});
    defer testing.allocator.free(tmp_path);
    const path = try testing.allocator.dupeZ(u8, tmp_path);
    defer testing.allocator.free(path);

    // 256 KiB map. Big enough for the durable anchor below, too small
    // to swallow ~200 KiB of additional 1 KiB values plus B-tree
    // overhead — so the second durabilize commits will be rejected
    // with MapFull.
    const tiny_map: usize = 256 * 1024;

    var mf: Manifest = undefined;
    try mf.init(testing.allocator, path, .{ .max_map_size = tiny_map, .max_stores = 16 });
    var deinit_owed = true;
    defer if (deinit_owed) mf.deinit();

    try mf.createStore(1);

    // Land an anchor in durable storage at raft_idx = 10.
    {
        var lease = try mf.acquire(1);
        defer lease.release();
        var t = try lease.beginTxn();
        try t.put("anchor", "durable");
        try t.commit();
    }
    try mf.durabilize(10);
    try testing.expectEqual(@as(u64, 10), try mf.durableRaftIdx());

    // Now stuff main_overlay with more bytes than the LMDB map can fit.
    {
        var lease = try mf.acquire(1);
        defer lease.release();
        var t = try lease.beginTxn();
        const big_val = [_]u8{0xAB} ** 1024;
        var key_buf: [16]u8 = undefined;
        var i: u32 = 0;
        while (i < 400) : (i += 1) {
            const key = try std.fmt.bufPrint(&key_buf, "k{d:0>14}", .{i});
            try t.put(key, &big_val);
        }
        try t.commit();
    }

    // durabilize fails. Don't be picky about the exact error code —
    // just confirm it errored, poisoned the manifest, and incremented
    // the failure counter.
    const result = mf.durabilize(20);
    try testing.expect(std.meta.isError(result));
    try testing.expect(mf.isPoisoned());
    try testing.expectEqual(@as(u64, 1), mf.metricsSnapshot().durabilize_failed_total);

    // Every mutating API call now returns ManifestPoisoned.
    try testing.expectError(error.ManifestPoisoned, mf.createStore(2));
    try testing.expectError(error.ManifestPoisoned, mf.durabilize(30));
    try testing.expectError(error.ManifestPoisoned, mf.acquire(1));

    // Reopen recovers to the last successful durabilize. The 400-key
    // burst is gone (it was in main_overlay, never reached LMDB); the
    // anchor is intact; raft_idx is still 10, not 20.
    mf.deinit();
    deinit_owed = false;
    try mf.init(testing.allocator, path, .{ .max_map_size = tiny_map, .max_stores = 16 });
    deinit_owed = true;

    try testing.expect(!mf.isPoisoned());
    try testing.expectEqual(@as(u64, 10), try mf.durableRaftIdx());

    var lease = try mf.acquire(1);
    defer lease.release();
    const got = (try lease.get(testing.allocator, "anchor")).?;
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("durable", got);

    // None of the post-anchor keys made it.
    try testing.expect((try lease.get(testing.allocator, "k00000000000000")) == null);
}

// ───────────────────────────────────────────────────────────────────────────
// Fuzz tests for loadSnapshot. Snapshots arrive over the network from
// other raft nodes, so the parser is in untrusted-input territory.
// Goal: any byte sequence must either parse cleanly or return a
// well-defined error — never panic, never UAF, never infinite-loop.
// ───────────────────────────────────────────────────────────────────────────

test "Fuzz: loadSnapshot handles random bytes without panicking" {
    var rng_state = std.Random.DefaultPrng.init(0xfa11f00d);
    const rng = rng_state.random();
    var iter: usize = 0;
    while (iter < 200) : (iter += 1) {
        var h = try Harness.init();
        defer h.deinit();
        const len = rng.intRangeAtMost(usize, 0, 1024);
        const data = try testing.allocator.alloc(u8, len);
        defer testing.allocator.free(data);
        rng.bytes(data);
        var stream = std.io.fixedBufferStream(data);
        _ = loadSnapshot(h.manifest, stream.reader()) catch {};
    }
}

test "Fuzz: loadSnapshot handles perturbed valid snapshots without panicking" {
    // Build one valid snapshot, then mutate small numbers of random
    // bytes in copies of it. This is far more likely to get past the
    // magic + version check and exercise the inner per-KV parsing
    // paths than fully random bytes.
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(testing.allocator);
    {
        var src = try Harness.init();
        defer src.deinit();
        try src.manifest.createStore(1);
        try src.manifest.createStore(2);
        {
            var t = try src.quickTxn(1);
            try t.put("alpha", "one");
            try t.put("bravo", "two");
            try t.commit();
        }
        {
            var t = try src.quickTxn(2);
            try t.put("xray", "X");
            try t.commit();
        }
        try src.manifest.durabilize(99);
        var snap = try src.manifest.openSnapshot();
        defer snap.close();
        var w = buf.writer(testing.allocator);
        try dumpSnapshot(&snap, &w);
    }

    var rng_state = std.Random.DefaultPrng.init(0xb16b00b5);
    const rng = rng_state.random();
    var iter: usize = 0;
    while (iter < 300) : (iter += 1) {
        const data = try testing.allocator.dupe(u8, buf.items);
        defer testing.allocator.free(data);
        // Flip 1–8 random bytes.
        const n_perturb = rng.intRangeAtMost(usize, 1, 8);
        var p: usize = 0;
        while (p < n_perturb) : (p += 1) {
            const idx = rng.intRangeLessThan(usize, 0, data.len);
            data[idx] = rng.int(u8);
        }
        var h = try Harness.init();
        defer h.deinit();
        var stream = std.io.fixedBufferStream(data);
        _ = loadSnapshot(h.manifest, stream.reader()) catch {};
    }
}

test "Fuzz: loadSnapshot handles truncated snapshots without panicking" {
    // Build a valid snapshot, then feed every possible prefix length.
    // Catches off-by-one mistakes in the parser's bounds checking
    // (e.g. reading klen but not the key bytes).
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(testing.allocator);
    {
        var src = try Harness.init();
        defer src.deinit();
        try src.manifest.createStore(1);
        {
            var t = try src.quickTxn(1);
            try t.put("k", "v");
            try t.put("key2", "longer-value");
            try t.commit();
        }
        try src.manifest.durabilize(7);
        var snap = try src.manifest.openSnapshot();
        defer snap.close();
        var w = buf.writer(testing.allocator);
        try dumpSnapshot(&snap, &w);
    }

    var trunc: usize = 0;
    while (trunc <= buf.items.len) : (trunc += 1) {
        var h = try Harness.init();
        defer h.deinit();
        var stream = std.io.fixedBufferStream(buf.items[0..trunc]);
        _ = loadSnapshot(h.manifest, stream.reader()) catch {};
    }
}

test "OverlayCap: put rejected past the cap; durabilize drains and unblocks" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = try tmp.dir.realpath(".", &dir_buf);
    const tmp_path = try std.fmt.allocPrint(testing.allocator, "{s}/cap.mdb", .{dir_path});
    defer testing.allocator.free(tmp_path);
    const path = try testing.allocator.dupeZ(u8, tmp_path);
    defer testing.allocator.free(path);

    // Tight per-store cap. With ~100 B values + 4 B keys, that's
    // headroom for ~9 entries before the 10th is rejected.
    const cap: usize = 1024;

    var mf: Manifest = undefined;
    try mf.init(testing.allocator, path, .{
        .max_map_size = 4 * 1024 * 1024,
        .max_stores = 16,
        .max_overlay_bytes_per_store = cap,
    });
    defer mf.deinit();
    try mf.createStore(1);
    try mf.flush();

    // Fill up close to but under the cap; commits land in main_overlay.
    {
        var lease = try mf.acquire(1);
        defer lease.release();
        const value = [_]u8{0xAB} ** 100;
        var key_buf: [4]u8 = undefined;
        var i: u32 = 0;
        // 9 entries × (4 + 100) = 936 bytes ≤ 1024 cap.
        while (i < 9) : (i += 1) {
            var t = try lease.beginTxn();
            const key = try std.fmt.bufPrint(&key_buf, "{x:0>4}", .{i});
            try t.put(key, &value);
            try t.commit();
        }
    }

    // Next put would push us to 1040 > 1024. Expect rejection.
    {
        var lease = try mf.acquire(1);
        defer lease.release();
        var t = try lease.beginTxn();
        defer t.rollback();
        const value = [_]u8{0xAB} ** 100;
        const result = t.put("ffff", &value);
        try testing.expectError(error.OverlayCapExceeded, result);
    }

    // Durabilize drains main_overlay → 0 bytes used. Next put succeeds.
    try mf.flush();
    {
        var lease = try mf.acquire(1);
        defer lease.release();
        var t = try lease.beginTxn();
        const value = [_]u8{0xAB} ** 100;
        try t.put("ffff", &value);
        try t.commit();
    }
}

test "OverlayCap: cap counts main_overlay + this txn's overlay together" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = try tmp.dir.realpath(".", &dir_buf);
    const tmp_path = try std.fmt.allocPrint(testing.allocator, "{s}/cap.mdb", .{dir_path});
    defer testing.allocator.free(tmp_path);
    const path = try testing.allocator.dupeZ(u8, tmp_path);
    defer testing.allocator.free(path);

    var mf: Manifest = undefined;
    try mf.init(testing.allocator, path, .{
        .max_map_size = 4 * 1024 * 1024,
        .max_stores = 16,
        .max_overlay_bytes_per_store = 512,
    });
    defer mf.deinit();
    try mf.createStore(1);
    try mf.flush();

    // Land 400 bytes in main_overlay (4 keys × 100B values + 4B keys = 416B).
    {
        var lease = try mf.acquire(1);
        defer lease.release();
        var t = try lease.beginTxn();
        const value = [_]u8{0xAB} ** 100;
        var i: u32 = 0;
        while (i < 4) : (i += 1) {
            var key_buf: [4]u8 = undefined;
            const key = try std.fmt.bufPrint(&key_buf, "{x:0>4}", .{i});
            try t.put(key, &value);
        }
        try t.commit();
    }

    // Now open a Txn. main_overlay = 416 B, cap = 512 B → 96 B headroom.
    // One more 104-byte put would put us at 520 > 512. Reject.
    var lease = try mf.acquire(1);
    defer lease.release();
    var t = try lease.beginTxn();
    defer t.rollback();
    const value = [_]u8{0xAB} ** 100;
    try testing.expectError(error.OverlayCapExceeded, t.put("0099", &value));

    // A much smaller put fits: 4B key + 1B value = 5B. 416 + 5 = 421 ≤ 512.
    try t.put("xx99", "z");
}
// Multi-threaded property test: N workers race on M pre-created tenants
// while a checkpointer thread periodically durabilizes. Each commit (and
// the checkpointer's "snapshot model" step) is coordinated by an RwLock so
// the captured durable_model accurately reflects what survives a cycle.
// After workers finish: one final durabilize + cycle + verify.
// ───────────────────────────────────────────────────────────────────────────

const MT_NUM_WORKERS: usize = 4;
const MT_NUM_TENANTS: usize = 4;
const MT_OPS_PER_WORKER: u32 = 200;
const MT_CHECKPOINT_SLEEP_NS: u64 = 500 * std.time.ns_per_us; // 0.5 ms

const MtCtx = struct {
    manifest: *Manifest,
    rwlock: *std.Thread.RwLock,
    model_lock: *std.Thread.Mutex,
    model: *PropModel,
    seed: u64,
    err: *std.atomic.Value(usize),
};

const MtCheckpointerCtx = struct {
    manifest: *Manifest,
    rwlock: *std.Thread.RwLock,
    model_lock: *std.Thread.Mutex,
    model: *PropModel,
    durable: *PropModel,
    stop: *std.atomic.Value(bool),
    err: *std.atomic.Value(usize),
    durabilize_count: *std.atomic.Value(u32),
};

fn mtWorker(ctx: *MtCtx) void {
    mtWorkerInner(ctx) catch |err| {
        _ = ctx.err.cmpxchgStrong(0, @intFromError(err), .acq_rel, .acquire);
    };
}

fn mtWorkerInner(ctx: *MtCtx) !void {
    var rng_state = std.Random.DefaultPrng.init(ctx.seed);
    const rng = rng_state.random();
    var i: u32 = 0;
    while (i < MT_OPS_PER_WORKER) : (i += 1) {
        const tenant_usize = rng.intRangeLessThan(usize, 0, MT_NUM_TENANTS);
        const tenant: u64 = @intCast(tenant_usize);
        const key_usize = rng.intRangeLessThan(usize, 0, PROP_NUM_KEYS);
        const choice = rng.intRangeLessThan(u32, 0, 100);

        ctx.rwlock.lockShared();
        defer ctx.rwlock.unlockShared();

        var lease = try ctx.manifest.acquire(tenant);
        defer lease.release();
        var t = try lease.beginTxn();

        var kb: [3]u8 = undefined;
        const key = keyBuf(&kb, key_usize);

        if (choice < 70) {
            const v: u8 = rng.int(u8);
            const vb = [_]u8{v};
            t.put(key, vb[0..1]) catch |e| {
                t.rollback();
                return e;
            };
            try t.commit();
            ctx.model_lock.lock();
            defer ctx.model_lock.unlock();
            ctx.model.key_present[tenant_usize][key_usize] = true;
            ctx.model.values[tenant_usize][key_usize] = v;
        } else {
            _ = t.delete(key) catch |e| {
                t.rollback();
                return e;
            };
            try t.commit();
            ctx.model_lock.lock();
            defer ctx.model_lock.unlock();
            ctx.model.key_present[tenant_usize][key_usize] = false;
        }
    }
}

fn mtCheckpointer(ctx: *MtCheckpointerCtx) void {
    while (!ctx.stop.load(.acquire)) {
        std.Thread.sleep(MT_CHECKPOINT_SLEEP_NS);
        ctx.rwlock.lock();
        defer ctx.rwlock.unlock();
        ctx.manifest.flush() catch |err| {
            _ = ctx.err.cmpxchgStrong(0, @intFromError(err), .acq_rel, .acquire);
            return;
        };
        ctx.model_lock.lock();
        defer ctx.model_lock.unlock();
        ctx.durable.* = ctx.model.*;
        _ = ctx.durabilize_count.fetchAdd(1, .monotonic);
    }
}

fn mtRunOne(seed: u64) !void {
    var h = try Harness.init();
    defer h.deinit();

    // Pre-create all tenants and flush.
    for (0..MT_NUM_TENANTS) |i| try h.manifest.createStore(@intCast(i));
    try h.manifest.flush();

    var model: PropModel = .{};
    for (0..MT_NUM_TENANTS) |i| model.store_exists[i] = true;
    var durable: PropModel = model;

    var rwlock: std.Thread.RwLock = .{};
    var model_lock: std.Thread.Mutex = .{};
    var stop = std.atomic.Value(bool).init(false);
    var err = std.atomic.Value(usize).init(0);
    var durabilize_count = std.atomic.Value(u32).init(0);

    var ctxs: [MT_NUM_WORKERS]MtCtx = undefined;
    var threads: [MT_NUM_WORKERS]std.Thread = undefined;
    for (0..MT_NUM_WORKERS) |i| {
        ctxs[i] = .{
            .manifest = h.manifest,
            .rwlock = &rwlock,
            .model_lock = &model_lock,
            .model = &model,
            .seed = seed *% 31 +% @as(u64, i),
            .err = &err,
        };
        threads[i] = try std.Thread.spawn(.{}, mtWorker, .{&ctxs[i]});
    }

    var ckpt_ctx: MtCheckpointerCtx = .{
        .manifest = h.manifest,
        .rwlock = &rwlock,
        .model_lock = &model_lock,
        .model = &model,
        .durable = &durable,
        .stop = &stop,
        .err = &err,
        .durabilize_count = &durabilize_count,
    };
    const ckpt = try std.Thread.spawn(.{}, mtCheckpointer, .{&ckpt_ctx});

    for (threads) |th| th.join();
    stop.store(true, .release);
    ckpt.join();

    const code = err.load(.acquire);
    if (code != 0) {
        std.debug.print("MT worker/ckpt errored: code {}\n", .{code});
        return error.MtWorkerErrored;
    }

    // Final durabilize + snapshot.
    rwlock.lock();
    try h.manifest.flush();
    durable = model;
    rwlock.unlock();

    // Crash + verify.
    try h.cycle();
    try verifyAgainstModel(h.manifest, &durable);

    // Sanity: the checkpointer should have run at least once during the
    // workers. If this fires, the test isn't actually exercising the
    // concurrent durabilize path.
    if (durabilize_count.load(.acquire) == 0) return error.CheckpointerStarved;
}

test "MT property: workers + checkpointer + crash recovers durable prefix" {
    const seeds: u64 = 3;
    var seed: u64 = 1;
    while (seed <= seeds) : (seed += 1) {
        mtRunOne(seed) catch |e| {
            std.debug.print("\n*** MT property failed at seed {}: {}\n", .{ seed, e });
            return e;
        };
    }
}

// ───────────────────────────────────────────────────────────────────────────
// Speculative-apply property test: workers release the lease *before*
// committing — the production raft pattern. Txns accumulate in per-tenant
// chains until a single committer thread drains them in raft order (which
// is queue insertion order, which — because we push while still holding the
// lease — equals per-tenant chain order). Exercises chain length > 1, the
// chain-head commit gate, and cross-thread Txn handoff.
// ───────────────────────────────────────────────────────────────────────────

const SPEC_NUM_WORKERS: usize = 4;
const SPEC_OPS_PER_WORKER: u32 = 150;

const SpecPending = struct {
    txn: *Txn,
    tenant_usize: usize,
    key_usize: usize,
    value: u8,
};

const SpecQueue = struct {
    mu: std.Thread.Mutex = .{},
    items: std.ArrayListUnmanaged(SpecPending) = .empty,
    head: usize = 0,
    allocator: std.mem.Allocator,

    fn init(allocator: std.mem.Allocator) SpecQueue {
        return .{ .allocator = allocator };
    }
    fn deinit(self: *SpecQueue) void {
        self.items.deinit(self.allocator);
    }
    fn push(self: *SpecQueue, p: SpecPending) !void {
        self.mu.lock();
        defer self.mu.unlock();
        try self.items.append(self.allocator, p);
    }
    fn pop(self: *SpecQueue) ?SpecPending {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.head >= self.items.items.len) return null;
        const item = self.items.items[self.head];
        self.head += 1;
        return item;
    }
};

const SpecWorkerCtx = struct {
    manifest: *Manifest,
    queue: *SpecQueue,
    seed: u64,
    err: *std.atomic.Value(usize),
};

const SpecCommitterCtx = struct {
    queue: *SpecQueue,
    stop: *std.atomic.Value(bool),
    model_lock: *std.Thread.Mutex,
    model: *PropModel,
    err: *std.atomic.Value(usize),
};

fn specWorker(ctx: *SpecWorkerCtx) void {
    specWorkerInner(ctx) catch |err| {
        _ = ctx.err.cmpxchgStrong(0, @intFromError(err), .acq_rel, .acquire);
    };
}

fn specWorkerInner(ctx: *SpecWorkerCtx) !void {
    var rng_state = std.Random.DefaultPrng.init(ctx.seed);
    const rng = rng_state.random();
    var i: u32 = 0;
    while (i < SPEC_OPS_PER_WORKER) : (i += 1) {
        const tenant_usize = rng.intRangeLessThan(usize, 0, MT_NUM_TENANTS);
        const tenant: u64 = @intCast(tenant_usize);
        const key_usize = rng.intRangeLessThan(usize, 0, PROP_NUM_KEYS);
        const v: u8 = rng.int(u8);

        var lease = try ctx.manifest.acquire(tenant);
        // Hold the lease across beginTxn + put + push: per-tenant push
        // order must equal per-tenant chain order or the committer will
        // hit NotChainHead.
        var t = try lease.beginTxn();
        var kb: [3]u8 = undefined;
        const vb = [_]u8{v};
        t.put(keyBuf(&kb, key_usize), vb[0..1]) catch |e| {
            t.rollback();
            lease.release();
            return e;
        };
        try ctx.queue.push(.{
            .txn = t,
            .tenant_usize = tenant_usize,
            .key_usize = key_usize,
            .value = v,
        });
        lease.release();
    }
}

fn specCommitter(ctx: *SpecCommitterCtx) void {
    while (true) {
        if (ctx.queue.pop()) |pending| {
            pending.txn.commit() catch |e| {
                _ = ctx.err.cmpxchgStrong(0, @intFromError(e), .acq_rel, .acquire);
                return;
            };
            ctx.model_lock.lock();
            defer ctx.model_lock.unlock();
            ctx.model.key_present[pending.tenant_usize][pending.key_usize] = true;
            ctx.model.values[pending.tenant_usize][pending.key_usize] = pending.value;
        } else {
            if (ctx.stop.load(.acquire)) return;
            std.Thread.yield() catch {};
        }
    }
}

fn specRunOne(seed: u64) !void {
    var h = try Harness.init();
    defer h.deinit();

    for (0..MT_NUM_TENANTS) |i| try h.manifest.createStore(@intCast(i));
    try h.manifest.flush();

    var model: PropModel = .{};
    for (0..MT_NUM_TENANTS) |i| model.store_exists[i] = true;

    var queue = SpecQueue.init(testing.allocator);
    defer queue.deinit();
    var model_lock: std.Thread.Mutex = .{};
    var stop = std.atomic.Value(bool).init(false);
    var err = std.atomic.Value(usize).init(0);

    var ctxs: [SPEC_NUM_WORKERS]SpecWorkerCtx = undefined;
    var threads: [SPEC_NUM_WORKERS]std.Thread = undefined;
    for (0..SPEC_NUM_WORKERS) |i| {
        ctxs[i] = .{
            .manifest = h.manifest,
            .queue = &queue,
            .seed = seed *% 37 +% @as(u64, i),
            .err = &err,
        };
        threads[i] = try std.Thread.spawn(.{}, specWorker, .{&ctxs[i]});
    }

    var committer_ctx: SpecCommitterCtx = .{
        .queue = &queue,
        .stop = &stop,
        .model_lock = &model_lock,
        .model = &model,
        .err = &err,
    };
    const committer = try std.Thread.spawn(.{}, specCommitter, .{&committer_ctx});

    for (threads) |th| th.join();
    stop.store(true, .release);
    committer.join();

    const code = err.load(.acquire);
    if (code != 0) {
        std.debug.print("Spec worker/committer errored: code {}\n", .{code});
        return error.SpecErrored;
    }

    try h.manifest.flush();
    try h.cycle();
    try verifyAgainstModel(h.manifest, &model);
}

test "Spec property: lease-released-before-commit + committer + recovery" {
    const seeds: u64 = 3;
    var seed: u64 = 1;
    while (seed <= seeds) : (seed += 1) {
        specRunOne(seed) catch |e| {
            std.debug.print("\n*** Spec property failed at seed {}: {}\n", .{ seed, e });
            return e;
        };
    }
}

// ───────────────────────────────────────────────────────────────────────────
// Concurrent-snapshot property test: workers do random puts/deletes, a
// snapper thread continuously opens snapshots and reads every (tenant, key)
// without taking the worker-side rwlock — verifying the README claim that
// openSnapshot does not contend with lease holders. Each returned value
// must be a valid 1-byte payload; nulls are allowed (the key may legitimately
// have been deleted or never written). Final state verified after cycle.
// ───────────────────────────────────────────────────────────────────────────

const SNAP_NUM_WORKERS: usize = 4;
const SNAP_OPS_PER_WORKER: u32 = 150;

const SnapCtx = struct {
    manifest: *Manifest,
    model_lock: *std.Thread.Mutex,
    model: *PropModel,
    seed: u64,
    err: *std.atomic.Value(usize),
};

const SnapperCtx = struct {
    manifest: *Manifest,
    stop: *std.atomic.Value(bool),
    err: *std.atomic.Value(usize),
    snapshot_count: *std.atomic.Value(u32),
};

fn snapWorker(ctx: *SnapCtx) void {
    snapWorkerInner(ctx) catch |err| {
        _ = ctx.err.cmpxchgStrong(0, @intFromError(err), .acq_rel, .acquire);
    };
}

fn snapWorkerInner(ctx: *SnapCtx) !void {
    var rng_state = std.Random.DefaultPrng.init(ctx.seed);
    const rng = rng_state.random();
    var i: u32 = 0;
    while (i < SNAP_OPS_PER_WORKER) : (i += 1) {
        const tenant_usize = rng.intRangeLessThan(usize, 0, MT_NUM_TENANTS);
        const tenant: u64 = @intCast(tenant_usize);
        const key_usize = rng.intRangeLessThan(usize, 0, PROP_NUM_KEYS);
        const choice = rng.intRangeLessThan(u32, 0, 100);

        var lease = try ctx.manifest.acquire(tenant);
        defer lease.release();
        var t = try lease.beginTxn();

        var kb: [3]u8 = undefined;
        const key = keyBuf(&kb, key_usize);

        if (choice < 70) {
            const v: u8 = rng.int(u8);
            const vb = [_]u8{v};
            t.put(key, vb[0..1]) catch |e| {
                t.rollback();
                return e;
            };
            try t.commit();
            ctx.model_lock.lock();
            defer ctx.model_lock.unlock();
            ctx.model.key_present[tenant_usize][key_usize] = true;
            ctx.model.values[tenant_usize][key_usize] = v;
        } else {
            _ = t.delete(key) catch |e| {
                t.rollback();
                return e;
            };
            try t.commit();
            ctx.model_lock.lock();
            defer ctx.model_lock.unlock();
            ctx.model.key_present[tenant_usize][key_usize] = false;
        }
    }
}

fn snapper(ctx: *SnapperCtx) void {
    snapperInner(ctx) catch |err| {
        _ = ctx.err.cmpxchgStrong(0, @intFromError(err), .acq_rel, .acquire);
    };
}

fn snapperInner(ctx: *SnapperCtx) !void {
    while (!ctx.stop.load(.acquire)) {
        var snap = try ctx.manifest.openSnapshot();
        defer snap.close();
        var tid: usize = 0;
        while (tid < MT_NUM_TENANTS) : (tid += 1) {
            var kid: usize = 0;
            while (kid < PROP_NUM_KEYS) : (kid += 1) {
                var kb: [3]u8 = undefined;
                const got_opt = try snap.get(testing.allocator, @intCast(tid), keyBuf(&kb, kid));
                defer if (got_opt) |g| testing.allocator.free(g);
                if (got_opt) |g| {
                    if (g.len != 1) return error.InvalidValueLen;
                }
            }
        }
        _ = ctx.snapshot_count.fetchAdd(1, .monotonic);
    }
}

fn snapRunOne(seed: u64) !void {
    var h = try Harness.init();
    defer h.deinit();

    for (0..MT_NUM_TENANTS) |i| try h.manifest.createStore(@intCast(i));
    try h.manifest.flush();

    var model: PropModel = .{};
    for (0..MT_NUM_TENANTS) |i| model.store_exists[i] = true;

    var model_lock: std.Thread.Mutex = .{};
    var stop = std.atomic.Value(bool).init(false);
    var err = std.atomic.Value(usize).init(0);
    var snapshot_count = std.atomic.Value(u32).init(0);

    var ctxs: [SNAP_NUM_WORKERS]SnapCtx = undefined;
    var threads: [SNAP_NUM_WORKERS]std.Thread = undefined;
    for (0..SNAP_NUM_WORKERS) |i| {
        ctxs[i] = .{
            .manifest = h.manifest,
            .model_lock = &model_lock,
            .model = &model,
            .seed = seed *% 41 +% @as(u64, i),
            .err = &err,
        };
        threads[i] = try std.Thread.spawn(.{}, snapWorker, .{&ctxs[i]});
    }

    var snapper_ctx: SnapperCtx = .{
        .manifest = h.manifest,
        .stop = &stop,
        .err = &err,
        .snapshot_count = &snapshot_count,
    };
    const snapper_thread = try std.Thread.spawn(.{}, snapper, .{&snapper_ctx});

    for (threads) |th| th.join();
    stop.store(true, .release);
    snapper_thread.join();

    const code = err.load(.acquire);
    if (code != 0) {
        std.debug.print("Snap worker/snapper errored: code {}\n", .{code});
        return error.SnapErrored;
    }

    if (snapshot_count.load(.acquire) == 0) return error.SnapperStarved;

    try h.manifest.flush();
    try h.cycle();
    try verifyAgainstModel(h.manifest, &model);
}

test "Snap property: workers + concurrent snapper + crash recovers state" {
    const seeds: u64 = 3;
    var seed: u64 = 1;
    while (seed <= seeds) : (seed += 1) {
        snapRunOne(seed) catch |e| {
            std.debug.print("\n*** Snap property failed at seed {}: {}\n", .{ seed, e });
            return e;
        };
    }
}
