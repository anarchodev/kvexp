//! Per-store in-memory write buffer ("memtable" / overlay).
//!
//! ## Why this exists
//!
//! The original kvexp design paid full CoW cost per `Store.put` — every
//! mutation walked the tree, allocated new pages, copied content,
//! propagated CoW upward, and dirtied the page cache. Profiled per-put
//! overhead was ~30% of CPU, vs SQLite's WAL append at near-zero. The
//! overlay collapses every mutation into a single in-memory map insert;
//! the CoW machinery runs only at `durabilize` time, on the union of
//! mutations rather than each one individually. Hot keys updated 100×
//! between durabilizes produce one CoW chain, not 100.
//!
//! ## Semantics
//!
//! Each `Store` has at most one `Overlay`, allocated lazily on the
//! first put or delete. The overlay maps keys to `OverlayEntry`:
//!
//!   * `.value` — the key was put with this value. Overrides whatever
//!                the durable tree says for this key.
//!   * `.tombstone` — the key was deleted. Reads must NOT fall through
//!                    to the durable tree.
//!
//! Reads check the overlay first; on miss (key absent), fall through
//! to the tree. On hit with `.value`, return that value. On hit with
//! `.tombstone`, return null without checking the tree.
//!
//! `durabilize` drains the overlay into the tree via `tree.put` /
//! `tree.delete`, then clears the overlay. All the per-op CoW cost is
//! paid here, in bulk, single-threaded.
//!
//! ## Memory ownership
//!
//! The overlay owns all key and value bytes. Inserts clone the caller's
//! slices into overlay-allocated buffers. Overwrites free the old
//! buffer and clone the new. Tombstones free the value buffer but
//! keep the key. `deinit` / `clear` free everything.
//!
//! ## Concurrency
//!
//! Each overlay has its own mutex. Workers on different stores never
//! contend (each Store routes to its own Overlay). Reads and writes
//! within a single store serialize on this mutex — same isolation
//! guarantee as the per-store write lock today, but cheaper.

const std = @import("std");

pub const OverlayEntry = union(enum) {
    value: []u8,
    tombstone,
};

/// Magic at byte 0 of a serialized Layer blob. Bytes on disk are
/// 0x52 0x41 0x59 0x4C ("RAYL" — kvexp Layer blob, in
/// little-endian order). Used by `deserializeLayer` to refuse
/// non-blob inputs early.
pub const LAYER_BLOB_MAGIC: u32 = 0x4C594152;

/// Current version of the Layer blob encoding. Bumped only when
/// the on-disk format changes; the matching `deserializeLayer`
/// refuses unknown versions so old blobs can be migrated
/// deliberately rather than silently mis-decoded.
pub const LAYER_BLOB_VERSION: u8 = 1;

/// Fixed-size pieces of the Layer blob format (Phase 2e.B).
/// Header = magic(4) + version(1) + layer_id(8) + entry_count(4) +
/// total_bytes(8) = 25 bytes. Trailer = SHA-256 digest = 32 bytes.
const LAYER_BLOB_HEADER_SIZE: usize = 25;
const LAYER_BLOB_TRAILER_SIZE: usize = 32;

/// Errors specific to Layer blob parse / validate.
pub const LayerBlobError = error{
    /// Blob is shorter than the minimum header+trailer (25 + 32 = 57
    /// bytes), OR a length field claims more bytes than remain, OR
    /// the parse finished with bytes still unread.
    LayerBlobTruncated,
    /// First 4 bytes don't match `LAYER_BLOB_MAGIC`.
    LayerBlobBadMagic,
    /// Version byte is not `LAYER_BLOB_VERSION`. Refuse rather than
    /// silently try to parse — encoding-format migrations should be
    /// deliberate.
    LayerBlobUnsupportedVersion,
    /// Entry tag byte was something other than 0 (.value) or 1
    /// (.tombstone).
    LayerBlobBadTag,
    /// Trailing SHA-256 doesn't match the recomputed hash of
    /// header+entries — bit-rot, truncation, or in-flight corruption.
    LayerBlobCorrupt,
};

/// Parse a Layer blob produced by `Layer.serialize` back into a
/// fresh Layer. The returned Layer has refcount 1 (caller owns one
/// ref) and an `id` taken from the blob's header.
///
/// Validates: magic, version, length consistency, entry-tag values,
/// trailing SHA-256. Refuses on any mismatch with a `LayerBlobError`
/// — never partially populates a Layer on failure.
///
/// Caller passes the allocator that will own the new Layer's key /
/// value buffers (these are duped from the blob slice, so the blob
/// can be freed immediately after this returns).
pub fn deserializeLayer(allocator: std.mem.Allocator, blob: []const u8) (LayerBlobError || std.mem.Allocator.Error)!*Layer {
    if (blob.len < LAYER_BLOB_HEADER_SIZE + LAYER_BLOB_TRAILER_SIZE)
        return error.LayerBlobTruncated;

    var pos: usize = 0;
    const magic = std.mem.readInt(u32, blob[pos..][0..4], .little);
    if (magic != LAYER_BLOB_MAGIC) return error.LayerBlobBadMagic;
    pos += 4;
    const version = blob[pos];
    if (version != LAYER_BLOB_VERSION) return error.LayerBlobUnsupportedVersion;
    pos += 1;
    const layer_id = std.mem.readInt(u64, blob[pos..][0..8], .little);
    pos += 8;
    const entry_count = std.mem.readInt(u32, blob[pos..][0..4], .little);
    pos += 4;
    const total_bytes = std.mem.readInt(u64, blob[pos..][0..8], .little);
    pos += 8;
    std.debug.assert(pos == LAYER_BLOB_HEADER_SIZE);

    const entries_end = blob.len - LAYER_BLOB_TRAILER_SIZE;
    if (pos > entries_end) return error.LayerBlobTruncated;

    // Build the new Layer's entries map. Errdefer cleans up every
    // key/value buffer cloned so far if anything fails partway
    // through.
    var entries: std.StringHashMapUnmanaged(OverlayEntry) = .empty;
    var bytes_seen: usize = 0;
    errdefer {
        var it = entries.iterator();
        while (it.next()) |e| {
            allocator.free(e.key_ptr.*);
            switch (e.value_ptr.*) {
                .value => |v| allocator.free(v),
                .tombstone => {},
            }
        }
        entries.deinit(allocator);
    }

    var i: u32 = 0;
    while (i < entry_count) : (i += 1) {
        if (pos + 4 > entries_end) return error.LayerBlobTruncated;
        const key_len = std.mem.readInt(u32, blob[pos..][0..4], .little);
        pos += 4;
        if (pos + key_len > entries_end) return error.LayerBlobTruncated;
        const key_src = blob[pos..][0..key_len];
        pos += key_len;
        if (pos + 1 + 4 > entries_end) return error.LayerBlobTruncated;
        const tag = blob[pos];
        pos += 1;
        const val_len = std.mem.readInt(u32, blob[pos..][0..4], .little);
        pos += 4;
        const key_dup = try allocator.dupe(u8, key_src);
        errdefer allocator.free(key_dup);
        switch (tag) {
            0 => {
                if (pos + val_len > entries_end) return error.LayerBlobTruncated;
                const val_src = blob[pos..][0..val_len];
                pos += val_len;
                const val_dup = try allocator.dupe(u8, val_src);
                errdefer allocator.free(val_dup);
                try entries.put(allocator, key_dup, .{ .value = val_dup });
                bytes_seen += key_len + val_len;
            },
            1 => {
                if (val_len != 0) return error.LayerBlobCorrupt; // tombstones must have len=0
                try entries.put(allocator, key_dup, .tombstone);
                bytes_seen += key_len;
            },
            else => return error.LayerBlobBadTag,
        }
    }
    if (pos != entries_end) return error.LayerBlobTruncated;
    if (bytes_seen != total_bytes) return error.LayerBlobCorrupt;

    // Verify trailer: SHA-256(header || entries).
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    sha.update(blob[0..entries_end]);
    var computed_trailer: [32]u8 = undefined;
    sha.final(&computed_trailer);
    const stored_trailer = blob[entries_end..][0..32];
    if (!std.mem.eql(u8, &computed_trailer, stored_trailer))
        return error.LayerBlobCorrupt;

    const layer = try allocator.create(Layer);
    layer.* = .{
        .allocator = allocator,
        .id = layer_id,
        .entries = entries,
        .bytes = total_bytes,
        .refcount = std.atomic.Value(u32).init(1),
    };
    return layer;
}

pub const Overlay = struct {
    allocator: std.mem.Allocator,
    entries: std.StringHashMapUnmanaged(OverlayEntry) = .empty,
    lock: std.Thread.Mutex = .{},
    /// Sum of `key.len + value.len` for every `.value` entry, plus
    /// `key.len` for every `.tombstone`. Tombstones don't count value
    /// bytes (they don't store any) but they do count their key
    /// allocation. Maintained inline by put/tombstone/clear/moveInto;
    /// callers reach for this via `Manifest.max_overlay_bytes_per_store`
    /// to back-pressure tenants that would otherwise grow the overlay
    /// unboundedly between durabilizes.
    bytes: usize = 0,

    pub fn init(allocator: std.mem.Allocator) Overlay {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Overlay) void {
        self.clear();
        self.entries.deinit(self.allocator);
        self.* = undefined;
    }

    /// Drop every entry, freeing the underlying key/value buffers.
    /// Called by durabilize after applying the overlay to the tree.
    pub fn clear(self: *Overlay) void {
        var it = self.entries.iterator();
        while (it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            switch (e.value_ptr.*) {
                .value => |v| self.allocator.free(v),
                .tombstone => {},
            }
        }
        self.entries.clearRetainingCapacity();
        self.bytes = 0;
    }

    /// Insert or replace `key → value`. Both slices are cloned into
    /// overlay-owned memory; the caller retains ownership of its own
    /// buffers. If the key was previously tombstoned, the tombstone
    /// is replaced. Caller must hold `self.lock`.
    ///
    /// Panics on OOM — kvexp's recovery model is raft replay from the
    /// durable watermark, so failed internal allocations crash the
    /// host hard and loud rather than silently propagating.
    pub fn putLocked(self: *Overlay, key: []const u8, value: []const u8) void {
        const gop = self.entries.getOrPut(self.allocator, key) catch
            @panic("OOM in Overlay.putLocked.getOrPut");
        if (gop.found_existing) {
            switch (gop.value_ptr.*) {
                .value => |old| {
                    self.bytes -= old.len;
                    self.allocator.free(old);
                },
                .tombstone => {},
            }
        } else {
            // New key: clone the bytes so the hashmap owns them.
            gop.key_ptr.* = self.allocator.dupe(u8, key) catch
                @panic("OOM in Overlay.putLocked duping key");
            self.bytes += key.len;
        }
        gop.value_ptr.* = .{ .value = self.allocator.dupe(u8, value) catch
            @panic("OOM in Overlay.putLocked duping value") };
        self.bytes += value.len;
    }

    /// Mark `key` deleted. Frees any prior value bytes; keeps the key
    /// allocation. Caller must hold `self.lock`. Panics on OOM.
    pub fn tombstoneLocked(self: *Overlay, key: []const u8) void {
        const gop = self.entries.getOrPut(self.allocator, key) catch
            @panic("OOM in Overlay.tombstoneLocked.getOrPut");
        if (gop.found_existing) {
            switch (gop.value_ptr.*) {
                .value => |old| {
                    self.bytes -= old.len;
                    self.allocator.free(old);
                },
                .tombstone => {},
            }
        } else {
            gop.key_ptr.* = self.allocator.dupe(u8, key) catch
                @panic("OOM in Overlay.tombstoneLocked duping key");
            self.bytes += key.len;
        }
        gop.value_ptr.* = .tombstone;
    }

    /// Look up `key`. Returns:
    ///   * `null` → key not in overlay; caller should consult the tree.
    ///   * `OverlayEntry.value` → return this value (bytes alias the
    ///       overlay's memory; caller must dupe if it needs to outlive
    ///       the lock).
    ///   * `OverlayEntry.tombstone` → the key is deleted; do NOT
    ///       consult the tree.
    pub fn getLocked(self: *const Overlay, key: []const u8) ?OverlayEntry {
        return self.entries.get(key);
    }

    /// Move every entry from `src` into `dest`, transferring ownership
    /// of the key/value bytes rather than re-cloning. After the call,
    /// `src` is empty; `dest` has the union of both sets with `src`'s
    /// entries winning collisions (key existed in both → dest gets
    /// src's value, dest's old value/tombstone is freed). Caller must
    /// hold both overlays' locks (or otherwise serialize access).
    pub fn moveInto(src: *Overlay, dest: *Overlay) void {
        std.debug.assert(src.allocator.ptr == dest.allocator.ptr);
        var it = src.entries.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            const v = e.value_ptr.*;
            const src_v_bytes: usize = switch (v) {
                .value => |val| val.len,
                .tombstone => 0,
            };
            const gop = dest.entries.getOrPut(dest.allocator, k) catch
                @panic("OOM in Overlay.moveInto.getOrPut");
            if (gop.found_existing) {
                // dest already has this key. Free OUR key bytes (dest
                // keeps its own copy), free dest's prior value, install
                // our value.
                src.allocator.free(k);
                switch (gop.value_ptr.*) {
                    .value => |old| {
                        dest.bytes -= old.len;
                        dest.allocator.free(old);
                    },
                    .tombstone => {},
                }
                dest.bytes += src_v_bytes;
                gop.value_ptr.* = v;
            } else {
                // Transfer src's key and value into dest verbatim.
                gop.key_ptr.* = k;
                gop.value_ptr.* = v;
                dest.bytes += k.len + src_v_bytes;
            }
        }
        src.entries.clearRetainingCapacity();
        src.bytes = 0;
    }

    /// True iff the overlay has no entries (use to skip durabilize-time
    /// work for untouched stores). Caller must hold `self.lock`.
    pub fn isEmptyLocked(self: *const Overlay) bool {
        return self.entries.count() == 0;
    }

    /// Count of entries (values + tombstones combined). Test
    /// introspection. Caller must hold `self.lock`.
    pub fn countLocked(self: *const Overlay) usize {
        return self.entries.count();
    }

    /// Seal this Overlay into an immutable `Layer`. The layer takes
    /// ownership of every key/value buffer by move — no clone, no
    /// per-entry allocation. After this call, `self.entries` is
    /// empty and `self.bytes` is zero; the Overlay can be reused for
    /// the next batch of writes or `deinit`'d.
    ///
    /// Same locking discipline as `moveInto`: the caller serializes
    /// access. Sealing an empty overlay is legal and produces an
    /// empty layer (1 refcount, no entries).
    ///
    /// Phase 2a: type is introduced here; nothing in `manifest.zig`
    /// produces one yet. Phase 2b onwards (chain → layer stack) is
    /// where this seal is wired into `Txn.commit`.
    ///
    /// Panics on OOM allocating the layer header itself (same
    /// recovery model as the rest of `Overlay`).
    pub fn sealLocked(self: *Overlay, id: u64) *Layer {
        const layer = self.allocator.create(Layer) catch
            @panic("OOM in Overlay.sealLocked allocating Layer");
        layer.* = .{
            .allocator = self.allocator,
            .id = id,
            .entries = self.entries,
            .bytes = self.bytes,
            .refcount = std.atomic.Value(u32).init(1),
        };
        self.entries = .empty;
        self.bytes = 0;
        return layer;
    }
};

/// Immutable, refcounted, per-round delta layer. Produced by
/// `Overlay.sealLocked`; once sealed, the entries map never mutates,
/// so `get` is lock-free.
///
/// Ownership model (Phase 2a sketch; Phase 2b/c/d wire it up):
///
///   * Each holder of a `*Layer` owns one refcount unit. Hand out a
///     ref via `retain` (e.g. when a cursor pins a layer or a stack
///     stores a pointer); drop it via `release`. The transition
///     1 → 0 frees every key/value buffer and the Layer itself.
///   * A long-lived cursor pins the layer alive — leaked cursor =
///     leaked layer (see CLAUDE.md "oldest live cursor"). The
///     `Txn.beginReadView` force-release-on-commit/rollback/drop
///     discipline graduates from hygiene to load-bearing once cursors
///     replace the hand-walked read path.
///   * `id` is monotone within a tenant, assigned at seal time. In
///     Phase 2c it doubles as the snapshot identity (the cursor
///     position) and the cache key for per-layer content hashing.
pub const Layer = struct {
    allocator: std.mem.Allocator,
    /// Monotone per-tenant layer id, assigned at seal time. Future
    /// cursors record this as their snapshot anchor.
    id: u64,
    /// Frozen key→value/tombstone map, moved out of the source
    /// `Overlay` at seal time. Never mutated after construction;
    /// reads run without a lock.
    entries: std.StringHashMapUnmanaged(OverlayEntry),
    /// Sum of `key.len + value.len` for `.value` entries, plus
    /// `key.len` for `.tombstone` entries — inherited from the
    /// source overlay (see `Overlay.bytes`). Useful for cap
    /// accounting and the future per-layer content hash.
    bytes: usize,
    /// Strong refcount. Starts at 1 (the seal call owns it). Atomic
    /// so cursors / stack entries from different threads can retain
    /// and release without external coordination.
    refcount: std.atomic.Value(u32),

    /// Phase 2e.A: cached SHA-256 of this Layer's contents. The
    /// canonical encoding is a pure function of the entries map, so
    /// the value is computed once and cached for the Layer's
    /// lifetime. `hash_lock` gates the one-time compute (taken on
    /// every `hash()` call — the lock is uncontended in steady state
    /// and the cost is ~10ns vs the alternative of a more elaborate
    /// double-checked acquire/release pattern). Layers that never
    /// have `hash()` called pay nothing.
    hash_lock: std.Thread.Mutex = .{},
    hash_value: [32]u8 = undefined,
    hash_ready: bool = false,

    /// Look up `key` in this layer. Returns:
    ///   * `null`           — key absent from this layer; caller
    ///                        descends to the next layer below.
    ///   * `.value(slice)`  — observed value (alias into layer memory;
    ///                        valid for the lifetime of the held ref).
    ///   * `.tombstone`     — key deleted in this layer; caller MUST
    ///                        stop descending and return "not found".
    /// Lock-free.
    pub fn get(self: *const Layer, key: []const u8) ?OverlayEntry {
        return self.entries.get(key);
    }

    /// Bump the refcount and return the layer pointer — convenient
    /// for `const ref = layer.retain();` patterns. Safe to call from
    /// any thread.
    pub fn retain(self: *Layer) *Layer {
        // Monotonic increment is fine here: the caller already holds
        // a ref (otherwise this `*Layer` would be a use-after-free),
        // so we are racing only against other holders' increments and
        // their independent releases. The 1 → 0 transition is the
        // only one with cross-thread ordering needs, and that is
        // handled in `release`.
        _ = self.refcount.fetchAdd(1, .monotonic);
        return self;
    }

    /// Drop a refcount unit. On the 1 → 0 transition, frees every
    /// key/value buffer, the entries map, and the Layer struct
    /// itself. The pointer is invalid after this call.
    pub fn release(self: *Layer) void {
        // Release on the decrement publishes any prior writes (e.g.
        // by holders that mutated structures referenced from the
        // layer — none today, but cheap insurance); acquire-fence on
        // the 1 → 0 transition pairs with all prior releases so the
        // destructor observes the final state coherently.
        const prev = self.refcount.fetchSub(1, .release);
        if (prev != 1) return;
        _ = self.refcount.load(.acquire);
        var it = self.entries.iterator();
        while (it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            switch (e.value_ptr.*) {
                .value => |v| self.allocator.free(v),
                .tombstone => {},
            }
        }
        self.entries.deinit(self.allocator);
        const alloc = self.allocator;
        alloc.destroy(self);
    }

    /// True iff the layer carries no entries. Useful so callers can
    /// skip empty layers without descending the stack — and so tests
    /// can prove the empty-seal path.
    pub fn isEmpty(self: *const Layer) bool {
        return self.entries.count() == 0;
    }

    /// Entry count (values + tombstones combined). Test introspection.
    pub fn count(self: *const Layer) usize {
        return self.entries.count();
    }

    /// Deterministic SHA-256 of this Layer's contents (Phase 2e.A).
    /// Two Layers with identical entries — regardless of insertion
    /// order — produce byte-identical hashes; that's the property
    /// the cross-replica divergence tripwire (aria-side) depends on.
    ///
    /// Canonical encoding (the bytes fed to SHA-256):
    ///
    ///     for each (key, entry) in entries sorted by key
    ///                              (std.mem.lessThan(u8, …)):
    ///         u32  key.len  (little-endian)
    ///         u8…  key
    ///         u8   tag         (0 = .value, 1 = .tombstone)
    ///         u32  val.len  (little-endian; 0 for tombstones)
    ///         u8…  val         (empty for tombstones)
    ///
    /// Empty Layers hash to SHA-256 of the empty byte stream — a
    /// well-defined fixed value.
    ///
    /// Lazy + cached: the first caller computes under `hash_lock`
    /// and stores; subsequent callers acquire the (uncontended) lock
    /// and return the cached value. Cost on the first call is
    /// O(N log N) sort + O(total bytes) hash; cost on every later
    /// call is a lock acquire+release and a 32-byte copy.
    ///
    /// Panics on OOM allocating the sort scratch.
    pub fn hash(self: *Layer) [32]u8 {
        self.hash_lock.lock();
        defer self.hash_lock.unlock();
        if (self.hash_ready) return self.hash_value;
        self.hash_value = self.computeHashImmediate();
        self.hash_ready = true;
        return self.hash_value;
    }

    /// Serialize this Layer into a self-contained blob (Phase 2e.B).
    /// The blob is deterministic — two Layers with identical entries
    /// produce byte-identical blobs (same canonical sort + encoding
    /// as `hash`, plus a fixed header and trailing integrity digest).
    /// Round-trips via `deserializeLayer`.
    ///
    /// Format:
    ///
    ///     Header (25 bytes):
    ///         u32  LAYER_BLOB_MAGIC      (little-endian)
    ///         u8   LAYER_BLOB_VERSION
    ///         u64  layer_id              (little-endian)
    ///         u32  entry_count           (little-endian)
    ///         u64  total_bytes           (sum of key+val sizes; sanity)
    ///
    ///     Entries (sorted by key, std.mem.lessThan(u8, …)):
    ///         u32  key.len  (little-endian)
    ///         u8…  key
    ///         u8   tag                   (0 = .value, 1 = .tombstone)
    ///         u32  val.len  (little-endian; 0 for tombstones)
    ///         u8…  val                   (empty for tombstones)
    ///
    ///     Trailer (32 bytes):
    ///         [32]u8  SHA-256(header || entries)   — blob integrity
    ///
    /// The trailing hash is distinct from `Layer.hash()`: the latter
    /// covers only the canonical entries (so two Layers with same
    /// content but different ids share a content hash); the trailer
    /// covers header+entries (so any bit-rot — including a flipped
    /// layer_id — is caught on deserialize).
    ///
    /// Caller owns the returned slice; free with the same allocator.
    /// Panics on OOM (same recovery model as the rest of Layer).
    pub fn serialize(self: *const Layer, allocator: std.mem.Allocator) ![]u8 {
        const n = self.entries.count();
        // Total entry bytes: 9 per entry (u32 key.len + u8 tag + u32
        // val.len) + sum(key.len + val.len). `self.bytes` already
        // tracks the latter exactly (tombstones contribute only
        // key.len, which matches — they emit zero value bytes here).
        const entries_bytes: usize = 9 * n + self.bytes;
        const total_size: usize = LAYER_BLOB_HEADER_SIZE + entries_bytes + LAYER_BLOB_TRAILER_SIZE;

        const blob = try allocator.alloc(u8, total_size);
        errdefer allocator.free(blob);

        // Write header.
        var pos: usize = 0;
        std.mem.writeInt(u32, blob[pos..][0..4], LAYER_BLOB_MAGIC, .little);
        pos += 4;
        blob[pos] = LAYER_BLOB_VERSION;
        pos += 1;
        std.mem.writeInt(u64, blob[pos..][0..8], self.id, .little);
        pos += 8;
        std.mem.writeInt(u32, blob[pos..][0..4], @intCast(n), .little);
        pos += 4;
        std.mem.writeInt(u64, blob[pos..][0..8], self.bytes, .little);
        pos += 8;
        std.debug.assert(pos == LAYER_BLOB_HEADER_SIZE);

        if (n > 0) {
            // Same sort + canonical encoding as `computeHashImmediate`.
            const SortItem = struct {
                key: []const u8,
                entry: OverlayEntry,
            };
            const sorted = try allocator.alloc(SortItem, n);
            defer allocator.free(sorted);
            var i: usize = 0;
            var it = self.entries.iterator();
            while (it.next()) |e| : (i += 1) {
                sorted[i] = .{ .key = e.key_ptr.*, .entry = e.value_ptr.* };
            }
            const lessThan = struct {
                fn lt(_: void, a: SortItem, b: SortItem) bool {
                    return std.mem.lessThan(u8, a.key, b.key);
                }
            }.lt;
            std.mem.sort(SortItem, sorted, {}, lessThan);

            for (sorted) |si| {
                std.mem.writeInt(u32, blob[pos..][0..4], @intCast(si.key.len), .little);
                pos += 4;
                @memcpy(blob[pos..][0..si.key.len], si.key);
                pos += si.key.len;
                switch (si.entry) {
                    .value => |v| {
                        blob[pos] = 0; // tag = .value
                        pos += 1;
                        std.mem.writeInt(u32, blob[pos..][0..4], @intCast(v.len), .little);
                        pos += 4;
                        @memcpy(blob[pos..][0..v.len], v);
                        pos += v.len;
                    },
                    .tombstone => {
                        blob[pos] = 1; // tag = .tombstone
                        pos += 1;
                        std.mem.writeInt(u32, blob[pos..][0..4], 0, .little);
                        pos += 4;
                    },
                }
            }
        }
        std.debug.assert(pos == LAYER_BLOB_HEADER_SIZE + entries_bytes);

        // Trailer: SHA-256(header || entries).
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        sha.update(blob[0..pos]);
        sha.final(blob[pos..][0..32]);

        return blob;
    }

    /// Same computation as `hash`, but without the lock and without
    /// updating the cache — test introspection so callers can assert
    /// determinism without poking at the cache state. Always returns
    /// the canonical digest; redundant calls re-do the work.
    pub fn computeHashImmediate(self: *const Layer) [32]u8 {
        var sha = std.crypto.hash.sha2.Sha256.init(.{});

        const n = self.entries.count();
        if (n == 0) {
            var digest: [32]u8 = undefined;
            sha.final(&digest);
            return digest;
        }

        // Collect (key, entry) pairs into an indirect array so we can
        // sort them by key without touching the hashmap. Layer's
        // allocator owns the scratch; freed before return.
        const SortItem = struct {
            key: []const u8,
            entry: OverlayEntry,
        };
        const sorted = self.allocator.alloc(SortItem, n) catch
            @panic("OOM allocating sort scratch in Layer.computeHashImmediate");
        defer self.allocator.free(sorted);

        var i: usize = 0;
        var it = self.entries.iterator();
        while (it.next()) |e| : (i += 1) {
            sorted[i] = .{ .key = e.key_ptr.*, .entry = e.value_ptr.* };
        }

        const lessThan = struct {
            fn lt(_: void, a: SortItem, b: SortItem) bool {
                return std.mem.lessThan(u8, a.key, b.key);
            }
        }.lt;
        std.mem.sort(SortItem, sorted, {}, lessThan);

        var len_buf: [4]u8 = undefined;
        for (sorted) |si| {
            std.mem.writeInt(u32, &len_buf, @intCast(si.key.len), .little);
            sha.update(&len_buf);
            sha.update(si.key);
            switch (si.entry) {
                .value => |v| {
                    sha.update(&[_]u8{0}); // tag = .value
                    std.mem.writeInt(u32, &len_buf, @intCast(v.len), .little);
                    sha.update(&len_buf);
                    sha.update(v);
                },
                .tombstone => {
                    sha.update(&[_]u8{1}); // tag = .tombstone
                    std.mem.writeInt(u32, &len_buf, 0, .little);
                    // no value bytes
                },
            }
        }
        var digest: [32]u8 = undefined;
        sha.final(&digest);
        return digest;
    }

    /// Terminal mutation: transfer ownership of every key/value buffer
    /// from this layer into `dest`, draining the layer's entries map.
    /// Same semantics as `Overlay.moveInto` — this layer (the closer-
    /// to-cursor source) wins on key collision; `dest`'s prior value
    /// is freed. After the call this layer carries zero entries (and
    /// zero bytes); a subsequent `release` frees only the empty map
    /// and the struct itself.
    ///
    /// **Single-shot, terminal**: this is the only operation that
    /// mutates a sealed Layer. It is called once, at the "bless" step
    /// (Phase 2b: `Txn.commit` slow path → `main_overlay`), under the
    /// tenant lock that also serializes any reader. After the drain
    /// the Layer must not be read again — its contents are gone.
    /// Phase 2d retires this path entirely: by then the blessed slot
    /// is itself a Layer and `bless` is a pointer move.
    ///
    /// Panics on OOM growing `dest`'s map (same recovery model as
    /// the rest of `Overlay`).
    pub fn drainIntoOverlay(self: *Layer, dest: *Overlay) void {
        std.debug.assert(self.allocator.ptr == dest.allocator.ptr);
        var it = self.entries.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            const v = e.value_ptr.*;
            const src_v_bytes: usize = switch (v) {
                .value => |val| val.len,
                .tombstone => 0,
            };
            const gop = dest.entries.getOrPut(dest.allocator, k) catch
                @panic("OOM in Layer.drainIntoOverlay.getOrPut");
            if (gop.found_existing) {
                // dest already has this key. Free OUR key bytes (dest
                // keeps its own copy), free dest's prior value, install
                // our value.
                self.allocator.free(k);
                switch (gop.value_ptr.*) {
                    .value => |old| {
                        dest.bytes -= old.len;
                        dest.allocator.free(old);
                    },
                    .tombstone => {},
                }
                dest.bytes += src_v_bytes;
                gop.value_ptr.* = v;
            } else {
                // Transfer our key + value into dest verbatim.
                gop.key_ptr.* = k;
                gop.value_ptr.* = v;
                dest.bytes += k.len + src_v_bytes;
            }
        }
        self.entries.clearRetainingCapacity();
        self.bytes = 0;
    }
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

const testing = std.testing;

test "Overlay: put then get returns value" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    defer ov.lock.unlock();
    ov.putLocked("k", "v");
    const got = ov.getLocked("k").?;
    try testing.expectEqualStrings("v", got.value);
}

test "Overlay: put then put overwrites; old value freed" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    defer ov.lock.unlock();
    ov.putLocked("k", "v1");
    ov.putLocked("k", "v2");
    const got = ov.getLocked("k").?;
    try testing.expectEqualStrings("v2", got.value);
}

test "Overlay: tombstone after put marks deleted" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    defer ov.lock.unlock();
    ov.putLocked("k", "v");
    ov.tombstoneLocked("k");
    const got = ov.getLocked("k").?;
    try testing.expect(got == .tombstone);
}

test "Overlay: put after tombstone resurrects key" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    defer ov.lock.unlock();
    ov.tombstoneLocked("k");
    ov.putLocked("k", "v");
    const got = ov.getLocked("k").?;
    try testing.expectEqualStrings("v", got.value);
}

test "Overlay: missing key returns null" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    defer ov.lock.unlock();
    try testing.expect(ov.getLocked("absent") == null);
}

test "Overlay: clear frees everything" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    defer ov.lock.unlock();
    ov.putLocked("a", "1");
    ov.putLocked("b", "2");
    ov.tombstoneLocked("c");
    try testing.expectEqual(@as(usize, 3), ov.countLocked());
    ov.clear();
    try testing.expectEqual(@as(usize, 0), ov.countLocked());
    try testing.expect(ov.isEmptyLocked());
}

test "Overlay: many puts then clear (no leaks under GPA)" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    defer ov.lock.unlock();
    var i: u32 = 0;
    while (i < 100) : (i += 1) {
        var kb: [16]u8 = undefined;
        const k = try std.fmt.bufPrint(&kb, "key{d}", .{i});
        var vb: [16]u8 = undefined;
        const v = try std.fmt.bufPrint(&vb, "value{d}", .{i});
        ov.putLocked(k, v);
    }
    try testing.expectEqual(@as(usize, 100), ov.countLocked());
    ov.clear();
    try testing.expectEqual(@as(usize, 0), ov.countLocked());
}

// -----------------------------------------------------------------------------
// Layer tests (Phase 2a)
// -----------------------------------------------------------------------------

test "Layer: seal moves entries; source overlay becomes empty" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("a", "1");
    ov.putLocked("b", "2");
    ov.tombstoneLocked("c");
    const before_bytes = ov.bytes;
    const layer = ov.sealLocked(7);
    ov.lock.unlock();
    defer layer.release();

    try testing.expectEqual(@as(u64, 7), layer.id);
    try testing.expectEqual(@as(usize, 3), layer.count());
    try testing.expectEqual(before_bytes, layer.bytes);
    // Source overlay drained.
    ov.lock.lock();
    defer ov.lock.unlock();
    try testing.expect(ov.isEmptyLocked());
    try testing.expectEqual(@as(usize, 0), ov.bytes);
}

test "Layer: get returns value / tombstone / null" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("k", "v");
    ov.tombstoneLocked("dead");
    const layer = ov.sealLocked(1);
    ov.lock.unlock();
    defer layer.release();

    const v = layer.get("k").?;
    try testing.expectEqualStrings("v", v.value);

    const t = layer.get("dead").?;
    try testing.expect(t == .tombstone);

    try testing.expect(layer.get("missing") == null);
}

test "Layer: empty seal produces empty layer" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    const layer = ov.sealLocked(42);
    ov.lock.unlock();
    defer layer.release();
    try testing.expect(layer.isEmpty());
    try testing.expectEqual(@as(u64, 42), layer.id);
    try testing.expectEqual(@as(usize, 0), layer.bytes);
}

test "Layer: retain/release lifecycle frees on last drop" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("k", "v");
    const layer = ov.sealLocked(1);
    ov.lock.unlock();

    // Two extra refs: simulate a stack entry + an outstanding cursor.
    _ = layer.retain();
    _ = layer.retain();
    // Drop the original; layer still reachable through the other two
    // refs. `get` must keep working — data is alive.
    layer.release();
    try testing.expectEqualStrings("v", layer.get("k").?.value);

    layer.release();
    // Last release frees the layer; the testing allocator catches any
    // leak across the test's GPA tear-down.
    layer.release();
}

test "Layer: byte accounting transfers from overlay" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("aaa", "1234"); // key=3 + val=4 = 7
    ov.putLocked("bb", "55"); //    key=2 + val=2 = 4
    ov.tombstoneLocked("tt"); //   key=2 + val=0 = 2
    const expected: usize = 7 + 4 + 2;
    try testing.expectEqual(expected, ov.bytes);
    const layer = ov.sealLocked(0);
    ov.lock.unlock();
    defer layer.release();
    try testing.expectEqual(expected, layer.bytes);
}

test "Layer: drainIntoOverlay transfers entries; layer left empty" {
    var dest = Overlay.init(testing.allocator);
    defer dest.deinit();
    // Pre-populate dest with an entry that will collide AND one that
    // won't, to exercise both the override-and-free path and the
    // pure-transfer path.
    dest.lock.lock();
    dest.putLocked("collide", "old");
    dest.putLocked("other", "untouched");
    dest.lock.unlock();
    try testing.expectEqual(@as(usize, "collide".len + "old".len + "other".len + "untouched".len), dest.bytes);

    var src = Overlay.init(testing.allocator);
    defer src.deinit();
    src.lock.lock();
    src.putLocked("collide", "new"); // overrides dest
    src.putLocked("fresh", "v"); //    moves cleanly into dest
    src.tombstoneLocked("dead"); //    moves cleanly into dest
    const layer = src.sealLocked(99);
    src.lock.unlock();
    // Layer takes the win-on-collision semantics of Overlay.moveInto.
    dest.lock.lock();
    layer.drainIntoOverlay(&dest);
    dest.lock.unlock();
    defer layer.release(); // empty layer; release frees only struct + map

    try testing.expectEqual(@as(usize, 0), layer.count());
    try testing.expectEqual(@as(usize, 0), layer.bytes);
    // dest: "collide" overridden, "other" untouched, "fresh" + "dead" arrived.
    dest.lock.lock();
    defer dest.lock.unlock();
    try testing.expectEqualStrings("new", dest.getLocked("collide").?.value);
    try testing.expectEqualStrings("untouched", dest.getLocked("other").?.value);
    try testing.expectEqualStrings("v", dest.getLocked("fresh").?.value);
    try testing.expect(dest.getLocked("dead").? == .tombstone);
    // bytes: collide=7+3, other=5+9, fresh=5+1, dead=4 = 10+14+6+4 = 34
    try testing.expectEqual(@as(usize, 34), dest.bytes);
}

// ── Phase 2e.A: Layer.hash ────────────────────────────────────────────

test "Layer.hash: empty layer hashes to a well-defined, stable value" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    const layer = ov.sealLocked(0);
    ov.lock.unlock();
    defer layer.release();

    // SHA-256 of the empty byte stream — the canonical zero-entry
    // digest. This is a fixed constant; if the encoding ever
    // changes (a non-empty header / version byte / etc.), this test
    // fails loudly and reminds you to bump LAYER_BLOB_VERSION too.
    const empty_sha256 = [_]u8{
        0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14,
        0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
        0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c,
        0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
    };
    try testing.expectEqualSlices(u8, &empty_sha256, &layer.hash());
}

test "Layer.hash: insertion order does NOT affect the digest" {
    var a = Overlay.init(testing.allocator);
    defer a.deinit();
    a.lock.lock();
    a.putLocked("a", "1");
    a.putLocked("b", "2");
    a.putLocked("c", "3");
    a.tombstoneLocked("d");
    const la = a.sealLocked(0);
    a.lock.unlock();
    defer la.release();

    var b = Overlay.init(testing.allocator);
    defer b.deinit();
    b.lock.lock();
    // Same writes, scrambled insertion order.
    b.tombstoneLocked("d");
    b.putLocked("c", "3");
    b.putLocked("a", "1");
    b.putLocked("b", "2");
    const lb = b.sealLocked(0);
    b.lock.unlock();
    defer lb.release();

    try testing.expectEqualSlices(u8, &la.hash(), &lb.hash());
}

test "Layer.hash: layer_id does NOT affect the digest" {
    // Two Layers with identical entries but different ids must hash
    // the same — the tripwire compares *content*, not bookkeeping.
    var a = Overlay.init(testing.allocator);
    defer a.deinit();
    a.lock.lock();
    a.putLocked("k", "v");
    const la = a.sealLocked(0);
    a.lock.unlock();
    defer la.release();

    var b = Overlay.init(testing.allocator);
    defer b.deinit();
    b.lock.lock();
    b.putLocked("k", "v");
    const lb = b.sealLocked(99); // different id
    b.lock.unlock();
    defer lb.release();

    try testing.expectEqualSlices(u8, &la.hash(), &lb.hash());
}

test "Layer.hash: cached value matches computeHashImmediate" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("k1", "v1");
    ov.putLocked("k2", "v2");
    ov.tombstoneLocked("dead");
    const layer = ov.sealLocked(7);
    ov.lock.unlock();
    defer layer.release();

    const direct = layer.computeHashImmediate();
    const cached_first = layer.hash();
    const cached_second = layer.hash();
    try testing.expectEqualSlices(u8, &direct, &cached_first);
    try testing.expectEqualSlices(u8, &cached_first, &cached_second);
    // hash_ready must flip to true.
    try testing.expect(layer.hash_ready);
}

test "Layer.hash: tombstone and empty-value writes differ in the digest" {
    // `tombstone(k)` and `put(k, "")` look superficially similar but
    // are semantically distinct (delete vs zero-byte value). The
    // tag byte in the canonical encoding ensures their hashes diverge.
    var t = Overlay.init(testing.allocator);
    defer t.deinit();
    t.lock.lock();
    t.tombstoneLocked("k");
    const lt = t.sealLocked(0);
    t.lock.unlock();
    defer lt.release();

    var v = Overlay.init(testing.allocator);
    defer v.deinit();
    v.lock.lock();
    v.putLocked("k", "");
    const lv = v.sealLocked(0);
    v.lock.unlock();
    defer lv.release();

    try testing.expect(!std.mem.eql(u8, &lt.hash(), &lv.hash()));
}

// ── Phase 2e.B: Layer.serialize / deserializeLayer ────────────────────

fn sealHelper(ov: *Overlay, id: u64) *Layer {
    ov.lock.lock();
    defer ov.lock.unlock();
    return ov.sealLocked(id);
}

test "Layer.serialize: empty layer round-trips; deserialized hash matches" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    const layer = sealHelper(&ov, 7);
    defer layer.release();

    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    const round = try deserializeLayer(testing.allocator, blob);
    defer round.release();

    try testing.expectEqual(@as(u64, 7), round.id);
    try testing.expectEqual(@as(usize, 0), round.count());
    try testing.expectEqual(@as(usize, 0), round.bytes);
    try testing.expectEqualSlices(u8, &layer.hash(), &round.hash());
}

test "Layer.serialize: mixed put + tombstone round-trips with byte-identical hash" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("a", "1");
    ov.putLocked("bb", "22");
    ov.tombstoneLocked("c");
    ov.putLocked("dd", "");
    const layer = ov.sealLocked(42);
    ov.lock.unlock();
    defer layer.release();

    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    const round = try deserializeLayer(testing.allocator, blob);
    defer round.release();

    try testing.expectEqual(@as(u64, 42), round.id);
    try testing.expectEqual(@as(usize, 4), round.count());
    try testing.expectEqual(layer.bytes, round.bytes);

    // Each entry preserved with the right shape.
    try testing.expectEqualStrings("1", round.get("a").?.value);
    try testing.expectEqualStrings("22", round.get("bb").?.value);
    try testing.expect(round.get("c").? == .tombstone);
    try testing.expectEqualStrings("", round.get("dd").?.value);

    // Content hash survives the round trip.
    try testing.expectEqualSlices(u8, &layer.hash(), &round.hash());
}

test "Layer.serialize: byte-deterministic across insertion orders" {
    var a = Overlay.init(testing.allocator);
    defer a.deinit();
    a.lock.lock();
    a.putLocked("k1", "v1");
    a.putLocked("k2", "v2");
    a.tombstoneLocked("k3");
    const la = a.sealLocked(0);
    a.lock.unlock();
    defer la.release();

    var b = Overlay.init(testing.allocator);
    defer b.deinit();
    b.lock.lock();
    b.tombstoneLocked("k3");
    b.putLocked("k2", "v2");
    b.putLocked("k1", "v1");
    const lb = b.sealLocked(0);
    b.lock.unlock();
    defer lb.release();

    const blob_a = try la.serialize(testing.allocator);
    defer testing.allocator.free(blob_a);
    const blob_b = try lb.serialize(testing.allocator);
    defer testing.allocator.free(blob_b);
    try testing.expectEqualSlices(u8, blob_a, blob_b);
}

test "Layer.serialize: header magic + version are at known offsets" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    const layer = sealHelper(&ov, 0);
    defer layer.release();

    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    try testing.expectEqual(LAYER_BLOB_MAGIC, std.mem.readInt(u32, blob[0..4], .little));
    try testing.expectEqual(LAYER_BLOB_VERSION, blob[4]);
}

test "deserializeLayer: rejects truncated blob" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    const layer = sealHelper(&ov, 0);
    defer layer.release();
    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    // Truncate to one byte short of the header+trailer minimum.
    const short = blob[0 .. blob.len - 1];
    try testing.expectError(error.LayerBlobTruncated, deserializeLayer(testing.allocator, short));
}

test "deserializeLayer: rejects wrong magic" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    const layer = sealHelper(&ov, 0);
    defer layer.release();
    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    const tampered = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(tampered);
    tampered[0] ^= 0xFF;
    try testing.expectError(error.LayerBlobBadMagic, deserializeLayer(testing.allocator, tampered));
}

test "deserializeLayer: rejects unknown version" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    const layer = sealHelper(&ov, 0);
    defer layer.release();
    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    const tampered = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(tampered);
    tampered[4] = 99; // version byte
    try testing.expectError(error.LayerBlobUnsupportedVersion, deserializeLayer(testing.allocator, tampered));
}

test "deserializeLayer: rejects bit-flipped entry bytes via trailing hash" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("k", "v");
    const layer = ov.sealLocked(0);
    ov.lock.unlock();
    defer layer.release();

    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    // Flip one byte in the middle of the entry region (past header,
    // before trailer). Tampering this byte either changes the key/
    // value bytes (caught by trailer hash) or a length field
    // (caught by structural validation).
    const tampered = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(tampered);
    // The value 'v' lives somewhere in the body. Targeting a content
    // byte: header(25) + u32(key.len)(4) + key("k")(1) + tag(1) +
    // u32(val.len)(4) = 35, so byte 35 is the start of "v".
    tampered[35] ^= 0xFF;
    try testing.expectError(error.LayerBlobCorrupt, deserializeLayer(testing.allocator, tampered));
}

test "deserializeLayer: rejects bit-flipped header (layer_id) via trailing hash" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    const layer = sealHelper(&ov, 7);
    defer layer.release();

    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    // Flip a byte inside the layer_id field of the header. Content
    // hash unchanged, but the trailer (which covers the header) is
    // now inconsistent.
    const tampered = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(tampered);
    tampered[5] ^= 0xFF; // first byte of the layer_id field
    try testing.expectError(error.LayerBlobCorrupt, deserializeLayer(testing.allocator, tampered));
}

test "deserializeLayer: rejects an invalid entry tag" {
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("k", "v");
    const layer = ov.sealLocked(0);
    ov.lock.unlock();
    defer layer.release();

    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);

    // Locate the tag byte: header(25) + u32 key.len(4) + "k"(1) = 30.
    // Set it to 7 (neither .value nor .tombstone) AND rebuild the
    // trailer so the structural error fires before the hash check.
    const tampered = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(tampered);
    tampered[30] = 7;
    const entries_end = tampered.len - LAYER_BLOB_TRAILER_SIZE;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    sha.update(tampered[0..entries_end]);
    sha.final(tampered[entries_end..][0..32]);
    try testing.expectError(error.LayerBlobBadTag, deserializeLayer(testing.allocator, tampered));
}

test "Layer.serialize → deserialize: content hash on the new Layer matches the original" {
    // Belt-and-braces: even after a full round trip through bytes,
    // the lazily-computed content hash on the new Layer must equal
    // the original's. Pins the "Layer.hash is a pure function of
    // entries (not of identity / refcount / mutex state)" invariant.
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("aa", "11");
    ov.putLocked("bb", "22");
    ov.tombstoneLocked("zz");
    const layer = ov.sealLocked(123);
    ov.lock.unlock();
    defer layer.release();

    const original_hash = layer.hash();

    const blob = try layer.serialize(testing.allocator);
    defer testing.allocator.free(blob);
    const round = try deserializeLayer(testing.allocator, blob);
    defer round.release();

    try testing.expectEqualSlices(u8, &original_hash, &round.hash());
}

test "Layer.hash: different content produces different digests" {
    var a = Overlay.init(testing.allocator);
    defer a.deinit();
    a.lock.lock();
    a.putLocked("k", "v1");
    const la = a.sealLocked(0);
    a.lock.unlock();
    defer la.release();

    var b = Overlay.init(testing.allocator);
    defer b.deinit();
    b.lock.lock();
    b.putLocked("k", "v2");
    const lb = b.sealLocked(0);
    b.lock.unlock();
    defer lb.release();

    try testing.expect(!std.mem.eql(u8, &la.hash(), &lb.hash()));
}

test "Layer: overlay reusable after seal (next round writes fresh)" {
    // The intended Phase-2b cadence: seal → reuse Overlay for the next
    // round's writes. Verify the source struct is in a clean state for
    // a follow-up put.
    var ov = Overlay.init(testing.allocator);
    defer ov.deinit();
    ov.lock.lock();
    ov.putLocked("k1", "v1");
    const l1 = ov.sealLocked(1);
    ov.putLocked("k2", "v2");
    const l2 = ov.sealLocked(2);
    ov.lock.unlock();
    defer l1.release();
    defer l2.release();

    try testing.expectEqualStrings("v1", l1.get("k1").?.value);
    try testing.expect(l1.get("k2") == null);
    try testing.expectEqualStrings("v2", l2.get("k2").?.value);
    try testing.expect(l2.get("k1") == null);
}
