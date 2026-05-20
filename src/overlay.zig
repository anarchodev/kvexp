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
