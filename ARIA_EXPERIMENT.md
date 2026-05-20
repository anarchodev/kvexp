# Aria / delta-layer experiment

> **Status: speculative design, not a commitment.** This is the writeup of a
> design-discussion exercise. Nothing here is benchmarked. The honest-cost and
> open-seam sections are load-bearing — read them before writing code.

## One-sentence shape

Raft agrees on **bags of intents (HTTP requests + a determinism envelope)**;
every replica deterministically drains each bag via emergent Aria rounds;
speculation hides the drain behind the raft round-trip; the per-tenant overlay
becomes a **stack of immutable per-round delta layers** where a snapshot is just
a cursor.

This is a different system from today's kvexp. It is written down to try, not
because the current design is wrong.

## Why this, and why Aria not TicToc

kvexp already has a sequencer: the raft log. Any concurrency-control scheme
grafted on must stay deterministic on replay or its decision must be logged.
That splits the design space along one fault line:

```
before / after the log
  = log the answer / log the question
  = nondeterministic / deterministic decision
  = passive / active replication
```

- **TicToc** keys its commit decision on concurrent (wall-clock) timestamps →
  not reproducible on followers → must be decided once on the leader and the
  **effect** (write-set) logged. This is essentially what kvexp does today
  (chain + lease resolve on the leader; the log carries effects).
- **Aria** keys its decision on (ordered intents, prior snapshot) → a pure
  function of logged inputs → every replica recomputes the identical
  commit/abort set with nothing extra logged. The log carries the **question**.

Adopting Aria is therefore not a feature add — it crosses that fault line
wholesale. That is why it is an experiment on a branch.

**The CC algorithm is downstream of this axis, not an independent lever.**
Because the leader speculatively executes the round in *either* design
(outcome-logging needs pre-propose execution to know the write-set;
intent-logging uses speculation for latency hiding), running the handlers
dominates and the CC algorithm's own cost (TicToc timestamp validation vs Aria
WAW/RAW resolution) is noise beside it. You do not choose TicToc vs Aria on
performance. You choose the log-content axis; the CC *family* falls out of it
(outcome → any CC, even nondeterministic; intent → forced deterministic /
Aria-family). "Aria vs TicToc" is a non-question settled implicitly by the
axis below.

## The deterministic-DB sequencer note

The deterministic-DB literature treats the sequencer as the bottleneck and has
no clean, transparent, durable answer for **sharding** it. That problem is
*created by cross-shard transactions* — Calvin/SLOG/Detock pay a deterministic
merge (epoch barrier / home regions / dependency graph) precisely because a
transaction can span shards. kvexp forbids cross-tenant transactions, so the
hard problem **does not exist here**: per-tenant shards are independent serial
logs; there is no global order to merge. The remaining concern is intra-shard
(single hot tenant) throughput, which the bag design below addresses.

Corollary: Calvin's *fixed epoch* is a coordination artifact (independent
sequencers must agree on batch boundaries without talking). kvexp's bag boundary
is a logged, uncoordinated leader policy, so it can be **demand-adaptive**
instead of a fixed clock. "Epoch length" stops being a global scalar and becomes
a per-tenant control policy.

## The pipeline

1. Leader assembles a **bag**: requests accumulated since the last propose, in a
   chosen order (`tid` = position). When to cut the bag is an adaptive leader
   policy (count / bytes / backpressure), not a fixed epoch.
2. Leader **speculatively drains** the bag on N workers against the speculative
   snapshot (see data model). Each handler is a pure
   `(request, snapshot) -> (writes, responses, outbox-cmds)`; it writes to a
   private buffer.
3. Drain = emergent Aria rounds over the **closed bag**: execute not-yet-
   committed intents in parallel against the current snapshot; deterministic
   resolution (WAW vs smaller tid → abort; RAW ∧ WAR → abort, optional
   deterministic reorder to cut aborts); survivors form a delta layer; the
   snapshot advances; aborted intents fall to the next internal round. Repeat
   until the bag is drained.
4. Leader **proposes only inputs**: the requests + envelope (logical timestamp,
   random seed, deterministic scheduler feedback). Never the write-sets.
5. On raft commit of the propose **and its entire speculative prefix**, release
   the buffered responses and let the dispatcher act. On divergence, drop the
   speculative suffix and re-derive from the committed log. (This is today's
   cascade-rollback machinery, repurposed per-propose.)
6. Followers run step 3 authoritatively at apply; they have no buffer to
   release. Leader's speculative result == authoritative result *by
   construction* iff bag/order/envelope/snapshot match — which the interlock in
   step 5 guarantees.

### Guaranteed termination (the starvation fallback, for free)

A closed finite bag strictly shrinks each round: the globally-smallest-tid
intent in any round cannot abort (no smaller tid for WAW/RAW), so every round
commits ≥1 intent. The bag drains in ≤ N rounds for N intents, degrading
gracefully to serial in the all-conflict limit. Contention costs CPU rounds
*inside one already-committed propose*, never extra raft round-trips, and never
cross-raft starvation.

### Deterministic feedback scheduler

The drain produces a deterministic contention map (who aborted, drain depth, hot
keys) as a free byproduct — identical on every replica. Feed it forward to order
the next bag. Logged in the envelope **not** for this round's correctness
(order is already pinned by `tid`) but so scheduler state is a deterministic
function of the log: a failover leader continues identically, and replay
reproduces the latency/contention profile. Install **deterministic aging**
(re-entering intents get tid promotion ∝ abort count) to upgrade the bag-level
termination bound to a per-intent drain-depth bound. The scheduler's true
objective is *minimizing total deterministic re-execution work*; fairness and
tail latency are constraints. Stability of this feedback loop is open
(control-theory problem, not a correctness one).

## Data model: immutable per-round delta layers

The per-tenant overlay becomes a versioned stack of **immutable per-round delta
layers** over the LMDB base. The keystone identity:

```
S_R = S_{R-1} ⊕ L_R          (L_R = round R's survivor write-set)
```

- A **snapshot is a cursor**, not a materialized copy: "top visible layer = L_k".
  Aria's "round R reads S_{R-1}" = hand workers a cursor pinned one layer below
  the layer their round is building. Snapshot isolation = a layer-visibility
  cutoff. Round boundary = version boundary (coarse on purpose → cheap).
- The overlay can only be populated **after conflict resolution** of a round
  (survivors unknown until then), as one batched merge of N private buffers.
  The unit of installation is the *round*, not the transaction → no concurrent
  mutable map needed; layer construction itself parallelizes (partition survivor
  keys by hash); the only serial step is an O(1) splice.

### What this unifies

One stack, four verbs (splice / bless / drop / fold):

- speculative round output  = append unblessed layer
- raft commit               = bless a prefix (moves a pointer, zero data move)
- rollback interlock        = drop the unblessed suffix (pointer down)
- OCC merge                 = construct the layer
- durabilize handoff        = fold oldest blessed layers into LMDB, drop them
- `draining_overlay` trick  = structural (layer stays in read walk until LMDB
                              confirms), no special case
- snapshot isolation / MVCC = the cursor

It also makes CLAUDE.md's "checkpointed materialization of the applied raft
prefix" a **literal structural equivalence**: `L_R` ≡ effect of raft round R;
LMDB ≡ fold of prefix `[0, durable_floor)`; live stack ≡ fold of
`(durable_floor, applied_head]`; snapshot ≡ cursor at a raft index. Blessed
prefix == the raft log materialized; unblessed tip == tentative continuation.

## The effect model (Elm Cmd / transactional outbox)

Handlers stay pure. Effects are emitted as **outbox commands in the write-set**,
so they install exactly once (only the committing round's write-set lands;
abort-retry multiplicity is absorbed). A single stateless, logicless
**dispatcher** reads *committed* outbox rows (gated by the same speculation
interlock — nothing speculative escapes, not responses, not effects), performs
the effect once (idempotency key = deterministic outbox id), and submits the
**result as a new request** back into the pipeline.

Determinism boundary, finally located: **the dispatcher's submit of the result
request**. Before it, nondeterministic and off-path; after it, fully
deterministic and replay-closed (replay reproduces consequences without
re-performing calls).

Exactly-once decomposition:
- outbox write: exactly-once (deterministic SM)
- effect execution: **at-least-once** (dispatcher can crash mid-call —
  irreducible; the world is not transactional)
- result observation: exactly-once (ingest dedupes on the deterministic
  outbox id)

### Cross-tenant: TCC on top (deliberately outside the deterministic core)

Cross-tenant atomicity is **not** a property of the core and is not pursued via
a deterministic global sequencer (the Calvin/SLOG research line). It is handled
by a **TCC (Try-Confirm-Cancel) coordinator layered on top** — which is not a
new mechanism but the saga/outbox boundary above, *instantiated*:

- Try / Confirm / Cancel are each **ordinary per-tenant logged intents**. A
  store neither knows nor cares they belong to a cross-tenant saga: Try writes a
  tentative reservation, Confirm promotes it, Cancel compensates.
- The coordinator is a saga orchestrator on the **non-deterministic side**,
  talking to each store only through the outbox/result-intent boundary.
- **Load-bearing constraint:** the coordinator interacts with a store *only*
  through logged intents — never a side channel into execution. This is the
  dispatcher's determinism-boundary discipline reused, and it is what keeps each
  tenant an independently replayable, replica-deterministic SM *even though the
  saga spanning them is not*. Per-tenant determinism is preserved precisely
  because the coordinator's nondeterminism (race outcome, crashes, retries) is
  laundered into each tenant's log as ordinary Try/Confirm/Cancel intents.

**Recorded trade:** this gives up cross-tenant *serializability* (a visible
window of Try'd-but-not-Confirmed state) and buys back *atomicity* (all-or-
nothing via reservations), not isolation. Deliberate: cross-tenant is the rare
exception, not the hot path. The "sagas, not transactions" honest-cost is
exactly the semantics being accepted.

Bonus from the substrate: TCC participants are durable, replicated,
replay-closed SMs, so reservations are deterministically durable, Confirm/Cancel
are idempotent by construction (dedupe on saga/branch id), and the coordinator
recovers by replaying its own intent stream — the exactly-once decomposition
above covers its delivery for free. Properties a typical TCC deployment
hand-builds fall out of the substrate.

## Deterministic side-artifacts: seeking, cadence, compaction

Everything reconstructable from the intent log is a **memoized pure function of
a log prefix**: leaderless, regenerable, byte-identical on every replica, never
shipped through raft (consensus is for inputs; these are functions of inputs
already agreed). They add **no information** — they bound **reconstruction
latency**. This is a (lossless) video codec, exactly:

| codec | here |
|---|---|
| I-frame / keyframe | **state checkpoint** (delta-layer fold) — self-contained, replay starts cold here |
| P-frame | **intent log entry** — forward-predicted delta, meaningless without a preceding keyframe |
| GOP size | checkpoint cadence — bounds worst-case forward-replay to reach any point |
| cached region-of-interest extract | **per-request read-set tape** — random-access when present, else reconstructed by seeking to nearest keyframe + decoding forward capturing T's reads |
| sync-sample / seek index (`stss`) | **materialization manifest** — round-range → {checkpoint, tape segment, hash} |

Caveat: lossless and causally (not merely predictively) dependent — the analogy
is about seek-cost *structure*, not fidelity; every seek lands bit-identical.

**Three artifacts, one mechanism:** delta-fold → recovery checkpoint (state);
per-request read set → hermetic replay tape (debug/sim); read-set hash →
divergence tripwire (audit; replicas cross-check hashes, detect divergence
without shipping state).

### Cadence, manifest, compaction coupling

Persistence cadence is decoupled from rounds (buffer many rounds, flush segments
on size/time/backpressure). Adaptive checkpointing is the scene-cut analog:
checkpoint when accumulated delta exceeds a threshold, not on a fixed interval —
idle tenants get sparse keyframes, a burst tenant gets one right after the
burst.

Each artifact is a **log-archival consumer with a durable frontier**. Raft
intent-log compaction = discarding P-frames, and you can only discard up to a
retained keyframe:

```
C_safe = min(
  durable_state_checkpoint_round,   // MANDATORY — raft correctness/recovery
  durable_tape_frontier,            // POLICY — only if unbounded historical replay promised
  durable_tripwire_frontier         // POLICY — only if audit must cover that prefix
)
```

The state-checkpoint gate is **correctness** (raft cannot recover without it).
Tape/tripwire gates are **feature/policy** — losing them loses replay/audit
coverage, system stays correct. Coupling a non-correctness consumer to the
correctness-critical frontier is the trap: a stuck tape archiver stalls
compaction and turns a debug-archival failure into an unbounded-log-growth
incident. Choose explicitly: **slot semantics** (durability strictly gates
compaction; replay guaranteed; stuck archiver can fill disk) vs **retention
semantics** (compaction overrides past a max log size/age; cluster always safe;
"replay any request *ever*" becomes "within the retention window"). Equivalent
correctness fallback: retain *either* the tape *or* (intents + a checkpoint old
enough to forward-replay to it) — tape-gates-compaction is just the cheapest
sufficient policy, not the only one.

### The simulator (faithful + counterfactual replay)

Client-side substrate: run the pure handler against an input environment. One
operation, three provenances — **recorded** (canonical tape), **fabricated**
(counterfactual), **generated** (fuzz/property test). Purity is what makes all
three exact rather than best-effort; replay-closed ⇒ tape-sufficient (effect
results are already folded into the read set as ordinary recorded reads, so
effectful sagas replay without re-calling the world).

Tape completeness: `request + envelope + read set`, recording observed
*value-or-absence* (negative reads are load-bearing); scans must capture the
range incl. gaps (the tape-fattening case). Mock completeness mirrors it: must
mock the envelope (clock/seed) too; absent-vs-present-null distinguished;
unspecified-key policy is itself a counterfactual choice — surface it, never
silently default. Synthetic tapes carry **provenance** ("hypothetical" vs
"derived from prefix P") or they poison the tripwire stream.

Both tiers honor the serializable abstraction; abort/retry is hidden plumbing in
both and never surfaced to the developer (the OCC machinery exists precisely to
let code be reasoned about as if serialized). The *only* residual boundary is
**who selects the read values**:

- **Tier 1 — client mock:** the serialized view *you specify*. Exact, offline,
  leaderless; also the test/fuzz harness. Answers "what does this request do
  under these inputs."
- **Tier 2 — sandbox forward-replay:** the serialized view the *system derives*
  — fork the delta-stack at R, inject the change as a synthetic layer, replay
  the intent suffix; recomputes ripple *and* the serialization the perturbed
  conflict graph yields. Still one exact deterministic answer.

The closed bag is the unifying cut. A **closed GOP** has no inter-GOP
prediction → independently decodable, the canonical seek point. The closed bag
(derived for starvation-freedom: smallest tid always commits → bag shrinks →
bounded internal rounds) *is* a closed GOP: intra-bag the canonical tape can't
finalize until the round resolves (WAR ranges over higher tids — the B-frame
analog), across bag boundaries no prediction at all. The same property delivers
bounded-retry liveness **and** seekability; the bag boundary is the natural
keyframe / checkpoint / compaction frontier.

## The real decision: active vs passive replication

Given speculation runs regardless (above), the *only* decision that matters is
the log-content axis — and it is exactly the classic active-vs-passive
replication tradeoff, not a free lunch in either direction:

- **Outcome / passive (kvexp today).** Followers just **apply writes**:
  O(write-set) byte application, no handler execution, no CC, no snapshot
  machinery, and they *cannot* diverge because they run no logic. Catch-up and
  state transfer are cheap (applying a write log ≫ faster than re-executing
  handlers); the follower path is tiny and hard to get wrong.
  *Costs:* O(write-set) logs, no replayable workload trace, and speculation is
  **correctness-critical** — the logged write-set *is* the speculative result,
  so a speculation bug corrupts state everywhere.
- **Intent / active.** Tiny O(request) logs, replay-closed log, speculation
  demoted to a **pure optimization** (truth is independently re-derivable), the
  outbox model.
  *Costs:* **every replica re-executes every handler** — N replicas = N× the
  compute for the same throughput; the purity precondition must hold on *every*
  node; the full deterministic machinery lives everywhere, not just the leader.

There is no quadrant with both cheap followers *and* speculation-not-
correctness-critical: they are opposite ends of this one axis. Outcome-logging
buys follower cheapness by putting the speculative computation on the critical
path of truth; intent-logging buys speculation safety and tiny logs by making
every follower pay the compute.

### The (secondary) concurrency-model axis

Orthogonal to the above, and the *only* axis that touches the contention curve:
per-tenant serial ↔ deterministic OCC. For the stated workload (10k mostly-idle
tenants, hot-tenant intra-tenant write parallelism an *explicit non-goal*),
**intent-log + serial** captures the active-side robustness wins with zero abort
tax and contention immunity. Full OCC earns its cost only when a hot,
**low-conflict, high-concurrency** single tenant is a real target — at which
point it wins on *both* throughput and tail latency (serial's hidden cost under
concurrency is queueing latency), and it drags in the delta-layer overlay
rewrite as a hard dependency.

Net: the decision is *which replication style*, not *which CC algorithm*.
Everything else — abort curves, TicToc/Aria specifics, the OCC axis — is
downstream of that one choice.

## API surface / abstraction boundary

Preserve the taste the current API already got right: kvexp exposes
**mechanism**, the caller owns **policy**, the intended usage is a **recipe**
(like "speculative apply" today), not baked in. Just move the boundary to where
the new model's policy lives: OCC, bag formation, and I-frame persistence are
all the caller's.

Two reframings are the heart of it; the rest is nouns and verbs.

1. **No speculative `put`.** kvexp does not execute intents — the caller's
   handler does. The write primitive is *execute handlers against a cursor into
   private buffers, then seal*. kvexp owns the seal (atomic, ordered, into one
   immutable layer); the caller owns execution. `get` survives via a cursor.
2. **`durabilize` factors into `bless` + `fold`.** The old call conflated *make
   authoritative* (cheap pointer move, on raft commit) with *make durable*
   (LMDB write, on cadence). The layer model separates them; the caller controls
   each independently. The new API is `durabilize`, correctly factored.

```
// Read — cursor IS the snapshot (snapshot-as-position)
manifest.cursorAt(tenant, layer|raftIdx) -> Cursor
cursor.get(key) -> ?value
cursor.withReadSetCapture()        // opt-in/round; cost = every get logged;
                                   // records value-or-ABSENT; mechanism only

// Write — execute-then-seal
roundCtx(tenant) -> Round          // per-tenant round scope (see lease note)
round.buffer() -> WriteBuffer      // one private buffer per intent
round.seal(orderedSurvivorBuffers) -> Layer   // caller's OCC already chose
                                              // survivors+order; kvexp merges

// Four stack verbs (bless/drop/fold = durabilize, factored)
stack.splice(Layer)        // append unblessed (seal output, speculative tip)
stack.bless(upToLayer)     // authoritative — on raft commit
stack.drop(fromLayer)      // discard unblessed suffix — on raft divergence
stack.fold(upToLayer)      // compact blessed layers into LMDB — on cadence

// Artifacts — kvexp produces bytes; caller owns their fate (no external I/O)
stack.serialize(from,to,envelope) -> blob   // an I-frame
manifest.loadIFrame(blob) -> base
stack.layerHash(Layer) -> digest            // tripwire artifact
stack.tape(round,request,envelope) -> blob  // per-request read-set tape
stack.index() -> [{layerRange,raftIdxRange,hash}]   // the sync/seek table
```

- **OCC lives caller-side.** kvexp returns captured read-sets and accepts an
  ordered survivor list into `seal`. Conflict rule / reorder / aging / bag-cut
  are the caller's. Ship the Aria rule as an *optional* `occ` helper on top of
  these primitives, never in core.
- **I-frame persistence lives caller-side.** kvexp produces blob + hash + index,
  deterministic and content-addressable; never does external I/O (an effect,
  off the determinism oasis). Caller owns cadence, destination, and the
  slot-vs-retention coupling to compaction.
- **Lease fate (why this is incremental).** Serial variant (step 1): the
  per-tenant lease is *unchanged*; the only API delta is execute-then-seal vs
  `put` and bless+fold vs `durabilize` — a small mechanical migration with the
  shape already liked. OCC variant: the lease stops being a mutex and becomes
  `roundCtx`, a round *scope*, not serialization. The abstraction widens
  incrementally over the same nouns.

Recipe (README, analog of today's speculative-apply block):

```
cur = cursorAt(tenant, head).withReadSetCapture()
for intent in bag:  buf[i] = run_handler(intent, cur, round.buffer())
survivors = caller_OCC(readsets, buffers)          # caller policy
L = round.seal(survivors); stack.splice(L)         # speculative tip
propose(bag, envelope)                              # caller's raft
on commit:  stack.bless(L); maybe fold(...); maybe persist serialize()/index()
on diverge: stack.drop(L)
```

One-line boundary: **kvexp owns the deterministic layered substrate (cursors,
seal, the four verbs, artifact bytes + index); the caller owns execution, OCC,
bag/ordering, raft, and persistence.** Same mechanism-vs-policy line as today,
moved to where the new policy is.

### Resolve must support re-execution, not just reorder (soundness)

Deterministic OCC is not one shape. Three families:

- **A — execute once, then reorder/select.** Aria main path: reorder a
  serialization order over already-computed read/write sets; losers abort to the
  next round. Buffer contents never change.
- **B — pre-assign version order, execute once with dependency-wait.** Bohm,
  Caracal. A deterministic pass decides per-record version producers *before*
  execution; readers block until their assigned version is produced. Requires
  write sets known a priori.
- **C — execute, then deterministically re-run a conflicting subset.** Aria's
  *fallback* (Calvin-like re-execution of the conflicting subset under high
  abort rate); Calvin **OLLP** (reconnaissance run → execute → restart on
  changed access set).

**Soundness condition (the reason this matters):** a buffer was computed against
the frozen S_{R-1}. If resolution serializes a survivor's write to key `k`
before txn T and T read `k`, T's buffer is *stale*. Applying it as-is is wrong.
The OCC rule has only two sound moves — **abort** T (Aria's RAW∧WAR is exactly
"this buffer is now invalid"), or **re-run** T against the post-write value. An
API that can only select/order fixed buffers is therefore not just restrictive,
it is subtly **unsound** in the general case (it forces abort-every-RAW or
apply-stale).

Consequence: **re-execution against an advanced cursor must be a first-class
move in `resolve`, not an afterthought.** It already is — the internal-round
inner loop (round R+1 re-executes the not-yet-committed subset against the
cursor pinned at L_R) is exactly that move. Reorder-only / re-run-subset /
abort-to-next-round are three *policies* over one mechanism; A and C are both
just policies the caller picks. So `seal(orderedSurvivors)` must not be the only
resolve-side primitive — the round must expose mid-resolve re-execution, stated
explicitly so nobody builds the unsound selection-only version. Reorder-only is
the cheap fast path; re-run is the mandatory completeness path.

**B is out of scope, deliberately.** The substrate covers A and C cleanly but
cannot express B: B interleaves execution with a pre-decided version graph and
blocks readers mid-execution (a different, versioned/blocking read-path
contract; order decided *before* execution). B's precondition — statically known
write sets — does not hold for general Loop46 handlers (dependent reads); a
recon run to discover them is itself re-execution and collapses B toward C.
Excluding B is a conscious scoping decision recorded here, not an accident of
API shape.

## Related work / prior art

Headline: **every load-bearing piece has strong prior art — reassuring, not
deflating.** No part of this is conceptually unsound; the risk is integration
and the two `[SPIKE]`s. Novelty is the *combination* + one simplification.

| component | prior art | takeaway |
|---|---|---|
| intent-log + deterministic replica recompute (risky core) | Calvin (2012), Aria (VLDB'20), VoltDB/H-Store command logging, Fauna | not invented here — standing on Calvin/Aria. Calvin already strips system-time/RNG before logging; steal that discipline into `Envelope`. |
| deterministic OCC, execute→resolve→**re-execute** | Aria + Aria-Fallback, Bohm, Caracal, Lotus (VLDB'22, single-threaded multi-partition), Detock ('23), **Morty (EuroSys'23)** | Morty already does re-execution-as-first-class via continuations for dynamic-control-flow txns — closest to our resolve-soundness point. |
| speculative rounds + deferred reply + rollback-on-divergence | **Eve (OSDI'12)** execute-verify; Rex (EuroSys'14) execute-agree-follow | our `speculated→proposed→committed\|diverged` ≈ Eve's execute-verify; the deferred step-1.5 rollback path is what Eve worked out. |
| simulator / hermetic replay / counterfactual | **Eidetic/Arnold (OSDI'14)**; **R³ (VLDB'23)** record-replay-retroaction for DB-backed apps (DBOS/Apiary) | R³ is closest *in intent* but is an **interceptor over an existing DB**. Ours is *intrinsic*: the tape is a free byproduct of the determinism replication already requires — no interceptor, counterfactual = same engine forked at a keyframe. This is the defensible novelty; position against R³ explicitly. |
| determinism harness / DST | FoundationDB simulation, **TigerBeetle VOPR**, Antithesis, WarpStream | don't reinvent — copy the playbook (virtual clock, seeded RNG, single-threaded core, seed-based replay). |
| effect boundary (Elm/outbox, launder results back as intents) | Calvin/Rex "external reads → recorded inputs"; saga/outbox; event-sourcing/CQRS | good synthesis, not research — claim modestly. |
| delta-layer overlay (snapshot = cursor) | LSM + MVCC + copy-on-write persistent structures | standard pieces; only the *unification* into four verbs is the sliver. |
| multi-tenant, no cross-tenant txns | the field exists to solve cross-shard txns (Calvin→SLOG→Detock) | **the genuine angle**: dropping cross-tenant txns makes deterministic sequencing trivial and the tape natural. The literature pursues generality; we deliberately don't. |

Closest production system in spirit: **TigerBeetle** (deterministic,
VSR-replicated, single-threaded, LSM state machine) — a working existence proof
of most of step-1's engineering.

**Read before coding (exactly three):** Eve (speculation/rollback), Morty
(re-execution in resolve), TigerBeetle engineering (harness/DST). R³ + Eidetic
are the prior art to position the simulator feature against in any writeup.

Pointers: [Aria](https://pages.cs.wisc.edu/~yxy/pubs/aria.pdf) ·
[Calvin](https://www.mydistributed.systems/2020/08/calvin.html) ·
[Lotus](https://www.vldb.org/pvldb/vol15/p2939-zhou.pdf) ·
[Eidetic/Arnold](https://www.usenix.org/system/files/conference/osdi14/osdi14-paper-devecsery.pdf) ·
[R³](https://www.vldb.org/pvldb/vol16/p3085-li.pdf) ·
[DST overview](https://antithesis.com/docs/resources/deterministic_simulation_testing/) ·
[TigerBeetle](https://www.infoq.com/presentations/tigerbeetle/)

## Honest costs / open seams

- **N× follower compute.** Intent-logging makes every replica re-execute every
  handler — N× the compute for the same throughput, vs outcome-logging's
  O(write-set) follower apply. For CPU-heavy handlers this is the dominant cost
  of the active side and the strongest argument for staying passive. Given
  equal billing here on purpose.
- **Purity is load-bearing.** The envelope (timestamp/seed/feedback) closes
  nondeterminism *only for pure handlers*. The outbox model is what keeps it
  pure; if a handler ever does inline I/O the whole thing diverges replicas /
  double-fires. Loop46's functional model is the precondition, not a nicety.
- **Sagas, not transactions.** Any logic needing an external value is two
  deterministic transactions stitched by outbox + result intent. Not atomic
  across the call; intermediate state is visible; needs continuation/correlation
  state, timeouts, compensation. Deterministic guarantees are *per hop*; saga
  latency is necessarily outside the deterministic envelope (dominated by the
  external world). This is irreducible, not a flaw — but it is real design work
  living entirely on the non-deterministic side.
- **Read amplification.** Snapshot-as-cursor makes snapshots free to create but
  their **lifetime** the dominant operational concern: a cursor is a GC root
  pinning every delta layer behind it. Memory ceiling and compaction progress
  are governed by the **oldest live cursor**. The read-view-leak guard
  (force-release on commit/rollback/dropStore) graduates from hygiene to
  load-bearing. Compaction cadence vs read-amp vs memory is the new knob triad.
  Interacts with the parked batch-read-view (a parked view over a deepening
  stack still pays the per-layer walk).
- **Side-artifact ↔ compaction coupling.** If unbounded historical replay is
  promised, the tape archiver becomes a log-archival consumer that gates raft
  intent-log compaction (`C_safe` above). A stuck/slow archiver then turns a
  non-correctness debug feature into an unbounded-log-growth incident. The
  slot-vs-retention choice must be explicit and is an operational hazard, not a
  detail.
- **Feedback-loop stability.** The aging/ordering scheduler is a deterministic
  feedback controller. Determinism guarantees agreement, not fairness; the loop
  can deterministically (consistently, on every replica) starve a class or
  oscillate. Control-objective + stability is open.

## Suggested prototype order

1. **Intent-log + serial** first (top-right-ish: log requests, drain serially
   per tenant). Smallest step, isolates the log-content axis, captures payload /
   replay / speculation-de-risk wins, no OCC, no overlay rewrite. Validates the
   envelope + outbox + dispatcher + speculation interlock end to end.
2. **Delta-layer overlay** as a standalone refactor of the read/overlay path
   (snapshot = cursor; splice/bless/drop/fold). Independently testable against
   today's semantics.
3. **Deterministic OCC drain** on top, only once 1 and 2 are solid and only if
   the hot-low-conflict-high-concurrency tenant becomes a real goal.
4. **Feedback scheduler** last; it is an optimization, the protocol is correct
   without it.

Side-artifacts (checkpoint / tape / tripwire + manifest) come *with* step 1 —
the intent-log + serial variant already makes them regenerable pure functions,
and the simulator/tape is the standout product feature, so it is not deferred.
The compaction coupling and slot-vs-retention choice must be decided in step 1,
not bolted on later.

## Step-1 prototype specification (intent-log + serial)

Turns the principles above into a buildable contract. Two unknowns cannot be
closed by writing — they need a code/boundary action and are marked **[SPIKE]**.
Everything else is pinned here.

### Scope & stubs (the step-1 contract)

In: intent log (stub), concrete envelope, deterministic serial drain, read-set
capture, the determinism harness, outbox-as-write-set, `bless`/`fold` factoring,
side-artifact production (blob/hash/index). Stubbed: real raft → append-only
stub log (never diverges); OCC → serial (no resolve/abort); delta-layer overlay
→ reuse today's overlay, only split `durabilize`; dispatcher → in-proc sink;
rove/Loop46 handler → in-proc pure Zig shim.

### Envelope (pinned)

```
Envelope = {
  tenant_id : u64,
  tid       : u64,   // = stub-log index; the deterministic order/id
  logical_ts: u64,   // monotone, derived from tid/bag position — NOT wall clock
  seed      : u64,   // derived from (tid, tenant) — deterministic per intent
  // step-1: no captured-externals slot. Pure handlers only; any need for one
  // is a step->C/effect-model concern, explicitly out of step 1.
}
```

Injection rule (the load-bearing invariant): the handler receives a `Ctx` whose
`now()`/`rand()`/etc. read **only** from `Envelope`. Ambient clock/RNG/syscall
access is a purity violation the harness must *detect*, not merely discourage.
Invariant: handler output is a total function of `(request, cursor-observed
values, Envelope)`.

### Intent record (pinned)

```
Intent = { tenant_id, tid, request_bytes, envelope }
```

No read/write set in the log — those are derived. A *bag* is a contiguous run
of intents; step-1 bag boundary = explicit flush or fixed N (adaptive cut is
later). Nothing else is logged.

### Handler ABI — **[SPIKE 1] RESOLVED (strongly positive)**

Read of `~/src/rove` `src/js/dispatcher.zig`, `globals/kv.js`,
`src/tape/root.zig`, `docs/unified-effect-gating.md`. The candidate Zig
signature was the wrong abstraction: the handler is **JS bytecode**, the
contract is `Dispatcher.runOutcome` (`dispatcher.zig:362`):

```
runOutcome(kv: *KvStore, txn: *TrackedTxn, writeset: *WriteSet,
           bytecode, …, request: Request, budget: *Budget) -> RunOutcome
```

Handler = ES module, named export picked by name, JSON args, **return value =
response body**, status/headers via ambient `response` global. Effectively a
pure `(request, args, kv) -> value`. The mapping to the doc's model, and what
already exists in rove:

- **`WriteBuffer` already exists = `kv_mod.WriteSet`.** `kv.set/kv.delete` go
  through `txn` (local durability + undo) **AND** `writeset` (raft)
  (`dispatcher.zig:332-334`). Today rove proposes the **writeset** to raft —
  i.e., rove is *already* the doc's "outcome / passive" cell.
- **The determinism envelope already exists.** `Date.now`/`Math.random` are
  **overridden globals reseeded per request**; `Request` carries `prng_seed`
  and a pre-minted deterministic `request_id` (webhook/outbox ids =
  `sha256(request_id‖call_index)`, replay-stable) (`dispatcher.zig:121,136-150`).
  The doc's load-bearing "inject the envelope, forbid ambient clock/RNG" is
  production reality, not a thing to design.
- **The replay tape already exists.** `rove-tape` (`src/tape/root.zig`) captures
  per-channel non-determinism (`kv_tape`/`date_tape`/`math_random_tape`/
  `crypto_random_tape`/`module_tape`); instrumented globals record on capture
  and read-from-tape on replay; persisted via `TapeRefs.*_hex` or discarded.
  This **is** the doc's Tier-1 per-request hermetic replay — already built.
- **The speculation interlock is already designed.** `docs/unified-effect-
  gating.md` (effect buffering + one seq-keyed park + drain, gate on
  `committedSeq() >= seq`, discard on fault/timeout) is exactly the doc's
  "nothing speculative escapes until committed."
- **Batching exists** (savepoint-per-handler per tick, fsync amortized) and
  **cross-tenant is an explicit non-default path** (`platform.scope(id).kv`,
  separate `root_writeset`) — consistent with the TCC-on-top framing.
- `DetError` ≈ `DispatchError` (`JsException` / `Interrupted` CPU-budget).

**Scope refinement (the important consequence).** rove already implements:
the determinism capture, Tier-1 tape replay, *and* outcome-logging-to-raft. The
experiment therefore narrows precisely to **(a)** stop proposing the writeset;
propose the intent (request + the `prng_seed`/`request_id` rove already mints)
and re-derive the writeset on followers by re-running the deterministic handler
(the active-replication swap), and **(b)** the delta-layer overlay (step 2 — the
big rock per SPIKE 2). Everything the doc treated as load-bearing-and-unbuilt
(envelope injection, tape, effect gate) is already in rove. The harness still
gets built first as the oracle, but it now validates a swap on a substrate that
already captures the right things — not a green-field determinism contract.

### Determinism harness (the gate, build first)

Execute each intent twice, and on two simulated replicas; assert bit-identical
`(read_set, write_buffer, response, outbox)`. This is the doc's divergence
tripwire used as a test oracle from day one, and it doubles as the read-set /
tape capture mechanism (build once, reuse). **Nothing is built on top until the
harness is green for the stub handlers**, including an ambient-access probe that
fails a handler which reads a real clock/RNG.

### `bless` / `fold` vs the current overlay — **[SPIKE 2] RESOLVED (positive)**

Orientation read done: `manifest.zig` `durabilize` (795–943),
`Txn.commit`/`rollback` (1584–1701), `TenantState` (1052–1120), `overlay.zig`
(full). Findings, better than the doc feared:

- **The bless/fold split already physically exists — it is not a `durabilize`
  surgery.** "Make authoritative" today is **`Txn.commit` slow path**
  (`manifest.zig:1622` `Overlay.moveInto(&self.overlay, &ts.main_overlay)`), no
  LMDB. "Make durable" is **`durabilize` → LMDB** (878–921). So `bless` ≈ the
  existing commit→`main_overlay` move; `fold` ≈ `durabilize` *as-is*. The doc's
  framed risk ("does durabilize factor?") was mis-aimed: durabilize **is**
  fold and needs no split. What changes for step 1 is only *what feeds
  `main_overlay`* — the per-tenant **Txn chain** is replaced by **intent
  replay** into `main_overlay`; `durabilize`/`fold` stays essentially intact,
  including its desirable global-batch shape (one LMDB write txn across all
  tenants + watermark stamp at 915–919).
- **`draining_overlay` is a degenerate depth-1 layer stack.** The
  `main → draining → clear`-after-commit handoff (840–913, deferred clear
  850–859) is exactly the doc's "sealed layer stays in the read walk until the
  fold confirms, then drop" — confirmed real and working. The delta-layer model
  generalizes this from depth-1 to depth-N; it does not invent it.
- **`Overlay` is reusable unchanged as a single layer's contents** (key →
  value|tombstone, owns bytes, `moveInto` = ordered merge — `overlay.zig`
  48–194). Step 1 needs **no `Overlay` changes**: lease, `Overlay`, and
  `durabilize` shape are all reused. This confirms the doc's "step 1 = lease
  unchanged, small mechanical migration" claim against the code.
- **The genuine big rock is step 2, and it is correctly already a separate
  step.** The read walk is an ad-hoc 4-way sequence hand-coded in `Txn.get`
  (1251–1350) / `scanPrefix` (1350+) with `draining_overlay` special-cased — not
  a generic layer list. The immutable-stack + snapshot-as-cursor model means
  rewriting the read path, prefix cursor, `openSnapshot`, and the read-view
  machinery, and changing `Overlay` from mutable-`moveInto` to
  sealed-immutable-refcounted. Reachable, **not** a step-1 prerequisite, but the
  largest and most test-sensitive change in the program.
- **New small scoping item surfaced (not a blocker):** `Txn.commit`'s
  read-only + speculation-free **fast path** (1614–1619, with
  `canSkipRaftPropose`) lets a pure-read Txn skip raft entirely. Under
  intent-logging there is no per-Txn chain; this optimization must be
  consciously re-derived as "a pure-read intent is not logged/proposed" or
  explicitly dropped. Record as a step-1 design decision.
- **Recovery model is already raft-replay** (`durabilize` errdefer → `poison`,
  799–802) — fully compatible with intent-logging; no conflict.

Net: SPIKE 2 is positive. No risky `durabilize` rework; step 1 is a
feed-replacement + renaming over reused mechanism. The doc's step-2 estimate
(the layer-stack/read-path rewrite is the real cost) is confirmed accurate.

### Speculation interlock in the stub-log world

States per bag: `speculated → proposed → committed | diverged`. Response/outbox
release gated on `committed`. With the stub log there is no divergence, so
step-1 validates only the *happy path* of the interlock; the `diverged` →
drop-speculative-suffix path is step-1.5, when a real log is wired. State this
honestly — step 1 does not exercise rollback.

### Readiness gate ("comfortable to prototype" = all checked)

1. Determinism harness green on ≥ a handful of stub handlers, two replicas,
   including the ambient-access probe.
2. Envelope + Intent schema frozen (above) and `Ctx` injection enforced.
3. ~~**[SPIKE 1]** Handler ABI vs a real rove handler~~ **DONE** — resolved
   strongly positive: contract is `Dispatcher.runOutcome` + JS globals; the
   envelope, tape, and effect-gate already exist in rove (see resolved
   subsection). Experiment narrows to the active-replication swap + step-2.
4. ~~**[SPIKE 2]** `durabilize` → `bless`/`fold` factoring~~ **DONE** —
   resolved positive: no `durabilize` rework; step 1 is feed-replacement +
   renaming over reused mechanism.

1–2 are pure doc/spec and done here. **Both spikes are closed positive.** No
prototype blockers remain that are research questions. The next concrete action
is the determinism harness (oracle), then the writeset→intent propose swap in
rove’s dispatch path, with the delta-layer overlay (step 2) as the separately
scoped large refactor.

## Benchmark: JS-free substrate floor (`zig build bench`)

> **Location update (2026-05-20):** the OCC / Pool / scheduling benches
> moved to the sibling `aria` repo (`../aria/src/`). Run them with
> `cd ../aria && zig build bench`. Numbers and code are unchanged; only
> the file paths shifted. Inline pointers below still name the original
> kvexp file (kept for historical fidelity); the same identifiers now
> live in `aria/src/bench.zig`, `aria/src/occ.zig`,
> `aria/src/scheduling.zig`, `aria/src/coord.zig`.

`src/bench.zig` `benchIntentSerial` / `benchIntentDetCheck`: a pure-Zig
stand-in for the JS handler exercising execute→seal→bless over current kvexp
primitives. No raft, no JS, no delta-layers — isolates the cost of the *API
shape itself*. ReleaseFast, 1 tenant, in-memory `main_overlay`:

| scenario | ops/sec | p50 | p99 |
|---|---|---|---|
| `put+commit` (baseline: 1 blind put/txn) | 2.86M | 160ns | 1.94µs |
| `intent+seal` (rove shape: get→WriteBuffer→commit) | 2.44M | 340ns | 530ns |
| `intent+det-check` (run-twice + assert eq) | 1.99M | 430ns | 580ns |

Takeaways: (1) the execute→seal→bless shape expresses cleanly over current
primitives with **no new kvexp machinery** — running-code confirmation of
SPIKE 2. (2) API-shape overhead is near-zero: `intent+seal` does strictly more
work (a real RMW + a second write + the WriteBuffer indirection) than the blind
baseline yet runs ~0.85× with a *tighter* tail; the wrapper isn't the cost.
(3) The determinism tripwire (run-twice + byte-eq) costs ~0.8× — cheap enough
to leave on continuously as a test oracle, validating the harness-first plan;
it passed 100k intents with zero violations.

Caveat: this is the **substrate floor**, not end-to-end. Real throughput is
bounded by raft propose + QuickJS (both already in rove), not by this. The
value is the isolation: the API shape adds essentially nothing.

## OCC drain demo (runnable resolve-soundness proof)

`src/bench.zig` `occDrainDemo` (runs under `zig build bench`). Shows where the
platform author inserts OCC: one pure caller-side fn between execute and seal,
turning the flat loop into a round-drain. The handler is unchanged from the
non-OCC case — OCC is not in the handler and not in kvexp.

```zig
while (bag.len > 0) {
    for (bag) |it| out[i] = execute(it, frozen_snapshot);  // handler, pure
    resolve(bag) -> (survivors, aborted);                  // ← OCC: caller policy
    for survivors (tid order): seal(out);                  // = bless
    bag = aborted;                                         // re-execute next round
}
```

Asserted (panics on violation):

- **reorder-only is unsound** — applying all buffers in tid order gives
  `ctr = 1` for 8 RMWs (7 lost updates). The doc's resolve-soundness claim, as
  a wrong number.
- **resolve + re-execution is serializable** — `ctr = 8`.
- **closed-bag bound + contention cost** — all-conflict drains in *exactly*
  N=8 rounds (graceful degradation to serial), `36 = N(N+1)/2` executions =
  the work-amplification paid in CPU rounds inside one propose; every round
  commits exactly the smallest tid, bag strictly shrinks.
- **other end of the curve** — disjoint-key bag: 1 round, 8/8 commit, same
  code.

Scope: the `Committed` map stands in for the blessed layer stack (SPIKE 2
showed it exists). The demo isolates the OCC algorithm + insertion point and
the soundness/termination math; it does **not** exercise the real delta-layer
snapshot-as-cursor, raft, or speculative rounds (step-2, separately scoped).

## Aria-faithful fallback trigger (deterministic per-round gate)

`src/bench.zig` `occFallbackCompare` / `drainParallel(fb_threshold)`.
Corroborates the OCC-families "C" claim (Aria-Fallback) with a runnable,
faithful trigger rather than the earlier "fall back after first abort"
simplification.

Mechanism (faithful): every round, `abort_frac = aborted / round_size`
gates the deterministic-lock fallback (`abort_frac >= fb_threshold`).
`abort_frac` is a pure function of the reservation outcome → **identical
on every replica**, so the gate decision is itself replica-deterministic
— load-bearing: a wall-clock/timing trigger would break the
active-replication property the whole design rests on. The fallback
serializes the conflicting subset in **tid order** (not 2PL's wall-clock
order), executed once each. `fb_threshold` spans the regimes: 1.0 = never
(pure re-exec, since the smallest tid always commits so frac<1), 0.0 =
always, between = Aria adaptivity.

Result (N=128, 8t, 20µs, gate=0.9) — one untuned gate auto-picks the
better strategy per contention level with no workload hint:

| K | reexec | always-fb | Aria-gated | gate chose |
|---|---|---|---|---|
| 1 | 27.6ms / 8256 | 3.1ms / 255 | **3.1ms / 255** | fallback (9× win) |
| 4 | 6.9ms / 2112 | 3.0ms / 252 | **3.1ms / 252** | fallback (2.3×) |
| 16 | 1.94ms / 576 | 2.81ms / 240 | **2.03ms / 576** | stay optimistic |
| 64 | 0.72ms / 192 | 1.83ms / 192 | **0.70ms / 192** | stay optimistic |
| 128 | 0.52ms / 128 | 0.51ms | 0.51ms | no conflict |

At K=16 the gate runs 8 optimistic rounds and never trips (per-round
frac ≈0.85 < 0.9) — it visibly *decides not to* fall back, avoiding the
~40% regression always-fallback incurs there. All serializable
(`sum==N` asserted, ReleaseFast-safe).

Caveat: 0.9 is workload-tuned (work size / threads / conflict shape).
The **faithful, portable** part is the deterministic per-round gate; the
**constant is empirical**, exactly as the Aria paper states. A
production system would adapt the threshold off a deterministic signal
so it stays replica-safe.

## Spin barrier + lock-free reservation (no kernel sync on the hot path)

The Pool's round barrier was originally `std.Thread.Mutex` + `Condition` —
correct but pays a futex syscall per crossing. Replaced with a sense-reversing
**spin barrier** (Mellor-Crummey/Scott): per-caller local `bool`, an atomic
counter, and a release-store of a sense flag; last arriver resets the counter
and flips sense, others spin (with `pause` hint) on acquire-loads. Combined
with the lock-free `wres` reservation table (atomic-min stamps during execute,
parallel independent decide reads), **the entire OCC critical path is
syscall-free**.

Measured at 1ms work, N=64, W=8/16 (mutex→spin):

| K | 8t mutex | 8t spin | 16t mutex | 16t spin |
|---|---|---|---|---|
| 1 (all-conflict) | 7.00× | 7.19× | 11.43× | 12.96× |
| 4 | 7.49× | 7.54× | 11.29× | 13.51× |
| 16 | 7.86× | 7.84× | 13.85× | **15.72×** (98% eff) |
| 64 (no conflict, 1 round narrow) | 7.75× | 7.84× | 6.89× | **15.40×** (96% eff) |

K=64/16t (the worst case under mutex: 1-round narrow drain dominated by barrier
syscalls) jumps **6.89× → 15.40×**. K=16/16t hits **98% efficiency on 16 cores**.
This was confirmed by `perf record` showing zero pthread/futex/cond symbols
above the 0.2% reporting floor (~80% in `clock_gettime` vdso — the spin = work
budget). Caveat: spin barriers burn T−1 cores while waiting; fine at T ≤ cores,
catastrophic under oversubscription. The Pool would need a hybrid spin-then-
block for shared-core deployments.

## Work-knob curve: where the design is overhead-bound

Speedup at 8 threads, low contention, swept across handler work cost:

| handler work | 8t speedup | regime |
|---|---|---|
| 20 µs | ~5.5× | overhead-bound (barrier+atomic traffic dominate) |
| 100 µs | ~5.1× | overhead-bound |
| 1 ms | ~7.2× | knee — work starts dominating |
| 10 ms | ~7.9× | near-linear (sync amortized) |

Not strictly monotonic in fine increments: there's a **knee around ~1ms**.
Below it, fixed per-round cost (3 barrier crossings + per-round allocations)
flattens speedup at ~5×; at/above ~1ms, work dominates and speedup climbs
toward linear. This is honest Amdahl with a measurable break: the persistent-
pool design is near-linear *for handler costs ≥ ~1ms*, overhead-bound below.
A real Loop46 handler doing meaningful work (even just a few µs of compute
plus one logical KV op) sits comfortably above the knee.

## Multi-tenant scheduling: empirical decision tree

The benches collectively prove out the bag-formation policy from the API
section. The decision tree, in order:

1. **Default: compound-per-tenant.** One intent per tenant per tick, h=H,
   serial savepoint-style execution within. The Aria reservation table never
   trips (cross-tenant keys disjoint by architecture), drains in 1 round.
2. **Hot-tenant split** when `n_tenant ≥ W AND K_intra ≥ W AND T_active < W`.
3. **When splitting, pick N = W.** Smaller underutilizes workers; larger adds
   reservation traffic without benefit.
4. **Aria-faithful gate on by default** (`fb_threshold ≈ 0.9`). Zero cost
   when no conflict; recovers O(W²) → O(W) CPU when split was wrong.
5. **Prefix-peel: documented refinement only.** Implement on demand.

### #1 — compound-per-tenant is the right default

T=16, H=8, W=16, 1ms work, cross-tenant keys disjoint:

| | bag size | rounds | execs | wall | req/s |
|---|---|---|---|---|---|
| split (per-handler) | 128 | 8 | 576 | 64.26 ms | 1,992 |
| compound (per-tenant, h=H) | 16 | 1 | 16 | 28.56 ms | 4,481 |

2.2× faster wall, 36× less bag-level work. Aria machinery dormant.

### #2/#3 — hot-tenant split needs both H≥W and K_intra≥W

W=16, 1ms work, single tenant:

| H | compound (1 intent, h=H) | split-good (K_intra=W) | split-bad (K_intra=1) |
|---|---|---|---|
| 1 | 9.6 ms | 16.7 ms | 14.6 ms (noise) |
| 4 | 19.6 ms | 12.6 ms (1.6×) | 39.2 ms |
| 16 | 39.1 ms | **1.2 ms (34×)** | 16.3 ms |
| 64 | 64.2 ms | **10.2 ms (6.3×)** | 160.7 ms |

Split wins when both H and K_intra clear W (sweet spot at H=16). Without
diversity (`K_intra=1`), split is *strictly worse* than compound under
contention — the OCC machinery's worst-case workload.

### #4 — the gate handles "split was wrong" gracefully

N=8 chains × H=8 handlers, W=16, 1ms, four conflict scenarios:

```
                 chain-atomic(N=8)  chain-W(N=16)     chain-W+gate      prefix-peel
no conflict       8.16ms ex=  8     4.15ms ex= 16    4.16ms ex= 16     4.16ms ex= 64
p=0   (first)    64.22ms ex= 36   64.27ms ex=136   64.17ms ex= 31    20.22ms ex=288
p=H/2 (middle)   64.21ms ex= 36   64.29ms ex=136   64.16ms ex= 31    14.23ms ex=176
p=H-1 (last)     64.22ms ex= 36   64.27ms ex=136   64.21ms ex= 31    11.25ms ex= 92
```

Key reads:

- **chain-W vs chain-atomic at no-conflict (4.15 vs 8.16 ms):** the "free fix"
  — pick chain count = W and the no-conflict 2× win falls out automatically.
- **chain-W + gate vs chain-W under conflict (ex 31 vs 136):** the gate is
  per-tenant (each bag's drain has its own abort-fraction computation), trips
  in round 1 (`abort_frac = 15/16 = 0.9375 ≥ 0.9`), re-serializes the 15
  conflicting chains in tid order against the advancing committed state. **Same
  wall (~64ms — the inherent serial floor of "all writes to one key" is
  unbreakable), 4.4× less CPU work.**
- **Worst case ≡ 1 wasted parallel round.** If a split was the wrong call,
  the gate makes the recovery cost exactly one parallel-round-of-wasted-CPU
  on top of the serial floor. No worse than compounding from the start.
- **prefix-peel's win decomposes:** its no-conflict 2× = "the parallelism
  component," already captured for free by chain-W. The remaining 3.2–5.7×
  under conflict is the genuine prefix-recovery component, only meaningful
  in workloads where intra-chain conflict happens mid-or-late — which
  typically indicates the chain abstraction itself should be reconsidered.

### #5 — prefix-peel: documented, not implemented

Mechanism is faithful (composite tid `chain·CHAIN_STRIDE + pos`, cascade
from first failure within chain — Aria's WAW rule applied with the natural
tid order). Costs more reservation stamps + cascade pass. The workload where
it pays — long chains, low conflict rate, conflicts uniformly scattered — is
also the workload where chains aren't capturing real structural dependencies
and the more honest design is to split per-handler from the start. Keep the
knob; implement on demonstrated need.

## Architecture's sweet spot

Pulling the threads together, the realistic high-throughput workload — many
tenants, mostly reads, occasional non-conflicting writes — exercises *exactly*
the path the architecture is shaped for, and that path is **lock-free
end-to-end**:

- **Reads**: `Cursor.get` is a hashmap lookup against the frozen Committed
  layer; no reservation stamp, no atomic. Lock-free, scales with cores.
- **Writes**: per-tenant compound stamps one shard (cross-tenant disjoint by
  architecture). Lock-free atomic-min in `wres`. No collision under the default
  compound policy. Spin barrier separates phases, no syscalls.
- **Resolve**: each thread reads its own reservation outcomes in parallel.
  Deterministic, no thread-to-thread communication.
- **Seal**: O(round) serial apply to the layered overlay; immutable layer
  splice is O(1).

Profile evidence (1ms, 16 threads): `perf record` shows ~80% in
`clock_gettime` (vdso, the spin = handler work), ~5% in worker bookkeeping,
0% in any pthread/futex/cond/mutex symbol above the 0.2% reporting floor.
Per-round speedup: **15.72× on 16 cores (98% efficiency)** at K=N (no
intra-tenant conflict, the production-typical path).

**Worst-case bound**, recorded honestly: one tenant doing N=W concurrent
writes that all target the same key — the OCC pathology — costs exactly **one
wasted parallel round of CPU + a serial fallback**, same wall as compounding
the tenant in the first place. The Aria gate detects it deterministically; no
extra raft round-trips; no cross-tenant impact (each drain is its own gate);
no quadratic CPU blowup.

So the architecture's bill:

- **Common case** (mostly-reads, cross-tenant parallel, compound-per-tenant):
  near-linear scaling on cores, syscall-free, the Aria machinery is dormant.
- **Worst case** (split-then-all-conflict): bounded to 1 wasted parallel
  round; wall == serial floor; CPU == linear in N.

That bound is the point. The OCC machinery isn't a tax on the common path
(it's invisible there), and it isn't a trap on the pathological path
(bounded recovery). It just sits there until needed, then collapses the
pathology to the cheapest possible serial execution. That property — *invisible
overhead on the happy path, bounded cost in the worst case* — is what makes
the design suitable as a production substrate rather than just a research
artifact.

## Threading model: intra-drain vs cross-drain, and the signaling test

The bench measured *intra-drain* parallelism (one tenant's bag drained across W
workers — the spin barrier + reservation table + fallback machinery). It did
*not* exercise *cross-drain* parallelism, where many tenants' drains run
concurrently across workers. The production workload spends almost all its time
in the latter regime; the OCC machinery is invoked only when a single hot tenant
is `split`. So the *workers themselves* are the engine's primary concurrency
unit, and the OCC pool is just "those workers, mobilized briefly for a split."

### The unified worker model

```
Engine
├── N workers (== ncpus, persistent)
│
├── Each worker:
│   ├── its own io_uring (kernel distributes connections via SO_REUSEPORT)
│   ├── an MPSC inbound queue (other rings push tenant-routed requests here)
│   └── an SPSC outbound queue per other worker (responses route back)
│
├── Steady state: each worker reads its ring → routes requests by
│   home_worker(tenant) = hash(tenant_id) % N → home worker drains its queue,
│   running each tenant's compound serially → responses pushed back to origin
│   ring's outbound. **Compound per tenant uses one worker end-to-end; no
│   barrier, no reservation table, nothing concurrent.** Cross-tenant
│   parallelism = N independent worker streams.
│
└── Hot-tenant split: the leader's bag-builder logs a split intent; at apply,
    all N workers participate in the OCC drain (the bench's machinery). The
    workers ARE the Aria pool; no separate pool needed.
```

Determinism is preserved structurally: the compound-vs-split decision is in the
logged bag (leader-side bag-formation policy), so every replica makes the
identical decision; hot-detection on the leader can be heuristic without
breaking the SM.

### Signaling: how workers know "this tick is a split"

The bench measured three options for mode-switching between compound and split:

- **Scheme A (per-iter barrier + flag):** workers sync at every iteration,
  check a global flag, fan into split if set.
- **Scheme B-FIFO (in-band marker, queued to back):** split-marker pushed to
  the back of each worker's queue; workers see it after draining ahead-of-it
  items.
- **Scheme B-Priority (in-band marker, queued to front):** split-marker
  pushed to the *front* of each worker's queue; workers see it right after
  their currently-in-flight compound.

Results (N=16 workers, mutex+condvar MPSC queue):

```
steady-state (per-iter overhead, no splits):
  work= 10µs K=500   ideal=  5.00ms  A=3506ms (700×!)  B= 23.86ms (4.8×)
  work=100µs K=100   ideal= 10.00ms  A= 875ms ( 88×)   B= 46.93ms (4.7×)
  work=  1ms K= 30   ideal= 30.00ms  A= 318ms ( 11×)   B=132.86ms (4.4×)

mobilization (worst-worker time from inject → sense, 100µs work):
  A          4.5 ms
  B-FIFO    147   ms
  B-Priority 3   ms
```

Two unexpected findings, both useful:

1. **Scheme A is catastrophic.** I'd predicted ~1% overhead at 1ms work; the
   reality is **11× overhead at 1ms and 700× at 10µs.** Mechanism: per-iteration
   sync turns *worker-variance tail latency* into wall time on *every*
   iteration. The clean spin-barrier the OCC bench used is only fast because
   rounds are rare (one per drain, not per intent); per-intent sync is a
   different animal.
2. **Scheme B's overhead is variance, not sync.** B has 4-5× overhead too, but
   it's a *constant factor*, not work-scale-dependent — it's `max(worker_time) /
   ideal`, the slowest-of-16-workers tail. With B's lack of per-iter sync that
   variance amortizes into a constant factor; A's per-iter sync makes it
   compound. **B's variance is bounded; A's compounds.**

Mobilization: **B-Priority wins both axes** — its 3ms beats A's 4.5ms (bounded
by one in-flight compound rather than one barrier crossing under variance
amplification), and is 50× better than B-FIFO's 147ms (no queue-drain wait).

### Decision: B-Priority signaling

Production threading model uses Scheme B with priority-insert markers:

- **Steady state:** workers loop `{ pop, switch by item-type, execute, route
  response }`. No per-iteration sync, no global barrier. Cross-tenant
  parallelism falls out naturally.
- **Split (rare):** the leader's bag-builder pushes a `split_marker` to the
  *front* of every worker's queue, with a shared barrier handle. Each worker
  finishes its currently-in-flight compound (one compound's worth of latency),
  dequeues the marker, joins the barrier. Once all N arrive, the existing
  OCC machinery (parallel execute + reservation + cascade + seal) runs.
- **After split:** workers return to their independent queue-draining loops.

Mobilization latency bound: **at most one in-flight compound per worker**, which
for typical 1-ms-ish handler latencies is a few milliseconds. Other tenants pay
that bounded jitter when a split happens; in exchange the steady-state path is
free of any cross-worker synchronization.

### Honest caveats on the absolute numbers

The bench's overhead numbers (4-5× for B steady-state) are larger than my
back-of-envelope predicted (≈ 0% sync cost). Three reasons surfaced:

1. **Worker variance dominates** at the bench's load (16 fully-active threads
   on a 32-vCPU box with concurrent shell sessions). `max / mean` ≈ 4 for the
   slowest worker's finish time. Real production with CPU pinning, isolcpus,
   and RT priorities would compress this considerably.
2. **The mutex+condvar MPSC queue has measurable per-pop overhead.** A
   lock-free ring with `head`/`tail` atomics + per-slot ready flags + a separate
   priority slot would likely cut B's overhead, though the *qualitative*
   ordering (B-Priority < A < B-FIFO) is unchanged. Worth measuring; doesn't
   change the design conclusion.
3. **The QUALITATIVE story is the headline.** A's per-iter sync is
   structurally bad on multi-core hardware with realistic OS jitter; B-Priority
   structurally avoids it. The factor of "how bad" varies by host, but the
   *ordering* doesn't.

### What's measured vs. not (honest scope)

- **Intra-drain parallelism (one tenant, all workers cooperating on a split):**
  measured up to 15.72× on 16 cores at 1ms work, K=N (no conflict). The OCC
  spin barrier + reservation table substrate is validated.
- **Cross-drain parallelism (many tenants, one worker each, concurrent):** the
  signaling-scheme bench measures the *coordination overhead* but not the
  full cross-tenant routing (MPSC inbound + SPSC outbound + io_uring read/write
  loops). That integration is engineering on top; the substrate properties
  needed (lock-free queue, single-iteration variance amortization) are now
  empirically supported.
- **Production at scale (300k tps, 10k tenants):** not measured. The numbers
  here scale plausibly, but the integration with real io_uring + HTTP parse +
  raft + LMDB has its own bottlenecks not captured by the substrate bench.

## Threading architecture: end-to-end synthesis

Pulling the layers together. The architecture is **N persistent worker threads**
(N ≈ cores). Each owns its own piece of the stack — I/O, queues, conn state,
optional OCC participation — and runs an independent event loop. Cross-worker
coordination exists but is structurally rare.

### What each worker owns

- **Its own io_uring instance** with SQPOLL, multi-shot accept, multi-shot
  recv with buffer ring, `IOSQE_CQE_SKIP_SUCCESS` on sends.
- **Its own listen socket** bound to the same port via `SO_REUSEPORT`. Kernel
  BPF-hashes incoming TCP 4-tuples → distributes connections across the N
  listen sockets.
- **An array-slab connection table** indexed by slot, no hashmap on the hot
  path.
- **N − 1 inbound SPSC queues** (one per *other* worker — places where they
  push work destined for me).
- **N − 1 outbound SPSC queues** (one per *other* worker — where I push
  responses for them).

The worker thread runs a single event loop, never blocks, holds no mutex on
the steady-state hot path.

### How a request flows — the common path

1. **Client opens TCP**. Kernel SO_REUSEPORT-routes the SYN to one of the
   N listen sockets via 4-tuple hash.
2. **Worker A's multi-shot accept CQE fires** — A now owns the new fd.
3. **(Sticky tenant routing, Phase 4 production target)**: A does the TLS
   handshake, parses SNI → `tenant_id`. If `hash(tenant) % N != A`, hand the
   fd to the home worker via `IORING_OP_MSG_RING`. After this, the
   connection lives on the home worker for its lifetime.
4. **Worker submits multi-shot recv** on the connection — kernel delivers
   buffers from its buffer ring as data arrives, many CQEs per SQE.
5. **Request bytes arrive → CQE** → worker parses → identifies the tenant's
   tick batch.
6. **Worker runs the tenant's compound**: one tid wrapping all the tenant's
   pending handler invocations, executed serially with savepoint-per-handler
   rollback semantics. Reads via cursor over the layer stack; writes
   accumulate in a WriteBuffer; buffer seals into one immutable delta layer;
   layer splices at the speculative tip; raft commit blesses it.
7. **Worker submits send** on the same connection (`IOSQE_CQE_SKIP_SUCCESS`
   suppresses the CQE on success — halves CQE traffic per request).

**This whole path is one worker, one thread, no cross-worker hops, no locks,
no synchronization.** The OCC machinery doesn't run — one compound = one tid
= nothing to resolve.

### When the OCC machinery kicks in — the rare split path

If a single tenant becomes hot enough (`n_handlers ≥ W AND K_intra ≥ W AND
T_active < W`), the leader's bag-builder logs a **split decision**.

At apply time on every replica:

1. The home worker emits a typed **split-marker** to the *front* of every
   worker's inbound queue (the bench's B-Priority signaling — chosen because
   per-iteration global barriers amplify worker-variance into wall time).
2. Each worker finishes its currently-in-flight compound. Mobilization
   latency is bounded by one compound's CPU time (a few ms typically).
3. Workers dequeue the marker and **rendezvous at a sense-reversing spin
   barrier**.
4. Inside the barrier: parallel execute against frozen snapshot →
   **lock-free atomic-min stamps** into the per-shard reservation table →
   parallel decide (each worker reads its own intents' reservations) →
   optional cascade-within-chain aborts → **Aria-faithful gate** on
   round-abort fraction; if tripped, fallback to deterministic-locking
   serial pass over the conflicting subset → seal survivors into a layer.
5. Workers exit, **return to independent queue-draining loops**.

During a split, other tenants' work waits — bounded jitter, no quadratic
work amplification (the gate guarantees ≤ 2N execs for an N-way conflict).

### The two concurrency axes — orthogonal, same threads

| axis | when | mechanism |
|---|---|---|
| **Cross-drain** (the common case) | many tenants, compounds running concurrently on their home workers | N workers, independent event loops, no shared state per drain |
| **Intra-drain** (the rare split) | one hot tenant, parallel handlers across all N workers | spin barrier + lock-free reservation table + Aria gate |

Both use the *same N threads*. There is no separate "Aria pool" — the
workers ARE the Aria pool when needed, dissolving back to independent event
loops afterward.

### Why B-Priority instead of a per-iteration barrier

We measured both. A per-iteration global barrier (Scheme A) costs ~2–26% on
a clean system at 1ms work, exploding to ~100× under contention, because
*every iteration* forces all workers to wait for the slowest one — worker-
variance compounds into wall time. The in-band marker (Scheme B-Priority)
costs essentially zero in steady state (workers just process their queues)
and gives bounded mobilization when a split fires (~one in-flight compound's
latency to dequeue the marker).

The OCC spin barrier *is* still used **inside** a split drain — but only
there, and only briefly. Variance amplification doesn't matter at that
granularity because the drain is itself bounded (≤ N rounds for N intents,
smallest-tid always commits).

### Why sharded SPSC queues, not MPSC

The cross-worker routing (when sticky routing fails, or when the leader
signals a split) goes through per-worker queues. We benched three options:

| primitive | 1 producer | 16 producers | notes |
|---|---|---|---|
| mutex+condvar MPSC | 31 Mops/s | 7.5 Mops/s | degrades under contention |
| Vyukov lock-free MPSC | 16 Mops/s | 4 Mops/s | more atomic ops than mutex uncontended |
| **sharded SPSC** | **69 Mops/s** | **34 Mops/s** | no producer contention, partitioned |

Sharded SPSC wins by 4–8× because each producer has its own SPSC ring —
zero contention with other producers. Memory cost is N² rings (256 at
N=16), trivial. At 34 Mops/s with 16 producers it's ~100× the architecture's
300k tps target — never the bottleneck.

### The full empirical chain — what each layer can deliver

| layer | measured ceiling | bottleneck order (lowest first) |
|---|---|---|
| LMDB substrate (overlay hit) | 9.3M reads/s | — |
| OCC drain @ K=N=16, no conflict | 15.7M handler-execs/s (98% eff on 16 cores) | — |
| Sharded SPSC (M=16 producers) | 34M ops/s | — |
| Single io_uring (full opts) | ~115k req/s | **per-worker I/O ceiling** |
| 8 io_urings + SO_REUSEPORT | **619k req/s** | **aggregate I/O ceiling on this hardware** |
| Sticky-routing (production estimate) | ~1M req/s | with CPU pinning + isolcpus |

**The bottleneck order is: io_uring (slowest) < OCC machinery < SPSC queue.**
At production scale you're always I/O-bound, never sync-bound. The OCC and
queue layers are essentially free relative to the I/O budget — a deliberate
property of the design.

### What makes it hang together

A request enters via SO_REUSEPORT → its home worker → executes single-
threaded on that worker → produces a delta layer → response goes back on the
same ring. Across N workers, that's N independent event loops running in
parallel — the cross-drain parallelism. Nothing coordinates between workers
in the common case.

When a hot tenant needs more than one worker's worth of CPU, all N workers
briefly cooperate on it via the OCC machinery, then go back to being
independent. The transition is in-band (queue-front marker), deterministic
(decision is in the logged bag), and bounded (~one compound's latency to
mobilize).

The architectural choice: **make the common path single-worker, lock-free,
syscall-minimal; make the rare path use the structured OCC parallelism we
measured separately.** The two share the worker threads, the queue
mechanism, and the layered overlay substrate — but never share locks or
barriers in steady state. That's why "N workers × per-worker I/O ceiling =
production ceiling" works as a mental model: workers are genuinely
independent in the common case, and the rare case has its budget measured
separately.

### Hot-tenant splits under live I/O load (measured)

The architectural claim "splits are rare, bounded-cost, invisible at the
aggregate" was the last piece without a direct measurement *in the context
of running I/O*. Added to the rig: a separate injector thread bumps a shared
`split_gen` at a configurable rate; each server worker, between CQE batches,
checks if the gen advanced and joins a sense-reversing spin barrier with all
N workers, runs 1 ms of cooperative simulated split work, then resumes
normal CQE processing. Measures the cost of split-rendezvous *while real
sockets are pumping requests*.

Result (8 workers, 256×4=1024 conns, 1ms split work):

| split rate | throughput | drop | regime |
|---|---|---|---|
| 0 Hz (none) | 625,968 req/s | — | baseline |
| 10 Hz | 640,042 req/s | within noise | **splits invisible** |
| 100 Hz | 594,450 req/s | 5% | splits noticeable, still cheap |
| 1000 Hz | 240,387 req/s | 62% | pathological — most time is barrier |

The numbers track the predicted model `overhead ≈ split_rate × split_work`:

- **10 Hz × 1ms = 1% theoretical → 1-3% measured noise.** Realistic
  production split rate for the doc's workload (few genuinely hot tenants
  among 1k active, splitting every few hundred ms). Operationally invisible.
- **100 Hz × 1ms = 10% theoretical → 5% measured.** Workers don't all hit
  the barrier instantly — some process a few extra requests between
  rendezvous, which blunts the impact below the linear model. Still cheap.
- **1000 Hz × 1ms = 100% theoretical → 62% measured.** Pathological. Would
  imply ~1000 simultaneous hot-tenant splits per second across the cluster,
  outside the design's "splits are exceptional" premise. The Aria-faithful
  abort-rate gate would back the scheduler off this regime by detecting
  that the work-budget is dominated by mobilization rather than handlers.

The 100 Hz cell is the *architectural ceiling* — above that, the split
mechanism is itself the workload, meaning the scheduler is mis-classifying
compound-vs-split for too many tenants. At realistic rates the OCC machinery
under live I/O load adds no measurable cost. The "compound default + split
exception" framing is validated end-to-end against real sockets.

### What's empirically established vs. engineering-still-to-do

**Established by measurement:**
- Cross-tenant scaling on N workers (linear up to ~8 on this 32-vCPU box).
- Sharded SPSC throughput (34M ops/s at M=16, 100× the target).
- OCC drain efficiency (98% at K=N).
- Aria fallback work-reduction (32× at all-conflict).
- The B-Priority signaling choice (zero steady-state cost, bounded
  mobilization).
- Spin barrier + lock-free reservation as the substrate (zero on-CPU lock
  contention in perf record).
- **Hot-tenant splits under live I/O: invisible at ≤10 Hz, 5% at 100 Hz,
  catastrophic only at unrealistic 1000 Hz rates.** The composition of every
  layer — io_uring throughput + N-worker scaling + cross-worker rendezvous +
  cooperative split work — runs to plan.

**Engineering still to do** (not architecture):
- CPU pinning + `isolcpus` (compresses worker variance, likely lifts
  16-worker throughput above 8-worker).
- The Phase 4 `MSG_RING` sticky-routing handoff implementation.
- TLS termination integration (drives connection home-assignment at
  handshake).
- Raft integration at the propose/commit boundary.
- The kvexp delta-layer overlay rewrite (SPIKE 2 — bounded refactor).
