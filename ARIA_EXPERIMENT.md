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
