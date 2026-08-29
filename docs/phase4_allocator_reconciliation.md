# Phase 4 — Step 0A: Allocator Reconciliation Design

**Status:** DESIGN / AUDIT ONLY. No production code changed. `src/` untouched.
This resolves the dual-allocator issue identified in
`docs/phase4_kv_architecture_audit.md §A/§O` before any Phase 4A implementation.
Nothing here is implemented until explicitly approved.

**Scope protection honored:** no changes to README.md, docs/RESUME.md,
docs/ROADMAP.md, benchmarks/, frontend/, deploy/, docker-compose.yml, or `src/`.
Only this file is created.

Traced this step to keep the numbers exact:
`src/scheduler/scheduler.py` (`step`, `cancel`), `src/scheduler/policy.py`
(`FIFOPolicy.select_admissions` and the `SchedulingPolicy` protocol),
`src/scheduler/request.py` (`estimated_pages_needed`, `total_pages_needed`),
`src/kv_cache/manager.py` (`KVCacheManager`), `src/kv_cache/paged_cache.py`
(`PagedKVCache`), `src/engine/worker.py` (prefill allocation),
`src/api/app.py` (`get_scheduler`/`get_worker` wiring).

---

## A. Current Allocator Architecture (traced, exact)

Two allocators exist, wired independently at construction in `app.py`:

```
get_scheduler():
    kv_manager = KVCacheManager(total_pages=TOTAL_KV_PAGES, block_size=BLOCK_SIZE)   # accounting
    Scheduler(kv_manager=kv_manager, policy=FIFOPolicy(), max_batch_size=...)

get_engine():
    InferenceEngine(...).load()  ->  self.paged_cache = PagedKVCache(
        num_blocks=TOTAL_KV_PAGES, block_size=BLOCK_SIZE, ...tensors...)          # physical
```

Both are sized from the same env vars (`TOTAL_KV_PAGES`, `BLOCK_SIZE`), so their
capacities *coincide numerically today* — but they are **two separate objects
tracking two separate free lists in two separate namespaces**. Nothing keeps
them in sync.

### The admission path (exact call sequence)

`Scheduler.step()`:
1. Evict finished sequences: `self.kv_manager.free(seq.id)` **and**
   `self.on_evict(seq.id)` (→ `engine.evict_kv_cache` → `PagedKVCache.free`).
   *(This is the ONE place both allocators are freed together — but by two
   separate calls, not one reconciled operation.)*
2. `capacity_pages = self.kv_manager.num_free_pages()` — reads the **accounting**
   free count.
3. `to_admit = self.policy.select_admissions(pending_list, capacity_pages, block_size)`.
   `FIFOPolicy` admits in order while
   `pages_used + ceil(len(prompt_tokens)/block_size) <= capacity_pages`.
   **Prompt tokens only — generation growth is NOT included.**
4. Second capacity check + allocate on the **accounting** allocator only:
   `if not self.kv_manager.can_allocate(pages_needed): break;
   self.kv_manager.allocate(seq.id, pages_needed)`.
   `pages_needed = seq.estimated_pages_needed(block_size)` = `ceil(prompt/block)`.
5. `seq.mark_prefilling()`; append to active batch.

### The physical allocation path (separate)

Physical blocks are allocated **later, in the WorkerLoop**, not by the Scheduler:
- `WorkerLoop._step` for each `to_prefill` seq: `paged_cache.allocate(seq.id, 0)`
  (creates an empty block table), then `engine.prefill_logits` →
  `_store_new_kv` → `PagedKVCache.append` → `ensure_capacity` grows the physical
  allocation to `ceil(prompt_len/block_size)` blocks.
- Each decode step, `append` grows physical capacity by one block at block
  boundaries via `ensure_capacity`.

**Consequence:** `KVCacheManager` accounts for `ceil(prompt/block)` pages at
admission; `PagedKVCache` physically allocates `ceil(prompt/block)` at prefill
and then **grows unbounded-by-accounting during decode**. The accounting
allocator never sees decode growth. They agree at admission by luck of identical
sizing and identical prompt-block math, and only stay "close" because both are
freed together on eviction. Decode-time physical growth is invisible to
admission today. This is a latent bug even *before* Phase 4 (a physical
exhaustion during decode raises `PagedKVCacheError`, handled as a failure), but
Phase 4 makes it acute.

### `Sequence` admission helpers (exact)

- `estimated_pages_needed(block_size) = ceil(len(prompt_tokens)/block_size)`.
- `total_pages_needed(block_size) = ceil((len(prompt)+len(generated))/block_size)`.
  *`total_pages_needed` exists but is NOT used in the admission path today.*

---

## B. Why the Current Split Becomes Dangerous in Phase 4

1. **Prefix reuse breaks the accounting model's core assumption.** Admission
   assumes `new_blocks == ceil(prompt/block)`. Under prefix sharing, the *new
   physical* blocks needed can be far fewer (reused prefix blocks cost 0 new
   physical blocks, only a refcount increment). The accounting allocator would
   **over-count** required capacity → unnecessary admission rejection / lower
   throughput (the whole point of prefix caching is lost at the admission gate).

2. **Refcounting lives only in the physical allocator.** `KVCacheManager` has no
   notion of shared blocks or refcounts. A shared block consumes 0 additional
   physical capacity for the second sharer, but the accounting allocator would
   still deduct `ceil(prompt/block)` pages for it. The two diverge by exactly the
   shared-block count.

3. **Cache-resident blocks (zero active refs) are "used" physically but
   "available for reuse."** The accounting allocator cannot represent
   "free-but-cache-resident-and-instantly-reclaimable" capacity. It will either
   under-report free capacity (counting cache blocks as used → over-conservative)
   or over-report (ignoring them → admit requests that then can't allocate).

4. **Two free lists can drift.** Today they're kept loosely aligned only because
   both are freed on eviction and sized identically. Add COW allocations,
   eviction, and refcount decrements to the physical side, and the accounting
   side — which knows none of these events — drifts arbitrarily. A drifted
   accounting allocator makes admission decisions on fiction.

**Bottom line:** Phase 4's correctness (invariant I8, generalized conservation)
is defined over *physical distinct blocks*. Admission MUST be decided against the
same physical reality, or the Scheduler admits based on a number that no longer
corresponds to anything real.

---

## C. Evaluation of Options A–E

Each option evaluated on the 14 required dimensions.

### OPTION A — Scheduler admission queries `PagedKVCache` directly for projected physical capacity

The Scheduler drops `KVCacheManager` for capacity queries and instead asks the
physical cache (via the engine) how many free physical blocks exist and how many
NEW blocks a request would require given the prefix cache.

1. **Ownership:** `PagedKVCache` owns physical blocks + refcounts; Scheduler owns
   queue/batch membership. `KVCacheManager` becomes vestigial (removed or ignored
   for capacity).
2. **Source of truth:** `PagedKVCache` (single). 
3. **API changes:** Scheduler needs a handle to the physical capacity surface.
   Either inject the engine (couples Scheduler to the engine/tensor object) or
   inject `PagedKVCache` directly (couples Scheduler to the tensor store). **This
   is the coupling problem the Critical Question warns about.**
4. **Scheduler impact:** `step()` replaces `kv_manager.num_free_pages()` /
   `can_allocate` / `allocate` with physical-cache calls. Policy still takes an
   integer capacity, so `select_admissions` signature can stay.
5. **WorkerLoop impact:** none structurally; physical allocation already happens
   there.
6. **Prefix-cache impact:** works if the physical surface exposes a
   `projected_new_blocks(prompt_tokens)` that consults the prefix index.
7. **Refcount impact:** refcount stays in `PagedKVCache`; Scheduler reads a
   derived number, never touches refcounts.
8. **Admission calc:** `new_blocks_required` from the physical cache (see §G).
9. **Failure behavior:** admission and physical allocation reason about the same
   free list → far fewer surprise `PagedKVCacheError`s at prefill.
10. **Test impact:** `test_scheduler.py` and `test_kv_cache_manager.py` assume
    `KVCacheManager`. Removing/bypassing it churns those tests.
11. **Complexity:** low-moderate.
12. **Coupling:** **HIGH and wrong-direction** — Scheduler ends up depending on
    `PagedKVCache` (tensor storage) or the engine. Violates "Scheduler should NOT
    know about raw K/V tensors."
13. **Divergence risk:** eliminated (one source of truth).
14. **Migration difficulty:** moderate; must rewire injection in `app.py` and tests.

**Verdict:** Correct source-of-truth, wrong abstraction boundary. The coupling is
the exact thing to avoid.

### OPTION B — `KVCacheManager` becomes a thin accounting/admission *view* over `PagedKVCache`

`KVCacheManager` keeps its identity and name but stops owning a second free list;
it delegates all capacity questions to `PagedKVCache`, and gains prefix-aware
projection. Scheduler keeps talking to `KVCacheManager` exactly as today.

1. **Ownership:** `PagedKVCache` owns blocks+refcounts. `KVCacheManager` owns
   nothing physical — it is a projection/query object.
2. **Source of truth:** `PagedKVCache` (single). `KVCacheManager` holds no
   authoritative state.
3. **API changes:** `KVCacheManager` gains a reference to the physical capacity
   surface; `num_free_pages`/`can_allocate` become pass-throughs;
   `allocate`/`free` become no-ops or thin refcount-aware shims (physical alloc
   still done by the engine at prefill). Add a projection method.
4. **Scheduler impact:** **minimal** — it already calls
   `kv_manager.num_free_pages()`/`can_allocate()`; those now return physical
   truth. The `allocate`/`free` calls in `step()` become bookkeeping-free
   pass-throughs (physical alloc is the engine's job at prefill).
5. **WorkerLoop impact:** none.
6. **Prefix-cache impact:** projection method consults the prefix index for
   reuse — clean.
7. **Refcount impact:** stays in `PagedKVCache`; the view reads derived numbers.
8. **Admission calc:** view computes `new_blocks_required` (see §G).
9. **Failure behavior:** admission and prefill share one free list → consistent.
10. **Test impact:** `test_kv_cache_manager.py` (which tests the standalone free
    list) becomes partly obsolete/changes meaning; `test_scheduler.py` keeps
    working because the Scheduler's contract is unchanged. Manageable.
11. **Complexity:** low.
12. **Coupling:** **GOOD** — Scheduler stays coupled only to `KVCacheManager`'s
    integer-capacity interface; the tensor coupling is hidden *inside*
    `KVCacheManager`, which is exactly where an admission-accounting object may
    legitimately know about the physical pool.
13. **Divergence risk:** eliminated (no second free list).
14. **Migration difficulty:** low — preserves the Scheduler contract; changes are
    internal to `KVCacheManager` + its construction wiring in `app.py`.

**Verdict:** Strong. Preserves the boundary and the Scheduler contract. Only weak
point: keeping the name `KVCacheManager` while it no longer "manages" a pool is
slightly misleading — addressed in the recommendation by renaming its *role*
conceptually to an admission/capacity view.

### OPTION C — Shared common allocator/resource abstraction under both

Introduce a new lower-level allocator (owning the physical free list + refcounts)
that BOTH `PagedKVCache` (for tensor slot mapping) and `KVCacheManager` (for
accounting) sit on top of.

1. **Ownership:** new allocator owns the free list + refcounts; `PagedKVCache`
   owns only the tensors + block tables and asks the allocator for block ids;
   `KVCacheManager` becomes an accounting facade over the allocator.
2. **Source of truth:** the new allocator.
3. **API changes:** **large** — carve the free list/refcount logic out of
   `PagedKVCache` into a new class, rewire `PagedKVCache` to use it. This
   *rewrites* the physical source of truth the audit said to preserve.
4. **Scheduler impact:** talks to the accounting facade (like today).
5. **WorkerLoop impact:** physical alloc goes through `PagedKVCache` → allocator;
   indirection added.
6. **Prefix-cache impact:** clean in principle (refcounts in the allocator).
7. **Refcount impact:** refcounts move OUT of `PagedKVCache` into the allocator —
   contradicts the approved decision that refcounting lives in `PagedKVCache`.
8. **Admission calc:** facade queries the allocator.
9. **Failure behavior:** consistent (single free list).
10. **Test impact:** **HIGH** — the entire Phase 2 physical-KV test suite pokes
    `PagedKVCache._free_blocks`/`ownership_map`; extracting the free list changes
    all of it.
11. **Complexity:** **HIGH** — new abstraction layer, most moving parts.
12. **Coupling:** clean at the Scheduler boundary, but heavy internal coupling and
    a new indirection layer.
13. **Divergence risk:** eliminated.
14. **Migration difficulty:** **HIGH** — biggest blast radius; rewrites approved-
    as-correct code.

**Verdict:** Over-engineered for the need. Violates "do not rewrite `PagedKVCache`
as source of truth" and "refcounts live in `PagedKVCache`." Rejected as
disproportionate.

### OPTION D — Remove `KVCacheManager` entirely; Scheduler uses `PagedKVCache` directly

1. **Ownership:** `PagedKVCache` owns everything physical; Scheduler owns queue.
2. **Source of truth:** `PagedKVCache`.
3. **API changes:** delete `KVCacheManager`; Scheduler constructor takes a
   capacity surface instead.
4. **Scheduler impact:** must hold a reference to `PagedKVCache` (or engine) →
   **couples Scheduler to tensor storage** unless mediated by an interface. If
   mediated by an interface, this collapses into Option B/E (the interface *is*
   the thin view). Without the interface, it's Option A's coupling problem.
5–9. Same trade-offs as A.
10. **Test impact:** **HIGH** — deletes a tested public class; `test_scheduler.py`
    and `test_kv_cache_manager.py` both churn; `app.py` wiring changes.
11. **Complexity:** low code, high churn.
12. **Coupling:** BAD unless an interface is introduced (→ then it's E).
13. **Divergence risk:** eliminated.
14. **Migration difficulty:** moderate-high (public API removal).

**Verdict:** The prompt's own qualifier — *"if and only if this can be done
without unnecessarily coupling Scheduler to tensor storage"* — is not satisfiable
without introducing a mediating interface, at which point D **is** E/B. So pure D
is rejected; its good idea (one source of truth, no phantom allocator) is
absorbed into the recommendation.

### OPTION E — A better architecture: a small `KVCapacityView` interface, satisfied by a prefix-aware capacity object

Define a **narrow, tensor-free capacity interface** (a `Protocol`, matching the
codebase's existing `ModelRuntime`/`KVStore`/`RuntimeContract` style) that the
Scheduler depends on. Back it with the physical `PagedKVCache` (single source of
truth). This is Option B's substance expressed as an explicit *interface*, which
is what the Critical Question is really asking for.

```python
# design only — not implemented
@runtime_checkable
class KVCapacityView(Protocol):
    """Tensor-free admission surface. The Scheduler depends ONLY on this."""
    block_size: int
    def free_blocks(self) -> int: ...
    def reclaimable_blocks(self) -> int: ...        # zero-active cache-resident (evictable)
    def projected_new_blocks(self, prompt_token_ids: list[int]) -> ProjectedKVRequirement: ...
    def can_admit(self, req: "ProjectedKVRequirement") -> bool: ...
```

```python
@dataclass(frozen=True)
class ProjectedKVRequirement:
    total_blocks: int          # logical blocks the whole prompt needs
    reusable_blocks: int       # complete shared prefix blocks (0 new physical)
    new_blocks_required: int   # total_blocks - reusable_blocks (prompt only)
    # generation reservation is a separate, explicit policy input (see §H)
```

- The Scheduler depends on `KVCapacityView` (integers + a value object), never on
  tensors, refcounts, or `PagedKVCache` internals.
- `PagedKVCache` (single source of truth) *implements* `KVCapacityView`
  structurally (it already exposes `num_free_blocks`, `block_size`; Phase 4 adds
  `reclaimable_blocks`, `projected_new_blocks`, `can_admit`, which consult the
  refcount table and prefix index — all internal to the physical layer).
- `KVCacheManager` is either (a) retired from the admission path and kept only if
  some test still needs it, or (b) re-cast as the concrete `KVCapacityView`
  adapter delegating to `PagedKVCache`. Either way it stops owning a second free
  list.

1. **Ownership:** `PagedKVCache` owns physical blocks + refcounts + prefix index
   (all physical). Scheduler owns queue/batch. Interface owns nothing (it's a
   contract).
2. **Source of truth:** `PagedKVCache` (single).
3. **API changes:** add a small Protocol + a value object; `PagedKVCache` gains
   `reclaimable_blocks`/`projected_new_blocks`/`can_admit`; Scheduler constructor
   takes a `KVCapacityView` instead of a concrete `KVCacheManager`.
4. **Scheduler impact:** low — swap the concrete type for the Protocol; call
   `capacity.free_blocks()` etc. Policy signature unchanged (still integers).
5. **WorkerLoop impact:** none (physical alloc unchanged).
6. **Prefix-cache impact:** `projected_new_blocks` is the single clean hook for
   reuse-aware admission.
7. **Refcount impact:** stays inside `PagedKVCache`; surfaced only as derived
   integers.
8. **Admission calc:** §G, expressed via `ProjectedKVRequirement`.
9. **Failure behavior:** admission and prefill share one free list → consistent;
   surprise exhaustion becomes rare and, when it happens (decode growth), handled
   by the existing failure path.
10. **Test impact:** moderate but *clean* — matches the existing Protocol testing
    style; `test_scheduler.py` can construct a tiny fake `KVCapacityView`; the
    physical projection is unit-tested against real `PagedKVCache`.
11. **Complexity:** low-moderate; one small Protocol + one value object.
12. **Coupling:** **BEST** — Scheduler depends on an explicit, minimal,
    tensor-free contract. Exactly the requested boundary.
13. **Divergence risk:** eliminated by construction (one free list; the view is
    derived, stateless).
14. **Migration difficulty:** low-moderate; additive interface, contained rewiring.

**Verdict:** Recommended (see §D). It is Option B made honest and explicit via an
interface, consistent with the codebase's existing use of `runtime_checkable`
Protocols (`ModelRuntime`, `KVStore`, `RuntimeContract`).

### Comparison summary

| Dim | A | B | C | D | **E** |
|---|---|---|---|---|---|
| Source of truth unified | yes | yes | yes (moved) | yes | **yes** |
| Correct boundary (no tensor leak into Scheduler) | no | yes | yes | no* | **yes** |
| Preserves `PagedKVCache` as-is | yes | yes | **no** | yes | **yes** |
| Refcounts stay in `PagedKVCache` | yes | yes | **no** | yes | **yes** |
| Scheduler contract churn | low | lowest | low | high | low |
| Test churn | mod | low-mod | high | high | mod (clean) |
| Complexity | low-mod | low | high | low | low-mod |
| Divergence risk | none | none | none | none | **none** |
| Matches existing Protocol idiom | no | partial | no | no | **yes** |

\*D only reaches a correct boundary by introducing an interface, i.e. becoming E.

---

## D. Recommended Architecture

**Adopt OPTION E: a narrow tensor-free `KVCapacityView` Protocol, backed by
`PagedKVCache` as the single source of truth, with `ProjectedKVRequirement` as
the admission value object. Retire `KVCacheManager`'s second free list.**

Rationale:
- It gives **one physical source of truth** (satisfies the approved decisions and
  kills divergence).
- It keeps the **Scheduler ignorant of tensors** — it sees only
  `free_blocks()`, `reclaimable_blocks()`, and `ProjectedKVRequirement`
  (integers/value object).
- It **preserves `PagedKVCache` and refcounts** exactly where Phase 4 Step 0
  approved them.
- It reuses the codebase's **existing Protocol idiom** (`ModelRuntime`,
  `KVStore`, `RuntimeContract` are all `runtime_checkable` Protocols), so it is
  architecturally native, not bolted on.
- Migration is **additive** and preserves the Scheduler's admission contract, so
  Phase 1–3 behavior is unchanged when nothing is shared.

**Disposition of `KVCacheManager`:** re-cast it as the concrete adapter that
implements `KVCapacityView` by delegating to `PagedKVCache` (keeps the name/import
stable, removes the second free list). If, during implementation, keeping it adds
no value over `PagedKVCache` implementing the Protocol directly, retire it and
have the Scheduler accept any `KVCapacityView`. **Decide at 4F, not now.** For
Step 0A the commitment is: *`KVCacheManager` must stop owning an independent free
list and must not be the source of admission truth.*

---

## E. Exact Ownership Boundaries

| Concern | Owner (after reconciliation) |
|---|---|
| Physical K/V tensors, block tables, free list, refcounts, prefix index, eviction | `PagedKVCache` (single physical source of truth) |
| Admission capacity contract (tensor-free) | `KVCapacityView` Protocol |
| Concrete capacity view implementation | `PagedKVCache` directly, or a thin `KVCacheManager` adapter delegating to it |
| Projected requirement value object | `ProjectedKVRequirement` (immutable, no tensors) |
| Queue, batch membership, admission decisions | `Scheduler` (depends only on `KVCapacityView` + policy) |
| Physical allocation/growth at prefill/decode | `InferenceEngine` via `PagedKVCache.append`/`ensure_capacity` (unchanged) |
| Release on terminal/evict | existing `on_evict` → `PagedKVCache.free` (now refcount-decrement) |

The Scheduler never imports torch, `PagedKVCache`, or touches a refcount.

---

## F. Exact Admission Interface (design only)

```python
# ── contract the Scheduler depends on (no tensors) ──
@runtime_checkable
class KVCapacityView(Protocol):
    block_size: int
    def free_blocks(self) -> int: ...
    def reclaimable_blocks(self) -> int: ...
    def projected_new_blocks(self, prompt_token_ids: list[int]) -> "ProjectedKVRequirement": ...
    def can_admit(self, req: "ProjectedKVRequirement", *, generation_reserve_blocks: int = 0) -> bool: ...

@dataclass(frozen=True)
class ProjectedKVRequirement:
    total_blocks: int          # ceil(prompt_len / block_size)
    reusable_blocks: int       # complete shared prefix blocks available in cache
    new_blocks_required: int   # total_blocks - reusable_blocks  (prompt only)
```

**Policy interface (unchanged signature, clarified semantics).**
`SchedulingPolicy.select_admissions(pending, capacity_blocks, block_size)` keeps
its exact signature. The only change: the `capacity_blocks` passed in becomes the
**physical** free count (from `KVCapacityView.free_blocks()` +, if we choose to
count reclaimable, `reclaimable_blocks()`), and the per-sequence cost the policy
computes should be `new_blocks_required` rather than the raw
`ceil(prompt/block)`. To keep policies pure and tensor-free, the Scheduler will
attach the projected requirement to each pending sequence *before* calling the
policy (or pass a parallel list), so the policy still sees only integers.

**Scheduler.step() change (conceptual diff, not implemented):**
```
- capacity_pages = self.kv_manager.num_free_pages()
+ capacity_blocks = self.capacity.free_blocks()            # physical truth
+ # optionally: capacity_blocks += self.capacity.reclaimable_blocks()  (see §H)
  to_admit = self.policy.select_admissions(pending_list, capacity_blocks, block_size)
  for seq in to_admit:
-     pages_needed = seq.estimated_pages_needed(block_size)
+     req = self.capacity.projected_new_blocks(seq.prompt_tokens)
-     if not self.kv_manager.can_allocate(pages_needed): break
+     if not self.capacity.can_admit(req, generation_reserve_blocks=RESERVE): break
-     self.kv_manager.allocate(seq.id, pages_needed)
+     # NO separate accounting allocate — physical alloc happens at prefill.
      seq.mark_prefilling(); active_batch.append(seq)
```

Physical allocation continues to happen in the WorkerLoop prefill path (reserving
the prefix-shared blocks via refcount increment + allocating only
`new_blocks_required` private blocks). The Scheduler no longer maintains a
shadow free list.

---

## G. Prefix-Reuse Admission Calculation (exact)

Given: prompt length `N` tokens, reusable prefix `P` tokens (the longest
block-aligned, hash-matching, cache-resident prefix), `block_size = B`.

```
total_blocks     = ceil(N / B)                      # logical blocks for whole prompt
reusable_blocks  = floor(P / B)                     # COMPLETE shared blocks only (§G/§H of Step 0)
new_blocks_required = total_blocks - reusable_blocks
```

Notes and edge cases:
- **Complete shared blocks only.** `reusable_blocks = floor(P/B)`, never
  `ceil`. A partial final prefix block is NOT shareable (immutability rule), so
  it is part of the private suffix and counts toward new blocks.
- **Private suffix blocks** = `total_blocks - reusable_blocks` (includes any
  partial final block) = `new_blocks_required`.
- **Worked example (from the prompt):** `N` such that `total_blocks = 8`,
  `P = 4*B` so `reusable_blocks = 4` ⇒ `new_blocks_required = 4`. Admission
  reserves **4**, not 8. This is exactly the improvement the reconciliation
  enables.
- **No reuse (cache empty / no match):** `reusable_blocks = 0` ⇒
  `new_blocks_required = total_blocks = ceil(N/B)` — **identical to today's
  `estimated_pages_needed`**, which is the backward-compatibility anchor (§J).

---

## H. Generation-Capacity Handling

The current admission reserves **prompt blocks only** (option **B** in the
prompt's taxonomy: "only immediately required blocks"), and decode growth is
handled lazily by physical `ensure_capacity` — invisible to admission. I am **not
silently changing** this. I present the choice explicitly:

- **(A) Reserve all future blocks** = `ceil((N + max_tokens)/B)` at admission.
  Pro: no decode-time exhaustion. Con: massively over-reserves (most requests
  don't reach `max_tokens`), collapses throughput — contradicts the project's
  honest-throughput goal. **Rejected.**
- **(B) Only immediately required blocks** (prompt), decode grows lazily.
  Pro: matches current behavior exactly; maximal throughput. Con: decode can hit
  physical exhaustion → handled as failure (as today). **This is the current
  model.**
- **(C) Configurable reservation:** reserve `new_blocks_required +
  generation_reserve_blocks`, where `generation_reserve_blocks` is a small
  configurable headroom (e.g. env `KV_GENERATION_RESERVE_BLOCKS`, default `0`).
  Pro: lets an operator trade throughput for fewer mid-decode failures without
  code changes; **default 0 reproduces model B exactly**. Con: one more knob.
- **(D) other:** dynamic/adaptive reservation based on observed completion
  lengths — out of scope, no evidence to justify, deferred.

**Recommendation:** adopt **(C) with default 0**, so backward compatibility is
exact (default = current model B) while giving a safe, explicit lever. The
`can_admit(req, generation_reserve_blocks=RESERVE)` signature in §F carries it.
This preserves the **logical-vs-physical distinction**: admission reserves
`new_blocks_required (+ optional reserve)` *physical* blocks; the *logical*
requirement (`total_blocks`) is larger and is satisfied partly by shared blocks
that cost no new physical allocation.

**Cache pressure interaction:** `reclaimable_blocks()` (zero-active cache-resident
blocks) may optionally be counted as available capacity for admission, since they
can be evicted on demand (§J of Step 0). Decision: **count them**, because an
admitted request can trigger LRU eviction of a reclaimable block to get its
physical slot. `can_admit` therefore checks `new_blocks_required (+ reserve) <=
free_blocks() + reclaimable_blocks()`. This is safe: eviction of a zero-active
cache block never touches active KV (invariant I6).

---

## I. Failure Semantics

- **Admission rejection:** if `can_admit(...)` is false, the sequence is not
  admitted this step (stays pending). Same observable behavior as today's
  `can_allocate` false path (`break` in FIFO). No new failure type.
- **Mid-decode physical exhaustion:** unchanged — `PagedKVCache.append`/
  `ensure_capacity` raises `PagedKVCacheError`, the WorkerLoop marks the sequence
  failed, calls `evict_kv_cache`, and `record_allocation_failure()` fires. Under
  model C with a nonzero reserve this becomes rarer, not different in kind.
- **COW allocation failure at admission-time:** N/A — COW happens during
  decode/prefill, not admission; handled by the physical failure path (Step 0 §F).
- **Reclaimable-counted admission then eviction fails to free enough:** the
  physical allocation at prefill will raise `PagedKVCacheError`, handled as the
  standard failure. Admission optimism is bounded by the same free list, so this
  is a narrow race (only under concurrent pressure), and it degrades to the
  existing, tested failure path — never to corruption.
- **No new silent-failure surface** is introduced; every failure routes through
  the existing single terminal/eviction path.

---

## J. Backward-Compatibility Strategy

The reconciliation must be a **no-op when nothing is shared**. Concretely:

- **Prefix cache empty / no match:** `reusable_blocks = 0` ⇒
  `new_blocks_required = ceil(N/B)` = today's `estimated_pages_needed`. Admission
  reserves the same number of blocks as today.
- **No blocks shared / refcount = 1 everywhere:** `PagedKVCache` behaves exactly
  as Phase 1–3 (refcount 1 == exclusive ownership; the generalized conservation
  invariant reduces to the old one).
- **No cache eviction:** `reclaimable_blocks() == 0` by default until the prefix
  index exists; with `generation_reserve_blocks = 0`, `can_admit` reduces to
  `ceil(N/B) <= free_blocks()` — the same predicate as `can_allocate` today.
- **Policy signature unchanged:** `select_admissions(pending, capacity, block_size)`
  is untouched; existing policy tests (`test_policy.py`) remain valid.
- **Scheduler admission contract unchanged** from the caller's view: submit →
  step admits within capacity → evict frees. `test_scheduler.py` semantics hold.

**Invariants:** do not delete the old conservation invariant — generalize it only
where sharing changes its math (Step 0 §K.8). When no sharing occurs, the
distinct-block form is numerically identical to the old sum-of-tables form, so
existing assertions in `test_conservation_...` and `assert_kv_invariant` remain
true. Phase 1–3 tests stay meaningful.

**The one deliberate behavior change:** admission now reasons about *physical*
free blocks (including decode-growth reality via the single free list) instead of
a shadow accounting list. Because the two lists are sized identically and freed
together today, this is observationally equivalent in the no-sharing case, and
strictly *more correct* when decode growth or sharing occurs.

---

## K. Required Tests (design only)

Reconciliation-specific (new, mostly no model needed):
1. `ProjectedKVRequirement` math: for `(N, P, B)` grids, assert
   `total_blocks = ceil(N/B)`, `reusable_blocks = floor(P/B)`,
   `new_blocks_required = total - reusable`, incl. partial-final-block cases.
2. No-reuse equivalence: with an empty prefix cache,
   `projected_new_blocks(prompt).new_blocks_required == ceil(len(prompt)/B)`
   (== legacy `estimated_pages_needed`).
3. `can_admit` reduces to legacy `can_allocate` when reserve=0 and
   reclaimable=0.
4. Reclaimable capacity: with K zero-active cache-resident blocks,
   `can_admit` succeeds for a request needing ≤ `free + K` blocks and triggers
   eviction of the right count at prefill (verified against real `PagedKVCache`
   state, not integers).
5. Single free list: after admit→prefill→decode-growth→evict, assert
   `free_blocks()` equals the real physical `num_free_blocks()` at every step
   (no drift) — inspecting `PagedKVCache._free_blocks`.
6. Scheduler with a fake `KVCapacityView`: `test_scheduler.py`-style admission
   tests using a tiny in-test capacity view (proves tensor-free boundary).
7. Generation reserve (model C): with reserve=R, admission reserves
   `new_blocks_required + R`; with R=0, identical to legacy.
8. Backward-compat regression: run existing `test_scheduler.py`,
   `test_policy.py`, `test_kv_cache_manager.py` (adapted), and the Phase 2/3
   physical + continuous-batching suites — all must pass unchanged in the
   no-sharing case.

Integration (model-marked): admission-under-reuse drives the live WorkerLoop and
shows a request whose prefix is cached is admitted needing fewer physical blocks,
producing byte-identical output to the no-cache path (extends the Phase 3
reference test).

---

## L. Migration Order (design only — nothing implemented now)

This slots in as **Step 4A-pre**, before refcounting, because refcount/prefix
work depends on a single free list to be meaningful:

1. **Define the interface** `KVCapacityView` + `ProjectedKVRequirement` (types
   only; `projected_new_blocks` returns `reusable_blocks=0` until the prefix
   index exists — i.e. behaves exactly like today).
2. **Make `PagedKVCache` satisfy `KVCapacityView`** (add `reclaimable_blocks`
   returning 0 for now, `projected_new_blocks`, `can_admit`). Purely additive.
3. **Rewire the Scheduler** to depend on `KVCapacityView` instead of the concrete
   `KVCacheManager`; retire the shadow free list (either delegate `KVCacheManager`
   to `PagedKVCache` or inject `PagedKVCache` as the view). Update `app.py` wiring
   so the Scheduler receives the engine's `paged_cache` (or an adapter) — this
   requires the engine to be constructed before the Scheduler, a small
   `app.py`/wiring change.
4. **Verify no-sharing equivalence** (test set §K.2/§K.3/§K.8) BEFORE any Phase 4A
   refcount work.
5. Only then proceed to **Phase 4A** (refcounting) as approved. `reusable_blocks`
   and `reclaimable_blocks` light up in 4B–4E as the refcount table, prefix index,
   and eviction land.

The one ordering constraint discovered: **the engine (and its `PagedKVCache`)
must exist before the Scheduler** so the Scheduler can be handed a capacity view.
Today `app.py` builds the scheduler and engine independently; the wiring must be
reordered so the scheduler gets the engine's physical capacity surface. This is a
contained change in `app.py`'s `get_scheduler`/`get_worker` and the test helpers
(`_make_worker`) — noted here so it is not a surprise later.

---

## M. Risks

1. **Construction-order coupling in `app.py` and tests.** The Scheduler now needs
   the physical capacity surface, which lives on the engine. Today the Scheduler
   is built without the engine. Mitigation: build the engine first (or lazily
   inject the capacity view); update `_make_worker` helpers in the Phase 3/4
   tests. Blast radius is the wiring, not the algorithms.
2. **`KVCacheManager` public-API expectations.** `test_kv_cache_manager.py`
   asserts standalone free-list behavior. Recasting it as a view changes those
   assertions' meaning. Mitigation: either keep `KVCacheManager` as a delegating
   adapter (preserve API shape) or explicitly migrate those tests, documenting
   that the class is no longer an independent allocator.
3. **Counting reclaimable blocks as capacity introduces admission optimism.**
   Mitigation: bounded by the same physical free list; worst case degrades to the
   existing `PagedKVCacheError` failure path, never corruption. Can be disabled by
   not counting reclaimable (config).
4. **Policy purity.** Policies must stay pure/tensor-free. Mitigation: the
   Scheduler computes `ProjectedKVRequirement` and feeds the policy only
   integers; the policy never sees the capacity view or tensors.
5. **Hidden reliance on the shadow allocator elsewhere.** `app.py /metrics`
   already prefers the physical cache and only falls back to `KVCacheManager`.
   Removing the shadow free list must not break the metrics fallback. Mitigation:
   verify `/metrics` reads the physical cache when loaded (it does) and adjust the
   fallback.
6. **Over-generalizing too early.** Keep `KVCapacityView` minimal (the four
   members above). Do not add `KVAllocationPlan`/`KVResourceManager` unless a
   concrete need appears — the Critical Question explicitly warns against blindly
   creating these. `KVAllocationPlan` is deferred unless multi-step admission
   planning proves necessary.

---

## N. What Must NOT Be Changed

- **`PagedKVCache` as the single physical source of truth**, its tensor layout,
  block tables, free list, gather bridge, and the (Phase 4-added) refcount/prefix
  index living *inside* it. Reconciliation adds query methods; it does not extract
  the free list (that was Option C — rejected).
- **The `SchedulingPolicy.select_admissions` signature** and the existing policy
  implementations' behavior in the no-sharing case (`test_policy.py`).
- **The Scheduler's external admission contract** (submit → step admits within
  capacity → evict frees) and the single terminal/eviction path via `on_evict`.
- **The existing conservation invariant** — generalized, not deleted (Step 0 §K.8);
  numerically identical when nothing is shared.
- **The physical allocation site** (WorkerLoop prefill / `PagedKVCache.append` +
  `ensure_capacity`). Admission stops shadow-allocating; physical allocation stays
  where it is.
- **The metrics discipline** and the `/metrics` preference for the physical cache.
- **Scope-protected files:** README.md, docs/RESUME.md, docs/ROADMAP.md,
  benchmarks/, frontend/, deploy/, docker-compose.yml — untouched.

---

## Final Report Index (A–N)

A. Two independent allocators; admission uses `KVCacheManager` (accounting,
prompt-blocks only), physical alloc happens later in the WorkerLoop against
`PagedKVCache`; they coincide only by identical sizing + joint free-on-evict, and
decode growth is invisible to admission.
B. Prefix reuse + refcounts + cache-resident blocks make the accounting model
count fiction (over-count new blocks, ignore reuse/eviction) → wrong admission,
lost throughput, drift.
C. Options A–E scored on all 14 dimensions; A and D leak tensor coupling into the
Scheduler; C rewrites approved-correct `PagedKVCache` and moves refcounts out
(rejected); B is correct; **E is B expressed as an explicit tensor-free Protocol,
matching the codebase idiom.**
D. **Recommended: Option E** — `KVCapacityView` Protocol + `ProjectedKVRequirement`
value object, backed by `PagedKVCache` as sole source of truth; retire
`KVCacheManager`'s second free list (recast as delegating adapter or drop at 4F).
E. Ownership boundaries table (§E): physical everything in `PagedKVCache`;
Scheduler depends only on the tensor-free view.
F. Admission interface (§F): four-member Protocol + value object; policy signature
unchanged; Scheduler diff shown.
G. `total=ceil(N/B)`, `reusable=floor(P/B)`, `new=total-reusable`; example 8→4.
H. Generation capacity: adopt configurable reservation (model **C**) with
default 0 (== current model B), optionally counting reclaimable blocks; preserves
logical-vs-physical distinction.
I. Failure semantics unchanged in kind; all routes through the existing terminal
path; no new silent failures.
J. Backward-compatible by construction: empty cache / refcount 1 / no eviction /
reserve 0 ⇒ identical predicates and numbers as Phase 1–3; invariants generalized
not deleted.
K. Test set (§K): projection math, no-reuse equivalence, single-free-list no-drift,
fake-view Scheduler tests, reserve behavior, full backward-compat regression.
L. Migration = Step 4A-pre: define interface → make `PagedKVCache` satisfy it →
rewire Scheduler/`app.py` (engine-before-scheduler) → verify equivalence → THEN
Phase 4A. Construction-order change is the one contained surprise.
M. Risks: construction-order wiring, `KVCacheManager` test churn, reclaimable
optimism, policy purity, metrics fallback, over-abstraction — each with a
mitigation.
N. Do NOT change: `PagedKVCache` source-of-truth/layout/gather, policy signature,
Scheduler external contract, generalized-not-deleted invariants, physical alloc
site, metrics discipline, scope-protected files.

**Honest bottom line:** the correct boundary is a **narrow, tensor-free capacity
Protocol** the Scheduler depends on, backed by the physical `PagedKVCache` as the
single source of truth. This unifies the allocators without leaking tensors into
the Scheduler, preserves every approved Step 0 decision, and is backward-
compatible by construction (no-sharing ⇒ identical numbers). The only non-
algorithmic cost is a contained construction-order rewiring in `app.py` and test
helpers. Do NOT extract `PagedKVCache`'s free list into a new allocator (Option C)
and do NOT couple the Scheduler directly to tensors (Options A/D-without-interface).

**STOP — awaiting approval before any implementation (including Step 4A-pre).**
