# Phase and iteration working sets

For a short explanation of the profiling approach, assumptions, and accuracy
limits for all features, see the [profiler design](DESIGN.md). This guide focuses
on phase API usage and implementation.

## Scope and definition

The standalone profiler accepts allocation events and explicit access
annotations. This feature adds the accounting machinery for a phase's working
set; it does not add CUDA/fakecuda interception, kernel analysis, page-fault
sampling, timing windows, or GPU execution instrumentation.

For phase P and allocation lifetime A, let R(P, A) be the union of byte offsets
reported as read or written in A during P. The phase footprint is:

```text
working_set(P, kind) = sum over lifetimes A of kind: size(R(P, A))
```

The unit is an exact byte, not a page, cache line, or full allocation. A read, a
write, and a read/write event all update the same union. Their event counts are
separate, mutually exclusive categories; the library does not retain separate
read-byte and write-byte unions.

### Examples that distinguish the metrics

| Events in one phase | Device working set | Explanation |
| --- | ---: | --- |
| Allocate 64 MiB; no accesses | 0 | Capacity is not evidence of use |
| Access [0, 16 MiB), then [8, 24 MiB) | 24 MiB | The overlap counts once |
| Read and write the same 8 MiB ten times | 8 MiB | Working set is not traffic volume |
| Touch 64 MiB; free it | 64 MiB | The phase remembers historical accesses |
| Touch 64 MiB; free; allocate/touch 64 MiB at the same address | 128 MiB | Two allocation lifetimes |
| Begin another phase and touch 4 MiB of a persistent buffer | 4 MiB | Previous phase's ranges are discarded |

A working set can therefore exceed the peak of simultaneously allocated memory.
It is not a minimum GPU-capacity recommendation, resident-memory measurement,
cache footprint, or allocator-reserved-byte measurement. An iteration that
cycles through many temporary buffers accumulates all touched lifetimes.

### Categories and device attribution

- `MEMPROF_DEVICE` bytes contribute to phase `device_bytes`, a per-device device
  total, and the maximum completed-phase device total.
- `MEMPROF_MANAGED` bytes contribute only to managed totals, attributed to the
  device supplied at allocation time. No migration or residency is inferred.
- `MEMPROF_HOST_PINNED` bytes contribute only to the host-pinned total. As with
  allocation accounting, its device argument is ignored.
- A remote access is attributed to the allocation owner, not the executing GPU.
  No address aliases or physical backing shared by two allocation records are
  deduplicated. A memory-pool suballocation requires an appropriate caller-side
  event model; the profiler cannot discover allocation lifetimes inside a pool.

## Using the API

Include `memprof.h`, build with `make`, and link `build/libmemprof.a -pthread`.
The existing allocation APIs remain source-compatible. The header provides
comments for every new type and function.

### Allocation registration

Call `memprof_alloc` before annotating a live buffer. Allocations may predate a
phase and remain live through any number of phases. The library treats base
pointers as opaque keys and never dereferences application memory. This permits
synthetic benchmarks without allocating large real buffers.

`memprof_access` takes the **exact registered base pointer**, an offset, a length,
and one of `MEMPROF_ACCESS_READ`, `MEMPROF_ACCESS_WRITE`, or
`MEMPROF_ACCESS_READ_WRITE`. Passing an interior pointer as the base is an
unknown-allocation error unless it independently identifies a registered record.
Resolve interior pointers in the caller. There is no pointer-range search in the
standalone library.

The byte interval is `[offset, offset + length)`. A nonempty access must fit
entirely inside that one live allocation; a range cannot span two allocations.
Bounds validation uses subtraction to avoid addition overflow. Invalid ranges
are rejected whole rather than clipped.

### Begin, observe, end

```c
memprof_phase_begin(m, "iteration 42");
memprof_access(m, buffer_base, offset, length, MEMPROF_ACCESS_READ);

memprof_phase_stats active;
memprof_get_phase_stats(m, MEMPROF_PHASE_ACTIVE, &active);
/* active.active == 1: a snapshot of a phase still in progress. */

memprof_phase_end(m);
memprof_write_phase_json(m, MEMPROF_PHASE_LAST_COMPLETED, phase_log);
```

This abbreviated sample omits return-value handling. See
[`examples/working_set.c`](examples/working_set.c) for a complete runnable
program with return checks, output handling, and expected byte counts.

There is one process-wide phase **per profiler instance**, not one per thread
or device. Several profiler instances may have independent phases. Nesting and
overlapping phases within one instance are unsupported. Begin/end do not imply
any GPU synchronization or wait for application threads.

For interoperable JSON, the caller supplies a UTF-8 label of at most
`MEMPROF_PHASE_LABEL_MAX` (127) bytes. The library checks byte length, not UTF-8 validity. A NULL label becomes
the empty string. Labels are copied, never borrowed or silently truncated. Identical labels are allowed. IDs begin at 1 and increase
on each successful begin. The label bound permits safe value-copy query results
without allocating or exposing pointers to internal storage.

An end makes the active phase the latest completed phase and replaces the prior
completed result. A begin leaves that completed result available. The profiler
does not automatically end an active phase when reporting or destroying it.
An active phase in a report is explicitly marked `active`, and text says
`ACTIVE/PARTIAL`.

### API return and no-op rules

| API | Success / no-op | Failure |
| --- | --- | --- |
| `memprof_phase_begin` | 0 | -1: NULL profiler, nested phase, long label, exhausted IDs |
| `memprof_access` | 0: accepted; NULL profiler; outside phase; zero length | -1: invalid nonempty event, bookkeeping failure, byte-total overflow |
| `memprof_phase_end` | 0 | -1: NULL profiler or no active phase |
| `memprof_mark_access_incomplete` | void; NULL profiler/outside phase ignored | Recording failure is exposed in counters |
| `memprof_get_phase_stats` | 0 with copied snapshot | -1: absent phase, invalid selection or NULL argument |
| `memprof_get_phase_device_stats` | 0 with copied device snapshot | -1: same conditions, or invalid device |
| `memprof_get_working_set_summary` | void; copied summary | NULL profiler yields zeroed result; NULL output ignored |
| `memprof_write_phase_json` | 0, including trailing newline | -1: absent phase, invalid arguments or stream error |

Phase query outputs are zeroed on failure when a non-NULL output is supplied.
Choose `MEMPROF_PHASE_ACTIVE` or `MEMPROF_PHASE_LAST_COMPLETED` explicitly; there
is no fallback from one to the other.

Accesses outside a phase are ignored without validation or counters. This lets
the caller exclude initialization and warmup. Zero-length accesses are no-ops
even with an unknown base, invalid offset, or invalid access kind; they have no
footprint and do not increment accepted-event counts.

Rejected begin/end calls increment the global working-set
`invalid_phase_transitions` counter, preserve both existing snapshots, and do
not mark an otherwise intact active phase incomplete. NULL-profiler calls have
no state in which to record an error.

## Coverage and failure semantics

`complete` means **no coverage gap was reported or detected by the profiler**.
It does not mean the library independently observed all hardware accesses.
Callers that report only copies, sample events, or estimate kernel footprints
must make those limitations explicit with `memprof_mark_access_incomplete`.

```c
memprof_mark_access_incomplete(m, "kernel accesses unavailable");
```

The active phase stores up to 32 distinct reasons and deduplicates repeated
strings, incrementing their counts. Further distinct reason occurrences increment
`incomplete_reasons_dropped`. A NULL reason becomes `(unspecified)`. Reasons are
copied; use concise labels rather than unbounded dynamic messages. The cap limits
the number of strings, not their individual length.

Coverage is separate from allocation accounting:

- Access errors and missing access instrumentation affect phase `complete`, not
  the full report's root `complete` or allocation anomaly counters.
- Existing allocation incompleteness is imported at phase begin. Calling
  `memprof_mark_incomplete` during a phase marks that phase incomplete too.
- An allocation-map bookkeeping failure during a phase also marks its access
  coverage incomplete.
- Replacing a duplicate live allocation preserves the original lifetime's
  accumulated bytes, starts the new record empty, and marks the active phase
  incomplete because the allocation lifetime stream was inconsistent.
- Invalid nonempty access events increment the applicable phase anomaly and
  `dropped_access_events`. Kind validation precedes base validation, which
  precedes range validation: one rejected event records one primary cause.

An interval allocation failure or byte-total overflow rejects the complete
access event without modifying its union or byte totals. Existing valid results
remain available. Such results are incomplete observed footprints; dropped
valid events can make them underestimate the footprint. Arbitrary incorrect
caller annotations are not guaranteed lower bounds.

Reason-allocation failure marks the phase incomplete even when the reason
string cannot be saved. It increments `internal_errors` and
`incomplete_reasons_dropped`, but not `dropped_access_events` because recording a
reason is not an access event. Counters provide allocation-free failure evidence.
Subsequent accesses can recover after allocation failure, but the phase remains
incomplete. A new phase starts with fresh access coverage unless allocation
coverage is still incomplete.

## Reports and queries

### Version 2 migration

Full JSON reports now have `format_version: 2`. All version-1 allocation fields
retain their meanings. In particular, root `complete`, `anomalies`, device peaks,
and `peak_total_bytes` still describe allocation tracking. Update consumers that
hard-code format version 1. The repository allocation benchmark checker has
been updated and also verifies that its allocation-only cases did not create
working-set measurements.

The new `working_set` object contains:

| Field | Meaning |
| --- | --- |
| `enabled` | At least one phase was successfully started |
| `metric` | `unique_bytes_per_allocation_lifetime` |
| `coverage_basis` | `caller_reported` |
| `completed_phases` | Number of successful ends |
| `peak_phase_device_bytes` | Maximum device-byte total among completed phases |
| `invalid_phase_transitions` | Rejected non-NULL begin/end calls |
| `internal_errors` | Cumulative working-set allocation/capacity failures |
| `active_phase` | Active phase object, or JSON `null` |
| `last_completed_phase` | Most recently completed phase object, or JSON `null` |

An unmeasured profiler has `enabled: false` and both phase objects `null`. An
explicitly measured empty phase has a phase object and zero byte counts. These
states intentionally cannot be confused. The maximum includes incomplete
completed phases as observed and does not incorporate a still-active phase.
It is not a claim that the maximum over all real workload accesses is known.
No per-device maxima are summed to compute it.

Each phase object, including standalone phase exports, has:

| Field | Meaning |
| --- | --- |
| `format_version` | 2, permitting standalone schema identification |
| `phase_id`, `label` | Stable ID and copied phase label |
| `status` | `active` or `completed` |
| `complete` | Caller-reported coverage has no known gaps so far |
| `device_bytes`, `managed_bytes`, `host_pinned_bytes` | Separate byte unions |
| `access_events` | Accepted nonempty events, even if all bytes were already touched |
| `read_events`, `write_events`, `read_write_events` | Mutually exclusive counts summing to `access_events` |
| `devices[]` | One entry per device: `device`, `device_bytes`, `managed_bytes` |
| `incomplete_reasons[]` | `{reason, count}` records |
| `incomplete_reasons_dropped` | Reason occurrences that could not be stored |
| `anomalies` | Counters described below |

Phase anomalies are `unknown_allocations`, `invalid_ranges`,
`invalid_access_kinds`, `dropped_access_events`, `internal_errors`, and
`arithmetic_overflows`. Nonzero error counters can explain incompleteness even
when `incomplete_reasons` is empty.

`memprof_get_phase_stats` returns the phase's label, identity, status, byte
totals, access counts and anomalies by value. Reason strings are available in
reports; they are not returned as borrowed pointers. `memprof_get_phase_device_stats`
returns a selected phase's device/managed totals. The working-set summary query
returns enabled/active flags, completion count, maximum, and cumulative errors.

### Exporting many iterations

Call `memprof_write_phase_json(m, MEMPROF_PHASE_LAST_COMPLETED, file)` after each
end and before the next end. Each call emits exactly one compact JSON object and
a newline, so the output is JSON Lines. The library keeps only two snapshots;
applications decide whether and where to persist their iteration history.

Writers hold the profiler mutex for a consistent snapshot. Slow FILE output can
block concurrent event reporting. They do not close or flush a caller-owned
stream. Check `fflush`/`fclose` to detect errors that buffered I/O defers until
after the writer returns. Use a UTF-8 label/reason string for interoperable JSON;
quotes, backslashes, and control characters are escaped.

## Implementation guide

The implementation remains in `memprof.c`, so existing builds that compile that
single source file continue to work without extra library dependencies.

### Interval invariant and merge algorithm

Each live pointer-map entry owns an optional vector of half-open offset
intervals. Intervals are sorted by start, disjoint, and non-adjacent. The vector
is allocated on first access and grows geometrically. A contiguous range of any
size uses one interval; no buffer-sized bitmap is created.

For each access:

1. Look up the exact allocation base in the existing hash map.
2. Validate kind and bounds.
3. Find the first interval that overlaps or touches the new range.
4. Scan the affected intervals, expanding the merged bounds and accumulating
   their previous union size.
5. Compute `delta = merged_span_size - previous_union_size`.
6. Check aggregate overflow and reserve capacity before any semantic mutation.
7. Move the untouched suffix, install one merged interval, and add delta to
   category/device totals. Increment the accepted-event category counter.

Adjacent intervals are merged to limit fragmentation. A fully covered repeat
adds zero bytes but still counts as an access event. An event's byte union and
all aggregate counters are committed under the same mutex.

### Allocation lifetimes and ownership

The live allocation record itself identifies its lifetime. A separate generation
ID is unnecessary in this implementation: free destroys its range vector, and a
fresh or duplicate-replacement record starts with no vector. Historical totals
have already been added to the active phase and are not subtracted on free.

Hash-table rehash and backward-shift deletion move records by value, transferring
interval-vector ownership. Old table storage is freed without destroying moved
vectors. The final vacated slot is cleared completely to remove stale aliases.
Duplicate replacement frees the old vector once before installing the fresh
record. Destruction releases only vectors owned by live entries.

### Phase storage and cleanup

The profiler allocates two per-device phase arrays at construction. At end, it
releases all live-entry interval vectors, clears the previous completed snapshot,
and swaps the active/completed phase structures. This retains completed counters
and reasons without retaining allocation-range history. The now-empty active
snapshot reuses the old completed phase's array.

This deliberately uses eager cleanup rather than phase-ID-based lazy reset:
end scans the hash-map capacity and clears per-device snapshot entries, but
large vectors on persistent allocations
do not remain allocated throughout later phases that never touch them. Both
approaches are valid; eager cleanup makes storage release predictable here.

### Complexity and limits

Let K be an allocation's current disjoint interval count, H the hash-map
capacity, D the device count, and R the total retained interval capacity.

- Exact-base hash lookup is expected O(1).
- An access scans/moves O(K) intervals in the worst case.
- Contiguous/repeated accesses keep K small; adversarial scattered accesses may
  take quadratic total time as K grows across a phase.
- Retained bookkeeping is O(H + D + R), plus up to 32 reason strings for
  allocation coverage and 32 per phase snapshot. The hash table grows but never
  shrinks, so H can reflect past allocation counts rather than current live
  records. Storage is independent of allocated GPU byte capacity.
- End scans H buckets, frees all range vectors, and clears D per-device entries
  and the previous completed phase's reasons. Allocation totals and live records
  persist.
- Working-set byte sums are checked for `size_t` overflow before commit
  (allocation totals are not). IDs cannot wrap:
  begin rejects after `UINT64_MAX` phases. Event/anomaly occurrence counters use
  `uint64_t`, consistent with the existing allocation counters.

The implementation does not silently replace exact unions with an approximate
whole-allocation count when fragmented. For workloads with extreme fragmentation,
measure the included benchmark before choosing a tree or alternative container.

### Concurrency contract

All events, phase boundaries, queries, and reports use the existing profiler
mutex. It orders events by lock acquisition, not wall-clock time, device stream
execution, or application intent. Coordinate workers before ending an iteration;
otherwise a delayed event may be ignored outside a phase or counted in the next
one. Separate query calls can observe different instants. Do not call destroy
concurrently with any operation, and do not use these APIs in signal handlers.

## Validation and reproducible commands

From the repository root:

```sh
make -C memprofiler test
make -C memprofiler example
make -C memprofiler benchmark
python3 -m unittest discover -s benchmarks/tests
python3 benchmarks/run_benchmarks.py profiler --output /tmp/memprof-benchmarks
```

`test_working_set.c` covers overlapping/adjacent/disjoint ranges, read/write
deduplication, persistent buffers across iterations, free/address reuse,
duplicate replacement, map growth/deletion ownership, multiple memory kinds and
devices, overflow, invalid lifecycle events, NULL/zero-device behavior, and
shared-allocation concurrent accesses. A 30,000-operation deterministic randomized
test compares against an independent byte-by-byte reference model. Test-only
allocation failure injection exercises initial allocation, vector growth, and
reason-storage failures plus recovery. Here “initial allocation” means the
first interval vector, not profiler construction or allocation-map storage. The
production archive does not export the injection hook.

The report fixture is parsed by `tests/check_working_set_reports.py`, which
checks active/completed snapshots, exact values and types, bounded reasons,
escaping, and independent allocation/access completeness. The existing allocation
suite and three synthetic allocation benchmarks remain regression checks.

For a separate AddressSanitizer/UndefinedBehaviorSanitizer build:

```sh
make -C memprofiler BUILD=/tmp/memprof-sanitize \
  CFLAGS='-O1 -g -Wall -Wextra -std=c11 -fPIC -pthread -fsanitize=address,undefined -fno-omit-frame-pointer' test
```

`make benchmark` measures 8,192 events in each of three cases: no active phase,
repeated access to one byte, and disjoint one-byte ranges inserted in reverse
order. It checks expected byte totals, prints CPU nanoseconds per event, and
times phase end separately. Results depend on hardware, compiler, and load;
they are not GPU timings or pass/fail performance thresholds.

The example exports two phases with 32 MiB and 4 MiB device working sets,
respectively, from allocations with a 96 MiB peak. Its full report retains the
second phase and a 32 MiB maximum completed-phase working set. No GPU is needed.

## Future integration boundary

fakecuda currently exposes [`events.h`](../fakecuda/events.h) callbacks for
allocation, free, allocation failure, and launch events. Its
[`example_counter` plugin](../fakecuda/plugins/example_counter.c), loaded via
`FAKECUDA_PROFILERS`, maintains its own counters and does not call this library.
The callbacks do not supply phase boundaries or accessed byte ranges; launch
metadata alone cannot determine a working set. Host-pinned allocation/free
helpers currently do not emit these callbacks.

A future CUDA or fakecuda adapter must connect allocation events to `memprof_*`,
translate known copies/sets into access events, and provide explicit iteration
boundaries. Kernels need trustworthy annotations or another access collector; this library cannot infer accesses
from allocations alone. Such an adapter should use the existing completeness
API for unsupported paths. No such adapter is included in this repository.
