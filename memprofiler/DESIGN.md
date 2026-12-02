# Memory profiler design

## Goal

Estimate a workload's allocation usage and the memory it accesses per phase or
iteration. Accounting is exact for accepted events, within numeric limits;
accuracy for the real workload depends on the events the caller supplies.

## Approach

The caller reports allocations, frees, failed requests, phase boundaries, and
accessed byte ranges. There is currently no automatic CUDA or fakecuda adapter
for `memprofiler`. fakecuda has callback hooks and a separate example counter
plugin, but neither feeds this library nor supplies accessed byte ranges.

We maintain two structures:

- **Allocation table:** maps each live base pointer to its size, memory kind,
  and owning device. Allocation adds bytes; free removes them. We retain the
  highest totals observed.
- **Access ranges:** stores and merges ranges touched within each allocation
  during a phase. Overlapping reads and writes count each byte once. Ending a
  phase saves its totals and clears its access ranges.

We never read the application buffers. Pointers are identifiers only.

## Approach for each feature

| Feature | How we calculate it |
| --- | --- |
| Device allocation usage | Current live device-memory bytes and their peak, per device. |
| Combined device usage | Current sum across devices and its peak. This is not the sum of independent device peaks. |
| Managed-memory usage | Separate current and peak allocation sizes per owning device. |
| Host-pinned usage | Separate global current and peak allocation sizes. |
| Allocation/free counts | Accepted device and managed allocation/removal events per device; pinned events excluded. Duplicate replacement removes the old record and adds a new one. |
| Live allocation count | All live records, including managed, pinned, and non-NULL zero-sized allocations. |
| Failed requests | Count and largest rejected size per device; failures add no allocated bytes. |
| Phase working set | Unique accessed bytes per allocation lifetime, separated into device, managed, and pinned memory. Device and managed totals are also available per owner. |
| Access counts | Accepted nonempty read, write, and read/write annotations. Repeated accesses still count as events. |
| Phase count and maximum | Completed phase count and largest completed device working set. Active phases, managed bytes, and pinned bytes are excluded from the maximum. |
| Coverage and errors | Caller-declared gaps, invalid events, and bookkeeping failures. |

**Example:** allocate 64 MiB, read `[0, 16 MiB)`, then write `[8, 24 MiB)`.
Allocated usage is **64 MiB**; the working set is **24 MiB**.

Freeing the buffer removes allocated bytes but preserves its phase contribution.
Reusing its address starts a new allocation lifetime. A working set can therefore
exceed peak simultaneously allocated memory: it represents historical accesses
within the phase.

## Assumptions

- Allocations and frees are reported once, with correct sizes, kinds, owners,
  and base pointers. Each pointer identifies one live allocation at a time.
- The caller uses a consistent allocation level. Reporting both a memory pool
  and its suballocations as separate storage can double count memory.
- Access ranges describe actual accesses or an explicitly chosen model. The
  caller resolves interior pointers to allocation bases and offsets.
- The caller chooses phase boundaries and coordinates worker threads around
  them. Allocation ownership remains fixed for accounting.
- Numeric totals fit the API's integer types.

## Accuracy limitations

- **Missing events:** missing allocations or accesses can undercount; missing
  frees can overcount usage and peaks. Reporting whole buffers when only part
  is accessed can overestimate working sets. Incomplete results are not always
  guaranteed lower bounds.
- **Physical memory:** reported sizes omit unreported driver overhead, allocator
  padding/reserves, and kernel shared/local memory. Managed sizes do not reveal
  CPU/GPU residency; pinned sizes do not measure total host RAM.
- **Kernel behavior:** allocations alone cannot reveal kernel accesses. Explicit
  annotations are required and are not independently verified. We do not measure
  cache behavior, bandwidth, or memory transactions.
- **Timing:** events are ordered by the profiler's mutex, not GPU execution.
  Asynchronous operations and overlapping streams are not modeled. These results
  do not guarantee the GPU capacity needed to run a workload.
- **Counts:** annotations are not GPU instructions, live records are not proof
  of leaks, and failed requests do not identify failure causes.
- **Coverage flags:** allocation and access coverage are separate. “Complete”
  means no relevant gap was recorded, not that instrumentation was verified.
  Some allocation anomalies leave this flag unchanged, so inspect error counters
  too. The phase maximum includes observed totals from incomplete phases.
- **Overflow:** working-set byte additions reject overflow and mark the phase
  incomplete. Allocation-byte additions and event counters do not check overflow.

## Design tradeoffs

Exact byte ranges avoid page rounding, but scattered accesses can increase
storage and processing cost. We do not silently switch to an approximation.

One active phase per profiler keeps accounting simple; nested phases are not
supported. We retain only the active phase, latest completed phase, and maximum
completed device footprint. Export phases for history or averages. Durations
are not measured.

Errors preserve accepted data and appear in diagnostics rather than aborting the
application. Invalid accesses are rejected without changing existing byte totals.

## Validation

Known sequences and a separate byte-by-byte reference model check accounting,
including overlaps, address reuse, multiple devices, concurrency, and failures.
These tests validate the accounting engine, not the accuracy of a future GPU
access collector.

See the [README](README.md) for usage and the [working-set guide](WORKING_SET.md)
for detailed API and implementation behavior.
