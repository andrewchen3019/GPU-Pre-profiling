# memprofiler

Records GPU memory allocation events and reports per-device peak usage and
explicitly annotated **working set size per phase or iteration**.
It is a standalone C library with no dependency on CUDA or fakecuda: the caller
reports each allocation, free, phase boundary, and accessed byte range. It does
not intercept APIs, inspect kernel arguments, or measure hardware residency.
There is currently no adapter connecting fakecuda to this library. fakecuda now
provides allocation/free/failure and launch callbacks plus an independent
[`example_counter` plugin](../fakecuda/plugins/example_counter.c); that plugin
does not call `memprof_*` or measure phase working sets.

## Documentation

- [Profiler design](DESIGN.md): the approach for each feature, assumptions,
  accuracy limits, and design tradeoffs.
- [Working-set guide](WORKING_SET.md): phase API usage, report schema,
  implementation details, and validation commands.
- [Public API](memprof.h) and [runnable phase example](examples/working_set.c).

## Usage

Run from `memprofiler/` with a C11 compiler, `make`, and POSIX threads. Python 3
is needed for the JSON checks; `make test` skips those checks if it is absent.
No CUDA toolkit or GPU is required.

```bash
make         # build/libmemprof.a
make test    # unit tests + JSON validity check of an example report
make example # two annotated iterations; build/phases.jsonl and full JSON report
make benchmark # CPU overhead of disabled, repeated, and fragmented accesses
```

```c
#include "memprof.h"

/* Sketch: num_devices, device, ptr, and size come from the caller. */
memprof_t *m = memprof_create(num_devices);
if (!m) { /* handle construction failure before reporting events */ }
memprof_alloc(m, device, ptr, size, MEMPROF_DEVICE);   // after a successful allocation
memprof_free(m, ptr);                                   // after a successful free
memprof_alloc_failed(m, device, size);                  // allocator returned OOM
memprof_mark_incomplete(m, "cudaMallocAsync");          // an untracked alloc path was used

memprof_write_json(m, stdout);
memprof_write_text(m, stderr);
memprof_destroy(m);
```

Link with `build/libmemprof.a -pthread`. Events, queries, and reports are
serialized by a mutex per profiler. Check construction and report return values
in production; the sketch above omits full error handling.
Destroy the profiler only after all users have stopped calling it.

## Working set size

A phase's working set is the union of accessed byte ranges **per allocation
lifetime**, summed across lifetimes. Repeated reads/writes count once. Allocating
a buffer does not mean it was accessed. Freed buffers retain their contribution
to the phase, and a new allocation at the same address counts as a new lifetime.

```c
/* p is the exact base of an allocation already reported to memprof_alloc. */
if (memprof_phase_begin(m, "iteration 1") != 0) { /* handle invalid boundary */ }
memprof_access(m, p, 0,    4096, MEMPROF_ACCESS_READ);
memprof_access(m, p, 2048, 4096, MEMPROF_ACCESS_WRITE);
/* Union is [0, 6144): 6144 bytes, not 8192 transferred bytes. */
memprof_phase_end(m);
memprof_write_phase_json(m, MEMPROF_PHASE_LAST_COMPLETED, stdout);
```

There is one active phase per profiler, shared across threads and devices. Phase
boundaries never reset allocation statistics. The active phase and most recently
completed phase are retained; use `memprof_write_phase_json` after each end to
retain all iterations as JSON Lines. Check API return values in production code;
the runnable [example](examples/working_set.c) demonstrates error checking.

If instrumentation cannot report an access (for example, an unknown kernel),
call `memprof_mark_access_incomplete(m, "kernel accesses unavailable")` inside
the phase. Coverage is caller-declared: a complete report is not independent
proof that every actual GPU access was observed. Read the
[detailed working-set guide](WORKING_SET.md) for exact semantics, every API,
report fields, error handling, implementation notes, testing, and limitations.

## What it tracks

See the [profiler design](DESIGN.md) for the approach, assumptions, and accuracy
limits behind these measurements.

- **Per device:** current and peak bytes of device memory, current and peak
  managed memory, alloc/free counts, and failed allocations (count and the
  largest failed request).
- **Combined peak:** the peak of device memory summed across devices. This is
  the peak of the sum, which can be less than the sum of per-device peaks.
- **Host pinned memory:** current and peak, kept separate from device memory.
- **Working sets:** distinct caller-reported bytes per phase, per device and
  memory kind; access counters and coverage status; maximum combined device
  footprint among completed phases.
- **Incomplete runs:** `memprof_mark_incomplete` records why some allocations
  weren't seen. The text report labels peaks as lower bounds, but that label
  assumes otherwise correct events: missed frees or incorrect sizes can also
  cause overcounting. Incompleteness alone is not a lower-bound guarantee.
- **Anomalies** (counted and reported; the profiled job never aborts):
  - `unknown_frees`: a pointer that isn't live was freed, including double frees.
  - `invalid_args`: out-of-range device or unknown kind. The event is ignored.
  - `duplicate_allocs`: a pointer that is already live was allocated again.
    The old allocation is treated as freed and replaced by the new one.
  - `null_allocs`: `ptr == NULL` with `size > 0`. The event is ignored.
  - `internal_errors`: allocation bookkeeping or allocation-reason storage
    failed. This marks allocation coverage incomplete.

  The other allocation anomaly counters do not by themselves mark root
  `complete` false. Inspect both coverage and anomaly fields.

  `alloc(NULL, 0)` and `free(NULL)` are no-ops, matching CUDA.

The profiler keeps its own pointer → allocation map, so `free` takes only a
pointer, the same as `cudaFree`.

## Report formats

`memprof_write_text` (allocation-only example):

```
memprof: 3 devices, combined peak 38.0 GiB  [INCOMPLETE: peaks are lower bounds]
  device         peak      current    allocs     frees  failed  largest failed
       0     26.0 GiB     20.0 GiB         2         1       0               -
       1     18.0 GiB     18.0 GiB         2         0       1       150.0 GiB
       2          0 B          0 B         0         0       0               -
  managed: device 1 peak 1.0 GiB, current 1.0 GiB
  host pinned: peak 2.0 GiB, current 2.0 GiB
  incomplete: cudaMallocAsync (x1)
  anomalies: 1 unknown frees, 0 invalid args, 0 duplicate allocs, 0 null allocs
  working set: not measured; 0 completed phases, maximum completed device footprint 0 B
```

`memprof_write_json` produces format-version-2 JSON with exact byte counts. The
top-level keys are `format_version`, `complete`, `num_devices`,
`peak_total_bytes`, `current_total_bytes`, `live_allocations`, `devices[]`,
`host_pinned`, `incomplete_reasons[]`, `incomplete_reasons_dropped` and
`anomalies`, plus `working_set`. Allocation fields retain their version-1
meanings; the root `complete` still concerns allocation coverage only. Each phase
has its own `complete` flag. Run `make example` and inspect
`build/working_set_example.json` and `build/phases.jsonl` for measured examples.
Consumers that require version 1 must be updated; the repository benchmark
checker now requires version 2.
