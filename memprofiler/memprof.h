#pragma once
/*
 * Records allocation/free events and explicit per-phase byte accesses, keeping
 * allocation peaks and working sets separate. It does not depend on CUDA or
 * fakecuda; the caller reports events.
 *
 * All functions except destruction may run concurrently; destroy only after
 * callers have stopped. NULL-profiler events are no-ops; queries, boundaries,
 * and writers follow their individual error/zero-output contracts below.
 * Bookkeeping errors in the event stream never abort: they are counted and
 * appear in the report as anomalies.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct memprof memprof_t;

typedef enum {
  MEMPROF_DEVICE = 0,      /* device memory (cudaMalloc, cuMemAlloc): counts toward peaks */
  MEMPROF_HOST_PINNED = 1, /* pinned host memory (cudaHostAlloc): tracked separately;
                              the device argument is ignored */
  MEMPROF_MANAGED = 2,     /* managed memory (cudaMallocManaged): tracked per device,
                              separately from device memory */
} memprof_memory_kind;

/* num_devices >= 0. Returns NULL on a negative count, allocation failure,
 * or mutex-initialization failure. */
memprof_t *memprof_create(int num_devices);
void memprof_destroy(memprof_t *m);

/* ---- events ---- */

/* A successful allocation. (ptr == NULL, size == 0) is a no-op, like cudaMalloc(0).
 * Allocating a pointer that is already live counts as a duplicate_alloc anomaly;
 * the old allocation is treated as freed and replaced by the new one. */
void memprof_alloc(memprof_t *m, int device, const void *ptr, size_t size, memprof_memory_kind kind);

/* Frees the live allocation starting at ptr. free(NULL) is a no-op. */
void memprof_free(memprof_t *m, const void *ptr);

/* An allocation request the allocator rejected (for example, out of memory). */
void memprof_alloc_failed(memprof_t *m, int device, size_t size);

/* Marks the run as incomplete: some allocations were not reported (for
 * example, an unsupported allocation API was called). The text report labels
 * peaks as lower bounds, but this assumes otherwise correct events: missing
 * frees or incorrect sizes can overcount. Reasons are de-duplicated and counted. */
void memprof_mark_incomplete(memprof_t *m, const char *reason);

/* ---- queries ---- */

typedef struct {
  size_t current, peak;                  /* MEMPROF_DEVICE bytes */
  size_t managed_current, managed_peak;  /* MEMPROF_MANAGED bytes */
  uint64_t n_allocs, n_frees;            /* device + managed events on this device */
  uint64_t n_failed;
  size_t largest_failed;
} memprof_device_stats;

typedef struct {
  int num_devices;
  size_t current_total, peak_total;  /* MEMPROF_DEVICE bytes summed across devices; peak_total
                                        is the peak of the sum, not the sum of peaks */
  size_t host_pinned_current, host_pinned_peak;
  uint64_t live_allocs;              /* all kinds */

  /* anomalies */
  uint64_t unknown_frees;    /* free of a pointer that is not live */
  uint64_t invalid_args;     /* out-of-range device or unknown kind; the event is ignored */
  uint64_t duplicate_allocs; /* alloc of a pointer that is already live */
  uint64_t null_allocs;      /* alloc with ptr == NULL and size > 0; ignored */
  uint64_t internal_errors;  /* the profiler itself ran out of memory; marks the run incomplete */

  int incomplete;            /* nonzero: an allocation coverage gap or internal error was recorded */
} memprof_summary;

/* Returns 0, or -1 for NULL m/out or an out-of-range device.
 * Unlike phase queries, leaves a non-NULL output unchanged on failure. */
int memprof_get_device_stats(const memprof_t *m, int device, memprof_device_stats *out);
void memprof_get_summary(const memprof_t *m, memprof_summary *out);

/* ---- phase working sets (explicit access annotations; no CUDA dependency) ----
 *
 * A working set is the union of byte ranges accessed in ONE phase, summed
 * across allocation lifetimes. Reads and writes share the same union. Freeing
 * an allocation does not subtract its contribution; reusing its address starts
 * a new lifetime. This measures a phase footprint, not simultaneous residency.
 *
 * There is one active phase per profiler, shared by all calling threads. The
 * caller coordinates boundaries with workers. Mutex acquisition orders events;
 * the library cannot infer application iterations or GPU completion times.
 */
#define MEMPROF_PHASE_LABEL_MAX 127

typedef enum {
  MEMPROF_ACCESS_READ = 0,
  MEMPROF_ACCESS_WRITE = 1,
  MEMPROF_ACCESS_READ_WRITE = 2,
} memprof_access_kind;

typedef enum {
  MEMPROF_PHASE_ACTIVE = 0,
  MEMPROF_PHASE_LAST_COMPLETED = 1,
} memprof_phase_selection;

typedef struct {
  size_t device_bytes, managed_bytes; /* allocation owner, not access executor */
} memprof_phase_device_stats;

typedef struct {
  uint64_t phase_id;
  char label[MEMPROF_PHASE_LABEL_MAX + 1]; /* owned snapshot; no borrowed pointers */
  int active;       /* nonzero means the phase is still accumulating (partial) */
  int incomplete;   /* missing/invalid access events or allocation coverage */
  size_t device_bytes, managed_bytes, host_pinned_bytes;
  uint64_t access_events; /* accepted nonempty events, including repeated ranges */
  uint64_t read_events, write_events, read_write_events; /* mutually exclusive */
  uint64_t unknown_allocations, invalid_ranges, invalid_access_kinds;
  uint64_t dropped_access_events, internal_errors, arithmetic_overflows;
} memprof_phase_stats;

typedef struct {
  int enabled, active; /* enabled only after the first successful begin */
  uint64_t completed_phases;
  size_t peak_phase_device_bytes; /* maximum COMPLETED phase's combined total */
  uint64_t invalid_phase_transitions;
  uint64_t internal_errors; /* working-set bookkeeping only, not allocation stats */
} memprof_working_set_summary;

/* Begin returns 0 on success, -1 on invalid nesting, a label longer than
 * MEMPROF_PHASE_LABEL_MAX bytes, exhausted phase IDs, or NULL m. NULL label means
 * an empty label. Labels are copied. A rejected begin leaves both saved phases
 * intact. Allocation statistics are never reset by phase operations. */
int memprof_phase_begin(memprof_t *m, const char *label);

/* Record [offset, offset + length) within the LIVE allocation identified by
 * its EXACT base pointer. The profiler never dereferences that pointer. A caller
 * with an interior pointer must resolve the base and offset itself.
 *
 * Returns 0 for accepted events and no-ops (NULL m, outside a phase, or zero
 * length). Returns -1 for an unknown base, invalid kind/range, bookkeeping OOM,
 * or byte-total overflow. Failed nonempty events mark only the active working
 * set incomplete and leave its byte union unchanged. No clipping is performed.
 */
int memprof_access(memprof_t *m, const void *allocation_base, size_t offset,
                   size_t length, memprof_access_kind kind);

/* End saves the phase as LAST_COMPLETED and releases interval storage. It
 * returns -1 if no phase is active (including NULL m), otherwise 0. The previous
 * completed phase is replaced; export it before ending the next phase if needed.
 */
int memprof_phase_end(memprof_t *m);

/* Missing access instrumentation is separate from missing allocation events.
 * Reasons are deduplicated within the active phase, capped at 32 distinct
 * strings; excess reasons are counted. Outside a phase / NULL m is a no-op.
 * 'Complete' means complete according to caller declarations, not independently
 * verified coverage of actual hardware accesses. */
void memprof_mark_access_incomplete(memprof_t *m, const char *reason);

/* Phase queries return -1 for an absent phase, invalid selection/device, NULL
 * profiler, or NULL output. Non-NULL outputs are zeroed on failure. Each query
 * is a locked snapshot; separate calls need not describe the same instant. */
int memprof_get_phase_stats(const memprof_t *m, memprof_phase_selection selection,
                            memprof_phase_stats *out);
int memprof_get_phase_device_stats(const memprof_t *m, memprof_phase_selection selection,
                                   int device, memprof_phase_device_stats *out);
void memprof_get_working_set_summary(const memprof_t *m, memprof_working_set_summary *out);

/* ---- reports ---- */

/* Each returns 0, or -1 for NULL m/out or a write error.
 * Callers own FILE lifetime; check fflush/fclose for deferred write errors. */
int memprof_write_json(const memprof_t *m, FILE *out);
int memprof_write_text(const memprof_t *m, FILE *out);

/* Write one selected phase as a standalone JSON object followed by a newline.
 * Repeated writes to the same stream form JSON Lines. Returns -1 for an absent
 * phase, invalid arguments, or a write error. Does not end or reset a phase.
 * Callers own FILE lifetime and must check fflush/fclose for buffered errors. */
int memprof_write_phase_json(const memprof_t *m, memprof_phase_selection selection, FILE *out);

#ifdef MEMPROF_TESTING
/* Test-build-only fault injection; absent from the production library. Fail
 * working-set interval/reason allocations after n successes; -1 disables it.
 * Allocation tracking and profiler construction are deliberately unaffected. */
void memprof_test_fail_after(memprof_t *m, long n);
#endif

#ifdef __cplusplus
}
#endif
