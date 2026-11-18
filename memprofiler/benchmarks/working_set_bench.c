#define _POSIX_C_SOURCE 200809L
#include "memprof.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* A deterministic CPU microbenchmark, not a GPU throughput measurement.
 * Three patterns expose the disabled cost, repeated-range fast/common case,
 * and interval-vector worst case (inserting disjoint ranges at the front).
 * A known-answer check prevents timing a broken or accidentally disabled path.
 */
static double now(void) {
  struct timespec t;
  if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) abort();
  return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

int main(void) {
  const size_t events = 8192;
  const char *names[] = {"outside_phase", "repeated_range", "fragmented_reverse"};
  int token;
  for (int pattern = 0; pattern < 3; pattern++) {
    memprof_t *m = memprof_create(1);
    if (!m) return 1;
    memprof_alloc(m, 0, &token, 2 * events, MEMPROF_DEVICE);
    if (pattern && memprof_phase_begin(m, names[pattern]) != 0) return 1;
    double start = now();
    for (size_t i = 0; i < events; i++) {
      size_t offset = pattern == 2 ? 2 * (events - i - 1) : 0;
      if (memprof_access(m, &token, offset, 1, MEMPROF_ACCESS_READ) != 0) return 1;
    }
    double duration = now() - start;
    size_t bytes = 0;
    double boundary_duration = 0;
    if (pattern) {
      memprof_phase_stats s;
      if (memprof_get_phase_stats(m, MEMPROF_PHASE_ACTIVE, &s) != 0) return 1;
      bytes = s.device_bytes;
      if (bytes != (pattern == 2 ? events : 1) || s.access_events != events || s.incomplete)
        return 1;
      start = now();
      if (memprof_phase_end(m) != 0) return 1;
      boundary_duration = now() - start;
    }
    printf("%s: events=%zu bytes=%zu ns/event=%.1f phase_end_us=%.1f\n",
           names[pattern], events, bytes, duration * 1e9 / events, boundary_duration * 1e6);
    memprof_destroy(m);
  }
  return 0;
}
