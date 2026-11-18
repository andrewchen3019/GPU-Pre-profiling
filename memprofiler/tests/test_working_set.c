#define _POSIX_C_SOURCE 200809L
#include "memprof.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* These are opaque allocation identities, never memory to read or write. Small
 * byte sizes keep the independent reference model cheap; tests for SIZE_MAX
 * below verify that implementation storage does not scale with buffer size. */
#define P(n) ((const void *)(uintptr_t)(n))
static int checks, failures;
#define CHECK(c) do { checks++; if (!(c)) { failures++; \
  fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #c); } } while (0)

static memprof_phase_stats phase(memprof_t *m, memprof_phase_selection which) {
  memprof_phase_stats s;
  CHECK(memprof_get_phase_stats(m, which, &s) == 0);
  return s;
}

static memprof_working_set_summary summary(memprof_t *m) {
  memprof_working_set_summary s;
  memprof_get_working_set_summary(m, &s);
  return s;
}

static void test_union_and_iterations(void) {
  memprof_t *m = memprof_create(2);
  CHECK(m != NULL);
  memprof_alloc(m, 0, P(4096), 64, MEMPROF_DEVICE);
  CHECK(memprof_access(m, P(4096), 0, 64, MEMPROF_ACCESS_READ) == 0);
  CHECK(!summary(m).enabled);
  char label[] = "iteration";
  CHECK(memprof_phase_begin(m, label) == 0);
  label[0] = 'X'; /* The profiler must own an independent label copy. */
  CHECK(strcmp(phase(m, MEMPROF_PHASE_ACTIVE).label, "iteration") == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 0);
  CHECK(memprof_access(m, P(4096), 0, 16, MEMPROF_ACCESS_READ) == 0);
  CHECK(memprof_access(m, P(4096), 8, 16, MEMPROF_ACCESS_WRITE) == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 24);
  CHECK(memprof_access(m, P(4096), 8, 4, MEMPROF_ACCESS_READ_WRITE) == 0);
  CHECK(memprof_access(m, P(4096), 32, 8, MEMPROF_ACCESS_READ) == 0);
  CHECK(memprof_access(m, P(4096), 24, 8, MEMPROF_ACCESS_READ) == 0);
  memprof_phase_stats s = phase(m, MEMPROF_PHASE_ACTIVE);
  CHECK(s.device_bytes == 40 && s.access_events == 5);
  CHECK(s.read_events == 3 && s.write_events == 1 && s.read_write_events == 1);
  CHECK(s.active && !s.incomplete);
  CHECK(summary(m).peak_phase_device_bytes == 0); /* completed phases only */
  CHECK(memprof_phase_end(m) == 0);
  CHECK(summary(m).peak_phase_device_bytes == 40);

  CHECK(memprof_phase_begin(m, "iteration") == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).phase_id == 2);
  CHECK(phase(m, MEMPROF_PHASE_LAST_COMPLETED).device_bytes == 40);
  CHECK(memprof_access(m, P(4096), 0, 8, MEMPROF_ACCESS_READ) == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 8);
  CHECK(memprof_phase_end(m) == 0);
  CHECK(summary(m).completed_phases == 2 && summary(m).peak_phase_device_bytes == 40);
  memprof_summary allocations;
  memprof_get_summary(m, &allocations);
  CHECK(allocations.current_total == 64 && allocations.peak_total == 64);
  memprof_destroy(m);
}

static void test_lifetimes_and_kinds(void) {
  memprof_t *m = memprof_create(2);
  CHECK(memprof_phase_begin(m, NULL) == 0);
  memprof_alloc(m, 0, P(1), 100, MEMPROF_DEVICE);
  CHECK(memprof_access(m, P(1), 0, 100, MEMPROF_ACCESS_READ) == 0);
  memprof_free(m, P(1));
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 100);
  memprof_alloc(m, 1, P(1), 80, MEMPROF_DEVICE);
  CHECK(memprof_access(m, P(1), 0, 80, MEMPROF_ACCESS_WRITE) == 0);
  memprof_free(m, P(1));
  memprof_alloc(m, 1, P(2), 30, MEMPROF_MANAGED);
  memprof_alloc(m, -999, P(3), 40, MEMPROF_HOST_PINNED);
  CHECK(memprof_access(m, P(2), 2, 10, MEMPROF_ACCESS_READ) == 0);
  CHECK(memprof_access(m, P(3), 4, 20, MEMPROF_ACCESS_WRITE) == 0);
  memprof_phase_device_stats d;
  CHECK(memprof_get_phase_device_stats(m, MEMPROF_PHASE_ACTIVE, 0, &d) == 0);
  CHECK(d.device_bytes == 100 && d.managed_bytes == 0);
  CHECK(memprof_get_phase_device_stats(m, MEMPROF_PHASE_ACTIVE, 1, &d) == 0);
  CHECK(d.device_bytes == 80 && d.managed_bytes == 10);
  memprof_phase_stats s = phase(m, MEMPROF_PHASE_ACTIVE);
  CHECK(s.device_bytes == 180 && s.managed_bytes == 10 && s.host_pinned_bytes == 20);
  CHECK(!s.incomplete);
  memprof_summary a;
  memprof_get_summary(m, &a);
  CHECK(a.peak_total == 100); /* historical phase union can exceed allocation peak */
  CHECK(memprof_phase_end(m) == 0);

  /* Independent per-device peaks must not be added to derive the phase maximum. */
  CHECK(memprof_phase_begin(m, "next") == 0);
  memprof_alloc(m, 1, P(4), 150, MEMPROF_DEVICE);
  CHECK(memprof_access(m, P(4), 0, 150, MEMPROF_ACCESS_READ) == 0);
  CHECK(memprof_phase_end(m) == 0);
  CHECK(summary(m).peak_phase_device_bytes == 180);
  memprof_destroy(m);
}

static void test_invalid_and_overflow(void) {
  memprof_t *m = memprof_create(1);
  memprof_phase_stats s;
  CHECK(memprof_get_phase_stats(m, MEMPROF_PHASE_ACTIVE, &s) == -1 && s.phase_id == 0);
  CHECK(memprof_phase_end(m) == -1);
  char long_label[MEMPROF_PHASE_LABEL_MAX + 2];
  memset(long_label, 'a', sizeof long_label);
  long_label[sizeof long_label - 1] = 0;
  CHECK(memprof_phase_begin(m, long_label) == -1);
  long_label[MEMPROF_PHASE_LABEL_MAX] = 0;
  CHECK(memprof_phase_begin(m, long_label) == 0);
  CHECK(memprof_phase_begin(m, "nested") == -1);
  CHECK(summary(m).invalid_phase_transitions == 3);
  CHECK(!phase(m, MEMPROF_PHASE_ACTIVE).incomplete); /* rejected transitions preserve phase */
  memprof_alloc(m, 0, P(1), 64, MEMPROF_DEVICE);
  CHECK(memprof_access(m, NULL, SIZE_MAX, 0, (memprof_access_kind)99) == 0);
  CHECK(memprof_access(m, NULL, 0, 1, MEMPROF_ACCESS_READ) == -1);
  CHECK(memprof_access(m, P(2), 0, 1, MEMPROF_ACCESS_READ) == -1);
  CHECK(memprof_access(m, P(1), 0, 1, (memprof_access_kind)99) == -1);
  CHECK(memprof_access(m, P(1), SIZE_MAX, 2, MEMPROF_ACCESS_READ) == -1);
  CHECK(memprof_access(m, P(1), 63, 2, MEMPROF_ACCESS_READ) == -1);
  CHECK(memprof_access(m, P(1), 64, 1, MEMPROF_ACCESS_READ) == -1);
  CHECK(memprof_access(m, P(1), 63, 1, MEMPROF_ACCESS_READ) == 0);
  s = phase(m, MEMPROF_PHASE_ACTIVE);
  CHECK(s.unknown_allocations == 2 && s.invalid_ranges == 3 && s.invalid_access_kinds == 1);
  CHECK(s.dropped_access_events == 6 && s.device_bytes == 1 && s.incomplete);
  memprof_summary a;
  memprof_get_summary(m, &a);
  CHECK(!a.incomplete); /* access errors cannot pollute allocation completeness */
  CHECK(memprof_phase_end(m) == 0);
  CHECK(memprof_access(m, P(99), 0, 1, MEMPROF_ACCESS_READ) == 0);
  CHECK(memprof_phase_begin(m, "overflow") == 0);
  memprof_free(m, P(1));
  memprof_alloc(m, 0, P(1), SIZE_MAX, MEMPROF_DEVICE);
  CHECK(memprof_access(m, P(1), 0, SIZE_MAX, MEMPROF_ACCESS_READ) == 0);
  memprof_free(m, P(1));
  memprof_alloc(m, 0, P(1), 1, MEMPROF_DEVICE);
  CHECK(memprof_access(m, P(1), 0, 1, MEMPROF_ACCESS_READ) == -1);
  s = phase(m, MEMPROF_PHASE_ACTIVE);
  CHECK(s.device_bytes == SIZE_MAX && s.arithmetic_overflows == 1 && s.access_events == 1);
  CHECK(memprof_phase_end(m) == 0);
  CHECK(memprof_phase_begin(m, "after overflow") == 0);
  CHECK(memprof_access(m, P(1), 0, 1, MEMPROF_ACCESS_READ) == 0);
  CHECK(!phase(m, MEMPROF_PHASE_ACTIVE).incomplete);
  memprof_destroy(m);
}

static void test_map_ownership(void) {
  memprof_t *m = memprof_create(1);
  CHECK(memprof_phase_begin(m, "rehash and delete") == 0);
  /* Cross several map growth thresholds with owned interval vectors. Then
   * delete alternating slots to exercise backward-shift pointer ownership. */
  for (int i = 1; i <= 3000; i++) {
    memprof_alloc(m, 0, P(i * 256), 64, MEMPROF_DEVICE);
    CHECK(memprof_access(m, P(i * 256), 0, 8, MEMPROF_ACCESS_READ) == 0);
  }
  for (int i = 1; i <= 3000; i += 2) memprof_free(m, P(i * 256));
  for (int i = 2; i <= 3000; i += 2)
    CHECK(memprof_access(m, P(i * 256), 4, 8, MEMPROF_ACCESS_READ) == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 3000 * 8 + 1500 * 4);
  memprof_alloc(m, 0, P(512), 16, MEMPROF_DEVICE); /* duplicate lifetime */
  CHECK(memprof_access(m, P(512), 0, 16, MEMPROF_ACCESS_READ) == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 30016);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).incomplete);
  CHECK(memprof_phase_end(m) == 0);
  CHECK(memprof_phase_begin(m, "clean ranges") == 0);
  CHECK(memprof_access(m, P(512), 0, 16, MEMPROF_ACCESS_READ) == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 16);
  memprof_destroy(m); /* also exercise destruction with active range ownership */
}

static uint64_t state = UINT64_C(0x123456789abcd);
static unsigned random_number(void) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return (unsigned)state;
}

static void test_byte_reference_model(void) {
  enum { SLOTS = 160, BYTES = 97 };
  /* A byte-by-byte oracle deliberately uses a different algorithm from the
   * interval implementation. Totals retain freed lifetimes; only live bitmaps
   * reset on free/reallocation or a phase boundary. */
  unsigned char touched[SLOTS][BYTES] = {{0}};
  int live[SLOTS] = {0};
  size_t totals[3] = {0};
  memprof_t *m = memprof_create(2);
  CHECK(memprof_phase_begin(m, "random") == 0);
  for (int op = 0; op < 30000; op++) {
    unsigned slot = random_number() % SLOTS;
    const void *ptr = P(0x10000 + slot * 256);
    if (op && op % 997 == 0) {
      CHECK(memprof_phase_end(m) == 0);
      CHECK(memprof_phase_begin(m, "random") == 0);
      memset(totals, 0, sizeof totals);
      memset(touched, 0, sizeof touched);
    }
    if (!live[slot]) {
      memprof_alloc(m, slot % 2, ptr, BYTES, (memprof_memory_kind)(slot % 3));
      live[slot] = 1;
      memset(touched[slot], 0, BYTES);
    } else if (random_number() % 11 == 0) {
      memprof_free(m, ptr);
      live[slot] = 0;
    } else {
      size_t offset = random_number() % BYTES;
      size_t len = random_number() % (BYTES - offset + 1);
      CHECK(memprof_access(m, ptr, offset, len, (memprof_access_kind)(op % 3)) == 0);
      for (size_t j = offset; j < offset + len; j++)
        if (!touched[slot][j]) {
          touched[slot][j] = 1;
          totals[slot % 3]++;
        }
    }
    memprof_phase_stats s = phase(m, MEMPROF_PHASE_ACTIVE);
    CHECK(s.device_bytes == totals[MEMPROF_DEVICE]);
    CHECK(s.managed_bytes == totals[MEMPROF_MANAGED]);
    CHECK(s.host_pinned_bytes == totals[MEMPROF_HOST_PINNED]);
    CHECK(!s.incomplete);
  }
  memprof_destroy(m);
}

struct worker_arg { memprof_t *m; int id, failed; };
static void *access_worker(void *arg) {
  struct worker_arg *a = arg;
  for (int i = 0; i < 2000; i++) {
    if (memprof_access(a->m, P(1), (size_t)a->id * 8, 16, MEMPROF_ACCESS_READ) != 0)
      a->failed = 1;
    memprof_phase_stats s;
    if (memprof_get_phase_stats(a->m, MEMPROF_PHASE_ACTIVE, &s) != 0 || s.device_bytes > 72)
      a->failed = 1;
  }
  return NULL;
}

static void test_concurrent_accesses(void) {
  memprof_t *m = memprof_create(1);
  memprof_alloc(m, 0, P(1), 128, MEMPROF_DEVICE);
  CHECK(memprof_phase_begin(m, "threads") == 0);
  pthread_t threads[8];
  struct worker_arg args[8];
  for (int i = 0; i < 8; i++) {
    args[i] = (struct worker_arg){m, i, 0};
    if (pthread_create(&threads[i], NULL, access_worker, &args[i]) != 0) abort();
  }
  for (int i = 0; i < 8; i++) {
    CHECK(pthread_join(threads[i], NULL) == 0);
    CHECK(!args[i].failed);
  }
  memprof_phase_stats s = phase(m, MEMPROF_PHASE_ACTIVE);
  CHECK(s.device_bytes == 72 && s.access_events == 16000);
  memprof_destroy(m);
}

static void test_failure_injection(void) {
  memprof_t *m = memprof_create(1);
  memprof_alloc(m, 0, P(1), 100, MEMPROF_DEVICE);
  CHECK(memprof_phase_begin(m, "oom") == 0);
  memprof_test_fail_after(m, 0);
  CHECK(memprof_access(m, P(1), 0, 2, MEMPROF_ACCESS_READ) == -1);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 0);
  memprof_test_fail_after(m, -1);
  for (size_t i = 0; i < 4; i++)
    CHECK(memprof_access(m, P(1), i * 4, 2, MEMPROF_ACCESS_READ) == 0);
  memprof_test_fail_after(m, 0); /* next disjoint range must grow the vector */
  CHECK(memprof_access(m, P(1), 20, 2, MEMPROF_ACCESS_READ) == -1);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 8);
  CHECK(memprof_access(m, P(1), 0, 14, MEMPROF_ACCESS_READ) == 0); /* merge needs no allocation */
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 14);
  memprof_mark_access_incomplete(m, "reason allocation also fails");
  memprof_phase_stats s = phase(m, MEMPROF_PHASE_ACTIVE);
  CHECK(s.incomplete && s.internal_errors == 3 && s.dropped_access_events == 2);
  CHECK(summary(m).internal_errors == 3);
  memprof_summary a;
  memprof_get_summary(m, &a);
  CHECK(!a.incomplete && a.internal_errors == 0);
  memprof_test_fail_after(m, -1);
  CHECK(memprof_access(m, P(1), 20, 2, MEMPROF_ACCESS_READ) == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).device_bytes == 16);
  CHECK(memprof_phase_end(m) == 0);
  CHECK(memprof_phase_begin(m, "recovery") == 0);
  CHECK(!phase(m, MEMPROF_PHASE_ACTIVE).incomplete);
  CHECK(memprof_access(m, P(1), 0, 100, MEMPROF_ACCESS_READ) == 0);
  memprof_destroy(m);
}

static void test_query_contracts(void) {
  memprof_t *m = memprof_create(0);
  memprof_phase_stats s;
  memprof_phase_device_stats d;
  CHECK(memprof_phase_begin(NULL, NULL) == -1);
  CHECK(memprof_phase_end(NULL) == -1);
  CHECK(memprof_access(NULL, NULL, 0, 1, MEMPROF_ACCESS_READ) == 0);
  memprof_mark_access_incomplete(NULL, "x");
  CHECK(memprof_get_phase_stats(NULL, MEMPROF_PHASE_ACTIVE, &s) == -1 && s.phase_id == 0);
  CHECK(memprof_get_phase_stats(m, MEMPROF_PHASE_ACTIVE, NULL) == -1);
  CHECK(memprof_get_phase_device_stats(NULL, MEMPROF_PHASE_ACTIVE, 0, &d) == -1);
  CHECK(memprof_get_phase_device_stats(m, MEMPROF_PHASE_ACTIVE, 0, NULL) == -1);
  CHECK(memprof_get_phase_device_stats(m, MEMPROF_PHASE_ACTIVE, 0, &d) == -1);
  CHECK(memprof_write_phase_json(m, MEMPROF_PHASE_ACTIVE, stdout) == -1);
  CHECK(memprof_write_phase_json(NULL, MEMPROF_PHASE_ACTIVE, stdout) == -1);
  CHECK(memprof_phase_begin(m, "zero devices") == 0);
  CHECK(memprof_get_phase_stats(m, (memprof_phase_selection)99, &s) == -1);
  CHECK(memprof_write_phase_json(m, MEMPROF_PHASE_ACTIVE, NULL) == -1);
  CHECK(memprof_phase_end(m) == 0);
  CHECK(phase(m, MEMPROF_PHASE_LAST_COMPLETED).device_bytes == 0);
  CHECK(!summary(NULL).enabled);
  memprof_get_working_set_summary(m, NULL);
  memprof_destroy(m);
}

static void test_text_and_write_errors(void) {
  memprof_t *m = memprof_create(0);
  CHECK(memprof_phase_begin(m, "partial\nphase") == 0);
  /* Zero-device profilers still support host-pinned phase measurements. */
  memprof_alloc(m, 999, P(1), 20, MEMPROF_HOST_PINNED);
  CHECK(memprof_access(m, P(1), 0, 10, MEMPROF_ACCESS_WRITE) == 0);
  CHECK(memprof_access(m, P(1), 20, 1, MEMPROF_ACCESS_READ) == -1);
  memprof_mark_access_incomplete(m, NULL);
  char *buf = NULL;
  size_t len = 0;
  FILE *f = open_memstream(&buf, &len);
  if (!f) abort();
  CHECK(memprof_write_text(m, f) == 0);
  CHECK(fclose(f) == 0);
  CHECK(strstr(buf, "ACTIVE/PARTIAL, INCOMPLETE") != NULL);
  CHECK(strstr(buf, "partial\\nphase") == NULL); /* control bytes use JSON \\u escaping */
  CHECK(strstr(buf, "partial\\u000aphase") != NULL);
  CHECK(strstr(buf, "host pinned 10 B") != NULL);
  CHECK(strstr(buf, "(unspecified)") != NULL);
  CHECK(strstr(buf, "1 invalid ranges") != NULL);
  free(buf);

  buf = NULL;
  f = open_memstream(&buf, &len);
  if (!f) abort();
  CHECK(memprof_write_phase_json(m, MEMPROF_PHASE_ACTIVE, f) == 0);
  CHECK(fclose(f) == 0);
  CHECK(strstr(buf, "\"devices\": []") != NULL);
  free(buf);

  /* Writing to a read-only POSIX stream must report a failure, release the
   * profiler lock, and leave the selected phase untouched. No disk-full setup
   * or potentially disruptive descriptor manipulation is needed. */
  f = fopen("/dev/null", "r");
  if (!f) abort();
  CHECK(memprof_write_phase_json(m, MEMPROF_PHASE_ACTIVE, f) == -1);
  clearerr(f);
  CHECK(memprof_write_json(m, f) == -1);
  clearerr(f);
  CHECK(memprof_write_text(m, f) == -1);
  fclose(f);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).host_pinned_bytes == 10);
  memprof_destroy(m);
}

/* Emit real reports for a Python parser to validate schema, numeric types,
 * reason bounds, and escaping, rather than relying only on substring tests. */
static void write_report_fixtures(const char *path) {
  FILE *f = fopen(path, "w");
  if (!f) { perror(path); failures++; return; }
  memprof_t *m = memprof_create(2);
  CHECK(memprof_write_json(m, f) == 0);
  CHECK(memprof_phase_begin(m, "iteration \"one\"\n\\") == 0);
  memprof_alloc(m, 1, P(1), 64, MEMPROF_DEVICE);
  CHECK(memprof_access(m, P(1), 0, 16, MEMPROF_ACCESS_READ) == 0);
  CHECK(memprof_access(m, P(1), 8, 16, MEMPROF_ACCESS_WRITE) == 0);
  CHECK(memprof_write_json(m, f) == 0);
  CHECK(memprof_write_phase_json(m, MEMPROF_PHASE_ACTIVE, f) == 0);
  memprof_mark_access_incomplete(m, "kernel \"unknown\"\n\\");
  memprof_mark_access_incomplete(m, "kernel \"unknown\"\n\\");
  for (int i = 0; i < 40; i++) {
    char reason[32];
    snprintf(reason, sizeof reason, "gap-%d", i);
    memprof_mark_access_incomplete(m, reason);
  }
  CHECK(memprof_phase_end(m) == 0);
  CHECK(memprof_write_phase_json(m, MEMPROF_PHASE_LAST_COMPLETED, f) == 0);
  CHECK(memprof_phase_begin(m, "second") == 0);
  CHECK(memprof_write_json(m, f) == 0);
  memprof_mark_incomplete(m, "missing allocation API");
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).incomplete);
  CHECK(memprof_phase_end(m) == 0);
  CHECK(memprof_phase_begin(m, "third") == 0);
  CHECK(phase(m, MEMPROF_PHASE_ACTIVE).incomplete);
  CHECK(memprof_write_json(m, f) == 0);
  CHECK(fclose(f) == 0);
  memprof_destroy(m);
}

int main(int argc, char **argv) {
  test_union_and_iterations();
  test_lifetimes_and_kinds();
  test_invalid_and_overflow();
  test_map_ownership();
  test_byte_reference_model();
  test_concurrent_accesses();
  test_failure_injection();
  test_query_contracts();
  test_text_and_write_errors();
  if (argc > 1) write_report_fixtures(argv[1]);
  printf("working set: %d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
