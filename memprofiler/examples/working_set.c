/* Standalone annotation example: no CUDA, fakecuda, or large buffers required.
 * In an application, replace these tokens with actual allocation base pointers
 * and report only the byte ranges that its instrumentation knows were accessed.
 */
#include "memprof.h"
#include <stdio.h>

#define MIB ((size_t)1024 * 1024)

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "Usage: %s phases.jsonl\n", argv[0]);
    return 2;
  }
  FILE *phases = fopen(argv[1], "w");
  if (!phases) { perror(argv[1]); return 1; }
  memprof_t *m = memprof_create(1);
  if (!m) { fclose(phases); return 1; }
  int input_token, output_token;
  memprof_alloc(m, 0, &input_token, 64 * MIB, MEMPROF_DEVICE);
  memprof_alloc(m, 0, &output_token, 32 * MIB, MEMPROF_DEVICE);
  int failed = 0;

  /* Iteration 1: the input ranges overlap, so 16 + 16 MiB contributes only
   * 24 MiB. The output contributes another 8 MiB: working set = 32 MiB.
   * Both full allocations are live throughout: allocated memory = 96 MiB. */
  failed |= memprof_phase_begin(m, "iteration 1") != 0;
  failed |= memprof_access(m, &input_token, 0, 16 * MIB, MEMPROF_ACCESS_READ) != 0;
  failed |= memprof_access(m, &input_token, 8 * MIB, 16 * MIB, MEMPROF_ACCESS_READ) != 0;
  failed |= memprof_access(m, &output_token, 0, 8 * MIB, MEMPROF_ACCESS_WRITE) != 0;
  failed |= memprof_phase_end(m) != 0;
  memprof_phase_stats measured;
  failed |= memprof_get_phase_stats(m, MEMPROF_PHASE_LAST_COMPLETED, &measured) != 0;
  if (measured.device_bytes != 32 * MIB) failed = 1;
  failed |= memprof_write_phase_json(m, MEMPROF_PHASE_LAST_COMPLETED, phases) != 0;

  /* Iteration 2: allocation records persist, access unions start empty.
   * The working set is 4 MiB even though iteration 1 touched the same range. */
  failed |= memprof_phase_begin(m, "iteration 2") != 0;
  failed |= memprof_access(m, &input_token, 0, 4 * MIB, MEMPROF_ACCESS_READ) != 0;
  failed |= memprof_get_phase_stats(m, MEMPROF_PHASE_ACTIVE, &measured) != 0;
  if (measured.device_bytes != 4 * MIB) failed = 1;
  failed |= memprof_phase_end(m) != 0;
  failed |= memprof_write_phase_json(m, MEMPROF_PHASE_LAST_COMPLETED, phases) != 0;

  memprof_free(m, &input_token);
  memprof_free(m, &output_token);
  /* stdout is machine-readable; the human summary goes to stderr. The full
   * report retains iteration 2 and the maximum (32 MiB), while the JSONL file
   * retains both iterations. Flushing/closing belongs to the caller. */
  failed |= memprof_write_json(m, stdout) != 0;
  failed |= memprof_write_text(m, stderr) != 0;
  failed |= fflush(stdout) != 0;
  failed |= fclose(phases) != 0;
  memprof_destroy(m);
  return failed ? 1 : 0;
}
