#define _POSIX_C_SOURCE 200809L
#include "memprof.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define MAX_REASONS 32
#define MAP_MIN_CAP 1024

/* Half-open offsets within an allocation, never real addresses. A sorted
 * vector of disjoint, non-adjacent intervals represents the exact byte union.
 * One interval can represent a multi-terabyte access with constant storage. */
struct interval {
  size_t begin, end;
};

struct entry {
  const void *ptr; /* NULL marks an empty slot */
  size_t size;
  int device;      /* -1 for host-pinned */
  memprof_memory_kind kind;
  struct interval *ranges;
  size_t n_ranges, ranges_cap;
};

struct reason {
  char *text;
  uint64_t count;
};

/* Only two phase snapshots are retained: active and latest completed. Their
 * device arrays are allocated once and swapped at phase end. Reason strings
 * belong to their snapshot; interval vectors belong to live map entries. */
struct phase {
  memprof_phase_stats stats;
  memprof_phase_device_stats *devices;
  struct reason reasons[MAX_REASONS];
  int n_reasons;
  uint64_t reasons_dropped;
};

struct memprof {
  pthread_mutex_t lock;
  int num_devices;
  memprof_device_stats *devices;

  size_t current_total, peak_total;
  size_t host_current, host_peak;

  /* live allocations, keyed by pointer */
  struct entry *map;
  size_t map_cap, map_count;

  uint64_t unknown_frees, invalid_args, duplicate_allocs, null_allocs, internal_errors;

  struct reason reasons[MAX_REASONS];
  int n_reasons;
  uint64_t reasons_dropped;

  struct phase active_phase, last_phase;
  memprof_working_set_summary ws;
  uint64_t next_phase_id;
#ifdef MEMPROF_TESTING
  long ws_fail_after;
#endif
};

static void access_incomplete_locked(struct memprof *m, const char *reason);

/* Queries take a const profiler but still need its lock. */
static pthread_mutex_t *lock_of(const memprof_t *m) { return (pthread_mutex_t *)&m->lock; }

static int valid_device(const struct memprof *m, int device) {
  return device >= 0 && device < m->num_devices;
}

static int valid_kind(memprof_memory_kind kind) {
  int k = (int)kind;
  return k == MEMPROF_DEVICE || k == MEMPROF_HOST_PINNED || k == MEMPROF_MANAGED;
}

/* ---- pointer map: open addressing, linear probing, load factor <= 1/2 ---- */

/*
finds entry's home bucket
entries can be displaced from their home bucket under open addressing
*/
static size_t home(const void *p, size_t cap) {
  uint64_t h = (uint64_t)(uintptr_t)p;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return (size_t)h & (cap - 1);
}

static size_t map_find(const struct memprof *m, const void *p) {
  for (size_t i = home(p, m->map_cap);; i = (i + 1) & (m->map_cap - 1)) {
    if (m->map[i].ptr == p) return i;
    if (!m->map[i].ptr) return SIZE_MAX;
  }
}

static void map_place(struct entry *map, size_t cap, struct entry e) {
  size_t i = home(e.ptr, cap);
  while (map[i].ptr) i = (i + 1) & (cap - 1);
  /* Moving an entry transfers its interval pointer, not a second ownership.
   * The old table is freed as raw storage after rehash, without freeing ranges. */
  map[i] = e;
}

/* e.ptr must not already be in the map. Returns -1 if growing the map fails. */
static int map_insert(struct memprof *m, struct entry e) {
  if (2 * (m->map_count + 1) > m->map_cap) {
    size_t cap = 2 * m->map_cap;
    struct entry *map = calloc(cap, sizeof *map);
    if (!map) return -1;
    for (size_t i = 0; i < m->map_cap; i++)
      if (m->map[i].ptr) map_place(map, cap, m->map[i]);
    free(m->map);
    m->map = map;
    m->map_cap = cap;
  }
  map_place(m->map, m->map_cap, e);
  m->map_count++;
  return 0;
}

/* Backward-shift deletion: later entries in the probe run move back into the
 * hole, so lookups never need tombstones. */
static void map_remove_at(struct memprof *m, size_t i) {
  size_t mask = m->map_cap - 1;
  for (size_t j = (i + 1) & mask; m->map[j].ptr; j = (j + 1) & mask) {
    size_t k = home(m->map[j].ptr, m->map_cap);
    /* The entry at j must stay put if its home slot lies cyclically in (i, j]. */
    int stays = i <= j ? (i < k && k <= j) : (i < k || k <= j);
    if (stays) continue;
    m->map[i] = m->map[j];
    i = j;
  }
  /* Shifted entries may own range vectors. Clear the entire vacated slot so
   * it cannot retain a stale alias to another live entry's vector. The caller
   * owns cleanup of the entry that was originally removed. */
  m->map[i] = (struct entry){0};
  m->map_count--;
}

/* ---- accounting ---- */

static void raise_peak(size_t *peak, size_t current) {
  if (current > *peak) *peak = current;
}

static void account_add(struct memprof *m, const struct entry *e) {
  if (e->kind == MEMPROF_HOST_PINNED) {
    m->host_current += e->size;
    raise_peak(&m->host_peak, m->host_current);
    return;
  }
  memprof_device_stats *d = &m->devices[e->device];
  d->n_allocs++;
  if (e->kind == MEMPROF_MANAGED) {
    d->managed_current += e->size;
    raise_peak(&d->managed_peak, d->managed_current);
    return;
  }
  d->current += e->size;
  raise_peak(&d->peak, d->current);
  m->current_total += e->size;
  raise_peak(&m->peak_total, m->current_total);
}

static void account_sub(struct memprof *m, const struct entry *e) {
  if (e->kind == MEMPROF_HOST_PINNED) {
    m->host_current -= e->size;
    return;
  }
  memprof_device_stats *d = &m->devices[e->device];
  d->n_frees++;
  if (e->kind == MEMPROF_MANAGED) {
    d->managed_current -= e->size;
    return;
  }
  d->current -= e->size;
  m->current_total -= e->size;
}

/* ---- lifecycle ---- */

memprof_t *memprof_create(int num_devices) {
  if (num_devices < 0) return NULL;
  struct memprof *m = calloc(1, sizeof *m);
  if (!m) return NULL;
  m->num_devices = num_devices;
  m->devices = calloc(num_devices ? (size_t)num_devices : 1, sizeof *m->devices);
  size_t ndev = num_devices ? (size_t)num_devices : 1;
  m->active_phase.devices = calloc(ndev, sizeof *m->active_phase.devices);
  m->last_phase.devices = calloc(ndev, sizeof *m->last_phase.devices);
#ifdef MEMPROF_TESTING
  m->ws_fail_after = -1;
#endif
  m->map_cap = MAP_MIN_CAP;
  m->map = calloc(m->map_cap, sizeof *m->map);
  if (!m->devices || !m->map || !m->active_phase.devices || !m->last_phase.devices ||
      pthread_mutex_init(&m->lock, NULL) != 0) {
    free(m->active_phase.devices);
    free(m->last_phase.devices);
    free(m->devices);
    free(m->map);
    free(m);
    return NULL;
  }
  return m;
}

void memprof_destroy(memprof_t *m) {
  if (!m) return;
  for (int i = 0; i < m->n_reasons; i++) free(m->reasons[i].text);
  for (size_t i = 0; i < m->map_cap; i++)
    if (m->map[i].ptr) free(m->map[i].ranges);
  for (int i = 0; i < m->active_phase.n_reasons; i++) free(m->active_phase.reasons[i].text);
  for (int i = 0; i < m->last_phase.n_reasons; i++) free(m->last_phase.reasons[i].text);
  free(m->active_phase.devices);
  free(m->last_phase.devices);
  pthread_mutex_destroy(&m->lock);
  free(m->map);
  free(m->devices);
  free(m);
}

/* ---- events ---- */

void memprof_alloc(memprof_t *m, int device, const void *ptr, size_t size, memprof_memory_kind kind) {
  if (!m || (!ptr && size == 0)) return;
  pthread_mutex_lock(&m->lock);
  if (!ptr) {
    m->null_allocs++;
  } else if (!valid_kind(kind) || (kind != MEMPROF_HOST_PINNED && !valid_device(m, device))) {
    m->invalid_args++;
  } else {
    /* A fresh record is a fresh allocation lifetime, even for an address used
     * earlier in this phase. No old access union is inherited. */
    struct entry e = {.ptr = ptr, .size = size,
                      .device = kind == MEMPROF_HOST_PINNED ? -1 : device, .kind = kind};
    size_t i = map_find(m, ptr);
    if (i != SIZE_MAX) {
      /* A free was missed; the old allocation can't still exist at this address. */
      m->duplicate_allocs++;
      account_sub(m, &m->map[i]);
      free(m->map[i].ranges);
      access_incomplete_locked(m, "duplicate allocation replaced a live lifetime");
      m->map[i] = e;
      account_add(m, &e);
    } else if (map_insert(m, e) == 0) {
      account_add(m, &e);
    } else {
      m->internal_errors++;
      access_incomplete_locked(m, "allocation bookkeeping failed");
    }
  }
  pthread_mutex_unlock(&m->lock);
}

void memprof_free(memprof_t *m, const void *ptr) {
  if (!m || !ptr) return;
  pthread_mutex_lock(&m->lock);
  size_t i = map_find(m, ptr);
  if (i == SIZE_MAX) {
    m->unknown_frees++;
  } else {
    struct entry e = m->map[i];
    map_remove_at(m, i);
    account_sub(m, &e);
    /* The phase totals are historical: retain bytes already touched even
     * though neither the allocation nor its interval vector remains live. */
    free(e.ranges);
  }
  pthread_mutex_unlock(&m->lock);
}

void memprof_alloc_failed(memprof_t *m, int device, size_t size) {
  if (!m) return;
  pthread_mutex_lock(&m->lock);
  if (!valid_device(m, device)) {
    m->invalid_args++;
  } else {
    memprof_device_stats *d = &m->devices[device];
    d->n_failed++;
    raise_peak(&d->largest_failed, size);
  }
  pthread_mutex_unlock(&m->lock);
}

void memprof_mark_incomplete(memprof_t *m, const char *reason) {
  if (!m) return;
  if (!reason) reason = "(unspecified)";
  pthread_mutex_lock(&m->lock);
  access_incomplete_locked(m, "allocation tracking incomplete");
  int i = 0;
  while (i < m->n_reasons && strcmp(m->reasons[i].text, reason) != 0) i++;
  if (i < m->n_reasons) {
    m->reasons[i].count++;
  } else if (m->n_reasons == MAX_REASONS) {
    m->reasons_dropped++;
  } else {
    char *text = strdup(reason);
    if (text)
      m->reasons[m->n_reasons++] = (struct reason){text, 1};
    else
      m->internal_errors++;
  }
  pthread_mutex_unlock(&m->lock);
}

/* ---- queries ---- */

static int incomplete_locked(const struct memprof *m) {
  return m->n_reasons > 0 || m->reasons_dropped > 0 || m->internal_errors > 0;
}

/* ---- working-set accounting ----
 *
 * All helpers in this section run with m->lock held. In particular, an access
 * cannot race a free or cross a phase boundary halfway through its update.
 * No helper reads application memory; pointers are opaque allocation keys.
 */
static void *ws_realloc(struct memprof *m, void *ptr, size_t bytes) {
#ifdef MEMPROF_TESTING
  if (m->ws_fail_after == 0) return NULL;
  if (m->ws_fail_after > 0) m->ws_fail_after--;
#else
  (void)m;
#endif
  return realloc(ptr, bytes);
}

#ifdef MEMPROF_TESTING
void memprof_test_fail_after(memprof_t *m, long n) {
  if (!m) return;
  pthread_mutex_lock(&m->lock);
  m->ws_fail_after = n;
  pthread_mutex_unlock(&m->lock);
}
#endif

static void ws_internal_error(struct memprof *m) {
  m->ws.internal_errors++;
  if (m->ws.active) {
    m->active_phase.stats.internal_errors++;
    m->active_phase.stats.incomplete = 1;
  }
}

static void access_incomplete_locked(struct memprof *m, const char *reason) {
  if (!m->ws.active) return;
  struct phase *p = &m->active_phase;
  p->stats.incomplete = 1; /* Set before allocating: failure must not hide the gap. */
  if (!reason) reason = "(unspecified)";
  int i = 0;
  while (i < p->n_reasons && strcmp(p->reasons[i].text, reason) != 0) i++;
  if (i < p->n_reasons) {
    p->reasons[i].count++;
  } else if (p->n_reasons == MAX_REASONS) {
    p->reasons_dropped++;
  } else {
    size_t len = strlen(reason) + 1;
    char *copy = ws_realloc(m, NULL, len);
    if (!copy) {
      p->reasons_dropped++;
      ws_internal_error(m);
    } else {
      memcpy(copy, reason, len);
      p->reasons[p->n_reasons++] = (struct reason){copy, 1};
    }
  }
}

void memprof_mark_access_incomplete(memprof_t *m, const char *reason) {
  if (!m) return;
  pthread_mutex_lock(&m->lock);
  access_incomplete_locked(m, reason);
  pthread_mutex_unlock(&m->lock);
}

/* Clear a snapshot without releasing its reusable per-device array. Completed
 * snapshots are immutable until the next end; beginning a phase preserves the
 * previous completed result so a caller can still inspect/export it. */
static void phase_clear(struct memprof *m, struct phase *p) {
  for (int i = 0; i < p->n_reasons; i++) free(p->reasons[i].text);
  memprof_phase_device_stats *devices = p->devices;
  memset(devices, 0, (size_t)m->num_devices * sizeof *devices);
  *p = (struct phase){.devices = devices};
}

int memprof_phase_begin(memprof_t *m, const char *label) {
  if (!m) return -1;
  if (!label) label = "";
  pthread_mutex_lock(&m->lock);
  size_t len = strnlen(label, MEMPROF_PHASE_LABEL_MAX + 1);
  if (m->ws.active || len > MEMPROF_PHASE_LABEL_MAX || m->next_phase_id == UINT64_MAX) {
    m->ws.invalid_phase_transitions++;
    pthread_mutex_unlock(&m->lock);
    return -1;
  }
  struct phase *p = &m->active_phase;
  p->stats.phase_id = ++m->next_phase_id;
  memcpy(p->stats.label, label, len + 1);
  p->stats.active = 1;
  m->ws.enabled = m->ws.active = 1;
  /* An incomplete allocation stream cannot resolve every possible access.
   * Import that uncertainty into each new phase, without conflating the two
   * sets of anomaly counters or ever modifying allocation completeness here. */
  if (incomplete_locked(m)) access_incomplete_locked(m, "allocation tracking incomplete");
  pthread_mutex_unlock(&m->lock);
  return 0;
}

int memprof_phase_end(memprof_t *m) {
  if (!m) return -1;
  pthread_mutex_lock(&m->lock);
  if (!m->ws.active) {
    m->ws.invalid_phase_transitions++;
    pthread_mutex_unlock(&m->lock);
    return -1;
  }
  /* Eager cleanup costs O(map capacity) at a boundary but releases all interval
   * storage, including vectors on persistent allocations untouched next time.
   * This avoids hidden memory growth across iterations. No generation counter
   * is needed: each lifetime owns its vector, and every phase ends with none. */
  for (size_t i = 0; i < m->map_cap; i++) {
    struct entry *e = &m->map[i];
    if (!e->ptr) continue;
    free(e->ranges);
    e->ranges = NULL;
    e->n_ranges = e->ranges_cap = 0;
  }
  phase_clear(m, &m->last_phase);
  struct phase empty = m->last_phase;
  m->last_phase = m->active_phase;
  m->active_phase = empty;
  m->last_phase.stats.active = 0;
  m->ws.active = 0;
  m->ws.completed_phases++;
  raise_peak(&m->ws.peak_phase_device_bytes, m->last_phase.stats.device_bytes);
  pthread_mutex_unlock(&m->lock);
  return 0;
}

int memprof_access(memprof_t *m, const void *base, size_t offset,
                   size_t length, memprof_access_kind kind) {
  if (!m) return 0;
  pthread_mutex_lock(&m->lock);
  /* Explicit phases are opt-in; setup/warmup accesses outside them are ignored.
   * A zero-byte access has no footprint and does not need a valid pointer. */
  if (!m->ws.active || length == 0) {
    pthread_mutex_unlock(&m->lock);
    return 0;
  }
  memprof_phase_stats *s = &m->active_phase.stats;
  size_t slot = base ? map_find(m, base) : SIZE_MAX;
  if (kind != MEMPROF_ACCESS_READ && kind != MEMPROF_ACCESS_WRITE &&
      kind != MEMPROF_ACCESS_READ_WRITE) {
    s->invalid_access_kinds++;
    goto dropped;
  }
  if (slot == SIZE_MAX) {
    s->unknown_allocations++;
    goto dropped;
  }
  struct entry *e = &m->map[slot];
  /* Subtraction after the offset check avoids overflowing offset + length. */
  if (offset > e->size || length > e->size - offset) {
    s->invalid_ranges++;
    goto dropped;
  }

  size_t first = 0, stop, begin = offset, end = offset + length, covered = 0;
  while (first < e->n_ranges && e->ranges[first].end < begin) first++;
  stop = first;
  /* Include touching intervals too. Expanding end while scanning allows a new
   * access to bridge several old ranges. 'covered' is their existing union size;
   * the difference from the merged span is precisely the newly touched bytes. */
  while (stop < e->n_ranges && e->ranges[stop].begin <= end) {
    struct interval r = e->ranges[stop++];
    if (r.begin < begin) begin = r.begin;
    if (r.end > end) end = r.end;
    covered += r.end - r.begin;
  }
  size_t delta = end - begin - covered;
  size_t *total, *device_total = NULL;
  if (e->kind == MEMPROF_HOST_PINNED) {
    total = &s->host_pinned_bytes;
  } else if (e->kind == MEMPROF_MANAGED) {
    total = &s->managed_bytes;
    device_total = &m->active_phase.devices[e->device].managed_bytes;
  } else {
    total = &s->device_bytes;
    device_total = &m->active_phase.devices[e->device].device_bytes;
  }
  /* Unlike allocation totals, a phase accumulates across freed lifetimes and
   * can overflow even if each live allocation fits size_t. Reject transactionally
   * before modifying the union, so reports never wrap to a plausible small value. */
  if (delta > SIZE_MAX - *total || (device_total && delta > SIZE_MAX - *device_total)) {
    s->arithmetic_overflows++;
    goto dropped;
  }
  size_t new_count = e->n_ranges - (stop - first) + 1;
  if (new_count > e->ranges_cap) {
    size_t cap = e->ranges_cap ? e->ranges_cap : 4;
    if (cap > SIZE_MAX / 2 / sizeof *e->ranges) {
      ws_internal_error(m);
      goto dropped;
    }
    if (e->ranges_cap) cap *= 2;
    struct interval *ranges = ws_realloc(m, e->ranges, cap * sizeof *ranges);
    if (!ranges) {
      ws_internal_error(m);
      goto dropped;
    }
    e->ranges = ranges;
    e->ranges_cap = cap;
  }
  /* All fallible work is complete. This commit moves the untouched suffix and
   * replaces the merged run with one interval. On any earlier failure, both the
   * vector and byte counters retained their previous valid values. */
  memmove(e->ranges + first + 1, e->ranges + stop,
          (e->n_ranges - stop) * sizeof *e->ranges);
  e->ranges[first] = (struct interval){begin, end};
  e->n_ranges = new_count;
  *total += delta;
  if (device_total) *device_total += delta;
  s->access_events++;
  if (kind == MEMPROF_ACCESS_READ) s->read_events++;
  else if (kind == MEMPROF_ACCESS_WRITE) s->write_events++;
  else s->read_write_events++;
  pthread_mutex_unlock(&m->lock);
  return 0;

dropped:
  /* Error counters are allocation-free evidence of incompleteness. Avoid
   * allocating a reason here: an OOM path must not need more memory to report. */
  s->dropped_access_events++;
  s->incomplete = 1;
  pthread_mutex_unlock(&m->lock);
  return -1;
}

static const struct phase *select_phase(const struct memprof *m, memprof_phase_selection which) {
  if (which == MEMPROF_PHASE_ACTIVE && m->ws.active) return &m->active_phase;
  if (which == MEMPROF_PHASE_LAST_COMPLETED && m->ws.completed_phases) return &m->last_phase;
  return NULL;
}

int memprof_get_phase_stats(const memprof_t *m, memprof_phase_selection which,
                            memprof_phase_stats *out) {
  if (!out) return -1;
  memset(out, 0, sizeof *out);
  if (!m) return -1;
  pthread_mutex_lock(lock_of(m));
  const struct phase *p = select_phase(m, which);
  if (p) *out = p->stats;
  pthread_mutex_unlock(lock_of(m));
  return p ? 0 : -1;
}

int memprof_get_phase_device_stats(const memprof_t *m, memprof_phase_selection which,
                                   int device, memprof_phase_device_stats *out) {
  if (!out) return -1;
  memset(out, 0, sizeof *out);
  if (!m || !valid_device(m, device)) return -1;
  pthread_mutex_lock(lock_of(m));
  const struct phase *p = select_phase(m, which);
  if (p) *out = p->devices[device];
  pthread_mutex_unlock(lock_of(m));
  return p ? 0 : -1;
}

void memprof_get_working_set_summary(const memprof_t *m, memprof_working_set_summary *out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  if (!m) return;
  pthread_mutex_lock(lock_of(m));
  *out = m->ws;
  pthread_mutex_unlock(lock_of(m));
}

static void summary_locked(const struct memprof *m, memprof_summary *s) {
  *s = (memprof_summary){
      .num_devices = m->num_devices,
      .current_total = m->current_total,
      .peak_total = m->peak_total,
      .host_pinned_current = m->host_current,
      .host_pinned_peak = m->host_peak,
      .live_allocs = m->map_count,
      .unknown_frees = m->unknown_frees,
      .invalid_args = m->invalid_args,
      .duplicate_allocs = m->duplicate_allocs,
      .null_allocs = m->null_allocs,
      .internal_errors = m->internal_errors,
      .incomplete = incomplete_locked(m),
  };
}

int memprof_get_device_stats(const memprof_t *m, int device, memprof_device_stats *out) {
  if (!m || !out || !valid_device(m, device)) return -1;
  pthread_mutex_lock(lock_of(m));
  *out = m->devices[device];
  pthread_mutex_unlock(lock_of(m));
  return 0;
}

void memprof_get_summary(const memprof_t *m, memprof_summary *out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  if (!m) return;
  pthread_mutex_lock(lock_of(m));
  summary_locked(m, out);
  pthread_mutex_unlock(lock_of(m));
}

/* ---- reports ---- */

static void json_string(FILE *f, const char *s) {
  fputc('"', f);
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\')
      fprintf(f, "\\%c", c);
    else if (c < 0x20)
      fprintf(f, "\\u%04x", c);
    else
      fputc(c, f);
  }
  fputc('"', f);
}

/* The same serializer is embedded in the full report and used by JSON Lines
 * export. Its caller holds the lock across the whole write: phase totals,
 * per-device totals, status and coverage reasons describe one consistent state. */
static void phase_json_locked(const struct memprof *m, const struct phase *p, FILE *f) {
  const memprof_phase_stats *s = &p->stats;
  fprintf(f, "{\"format_version\": 2, \"phase_id\": %" PRIu64 ", \"label\": ", s->phase_id);
  json_string(f, s->label);
  fprintf(f, ", \"status\": \"%s\", \"complete\": %s, "
             "\"device_bytes\": %zu, \"managed_bytes\": %zu, \"host_pinned_bytes\": %zu, "
             "\"access_events\": %" PRIu64 ", \"read_events\": %" PRIu64 ", "
             "\"write_events\": %" PRIu64 ", \"read_write_events\": %" PRIu64 ", \"devices\": [",
          s->active ? "active" : "completed", s->incomplete ? "false" : "true",
          s->device_bytes, s->managed_bytes, s->host_pinned_bytes,
          s->access_events, s->read_events, s->write_events, s->read_write_events);
  for (int i = 0; i < m->num_devices; i++)
    fprintf(f, "%s{\"device\": %d, \"device_bytes\": %zu, \"managed_bytes\": %zu}",
            i ? ", " : "", i, p->devices[i].device_bytes, p->devices[i].managed_bytes);
  fprintf(f, "], \"incomplete_reasons\": [");
  for (int i = 0; i < p->n_reasons; i++) {
    fprintf(f, "%s{\"reason\": ", i ? ", " : "");
    json_string(f, p->reasons[i].text);
    fprintf(f, ", \"count\": %" PRIu64 "}", p->reasons[i].count);
  }
  fprintf(f, "], \"incomplete_reasons_dropped\": %" PRIu64 ", \"anomalies\": {"
             "\"unknown_allocations\": %" PRIu64 ", \"invalid_ranges\": %" PRIu64 ", "
             "\"invalid_access_kinds\": %" PRIu64 ", \"dropped_access_events\": %" PRIu64 ", "
             "\"internal_errors\": %" PRIu64 ", \"arithmetic_overflows\": %" PRIu64 "}}",
          p->reasons_dropped, s->unknown_allocations, s->invalid_ranges,
          s->invalid_access_kinds, s->dropped_access_events, s->internal_errors,
          s->arithmetic_overflows);
}

int memprof_write_phase_json(const memprof_t *m, memprof_phase_selection which, FILE *f) {
  if (!m || !f) return -1;
  pthread_mutex_lock(lock_of(m));
  const struct phase *p = select_phase(m, which);
  if (p) {
    phase_json_locked(m, p, f);
    fputc('\n', f);
  }
  int result = p && !ferror(f) ? 0 : -1;
  pthread_mutex_unlock(lock_of(m));
  return result;
}

static void working_set_json_locked(const struct memprof *m, FILE *f) {
  fprintf(f, "  \"working_set\": {\"enabled\": %s, "
             "\"metric\": \"unique_bytes_per_allocation_lifetime\", "
             "\"coverage_basis\": \"caller_reported\", "
             "\"completed_phases\": %" PRIu64 ", \"peak_phase_device_bytes\": %zu, "
             "\"invalid_phase_transitions\": %" PRIu64 ", \"internal_errors\": %" PRIu64 ", "
             "\"active_phase\": ",
          m->ws.enabled ? "true" : "false", m->ws.completed_phases,
          m->ws.peak_phase_device_bytes, m->ws.invalid_phase_transitions, m->ws.internal_errors);
  if (m->ws.active) phase_json_locked(m, &m->active_phase, f);
  else fprintf(f, "null");
  fprintf(f, ", \"last_completed_phase\": ");
  if (m->ws.completed_phases) phase_json_locked(m, &m->last_phase, f);
  else fprintf(f, "null");
  fprintf(f, "},\n");
}

int memprof_write_json(const memprof_t *m, FILE *f) {
  if (!m || !f) return -1;
  pthread_mutex_lock(lock_of(m));
  memprof_summary s;
  summary_locked(m, &s);

  fprintf(f, "{\n");
  fprintf(f, "  \"format_version\": 2,\n");
  fprintf(f, "  \"complete\": %s,\n", s.incomplete ? "false" : "true");
  fprintf(f, "  \"num_devices\": %d,\n", s.num_devices);
  fprintf(f, "  \"peak_total_bytes\": %zu,\n", s.peak_total);
  fprintf(f, "  \"current_total_bytes\": %zu,\n", s.current_total);
  fprintf(f, "  \"live_allocations\": %" PRIu64 ",\n", s.live_allocs);

  fprintf(f, "  \"devices\": [");
  for (int i = 0; i < m->num_devices; i++) {
    const memprof_device_stats *d = &m->devices[i];
    fprintf(f,
            "%s\n    {\"device\": %d, \"peak_bytes\": %zu, \"current_bytes\": %zu, "
            "\"managed_peak_bytes\": %zu, \"managed_current_bytes\": %zu, "
            "\"allocs\": %" PRIu64 ", \"frees\": %" PRIu64 ", \"failed_allocs\": %" PRIu64 ", "
            "\"largest_failed_bytes\": %zu}",
            i ? "," : "", i, d->peak, d->current, d->managed_peak, d->managed_current,
            d->n_allocs, d->n_frees, d->n_failed, d->largest_failed);
  }
  fprintf(f, "%s],\n", m->num_devices ? "\n  " : "");

  fprintf(f, "  \"host_pinned\": {\"peak_bytes\": %zu, \"current_bytes\": %zu},\n",
          s.host_pinned_peak, s.host_pinned_current);

  fprintf(f, "  \"incomplete_reasons\": [");
  for (int i = 0; i < m->n_reasons; i++) {
    fprintf(f, "%s\n    {\"reason\": ", i ? "," : "");
    json_string(f, m->reasons[i].text);
    fprintf(f, ", \"count\": %" PRIu64 "}", m->reasons[i].count);
  }
  fprintf(f, "%s],\n", m->n_reasons ? "\n  " : "");
  fprintf(f, "  \"incomplete_reasons_dropped\": %" PRIu64 ",\n", m->reasons_dropped);

  working_set_json_locked(m, f);

  fprintf(f,
          "  \"anomalies\": {\"unknown_frees\": %" PRIu64 ", \"invalid_args\": %" PRIu64
          ", \"duplicate_allocs\": %" PRIu64 ", \"null_allocs\": %" PRIu64
          ", \"internal_errors\": %" PRIu64 "}\n",
          s.unknown_frees, s.invalid_args, s.duplicate_allocs, s.null_allocs, s.internal_errors);
  fprintf(f, "}\n");

  pthread_mutex_unlock(lock_of(m));
  return ferror(f) ? -1 : 0;
}

static const char *fmt_bytes(char *buf, size_t len, size_t v) {
  static const char *const units[] = {"B", "KiB", "MiB", "GiB", "TiB", "PiB"};
  double x = (double)v;
  int u = 0;
  while (x >= 1024 && u < 5) {
    x /= 1024;
    u++;
  }
  if (u == 0)
    snprintf(buf, len, "%zu B", v);
  else
    snprintf(buf, len, "%.1f %s", x, units[u]);
  return buf;
}

static void phase_text_locked(const struct memprof *m, const struct phase *p, FILE *f) {
  const memprof_phase_stats *s = &p->stats;
  char a[32], b[32], c[32];
  fprintf(f, "  phase %" PRIu64 " ", s->phase_id);
  json_string(f, s->label); /* Escape newlines/control characters in user labels. */
  fprintf(f, " [%s%s]: device %s, managed %s, host pinned %s; %" PRIu64 " access events\n",
          s->active ? "ACTIVE/PARTIAL" : "COMPLETED",
          s->incomplete ? ", INCOMPLETE" : ", caller-reported coverage complete",
          fmt_bytes(a, sizeof a, s->device_bytes), fmt_bytes(b, sizeof b, s->managed_bytes),
          fmt_bytes(c, sizeof c, s->host_pinned_bytes), s->access_events);
  for (int i = 0; i < m->num_devices; i++)
    fprintf(f, "    device %d: working set %s, managed %s\n", i,
            fmt_bytes(a, sizeof a, p->devices[i].device_bytes),
            fmt_bytes(b, sizeof b, p->devices[i].managed_bytes));
  for (int i = 0; i < p->n_reasons; i++) {
    fprintf(f, "    access incomplete: ");
    json_string(f, p->reasons[i].text);
    fprintf(f, " (x%" PRIu64 ")\n", p->reasons[i].count);
  }
  if (p->reasons_dropped)
    fprintf(f, "    access incomplete: %" PRIu64 " reasons not recorded\n", p->reasons_dropped);
  if (s->dropped_access_events || s->internal_errors)
    fprintf(f, "    access anomalies: %" PRIu64 " unknown allocations, %" PRIu64
               " invalid ranges, %" PRIu64 " invalid kinds, %" PRIu64
               " dropped events, %" PRIu64 " internal errors, %" PRIu64 " overflows\n",
            s->unknown_allocations, s->invalid_ranges, s->invalid_access_kinds,
            s->dropped_access_events, s->internal_errors, s->arithmetic_overflows);
}

int memprof_write_text(const memprof_t *m, FILE *f) {
  if (!m || !f) return -1;
  pthread_mutex_lock(lock_of(m));
  memprof_summary s;
  summary_locked(m, &s);
  char a[32], b[32], c[32];

  fprintf(f, "memprof: %d device%s, combined peak %s%s\n", s.num_devices,
          s.num_devices == 1 ? "" : "s", fmt_bytes(a, sizeof a, s.peak_total),
          s.incomplete ? "  [INCOMPLETE: peaks are lower bounds]" : "");

  if (m->num_devices > 0)
    fprintf(f, "  %6s  %11s  %11s  %8s  %8s  %6s  %14s\n", "device", "peak", "current", "allocs",
            "frees", "failed", "largest failed");
  for (int i = 0; i < m->num_devices; i++) {
    const memprof_device_stats *d = &m->devices[i];
    fprintf(f, "  %6d  %11s  %11s  %8" PRIu64 "  %8" PRIu64 "  %6" PRIu64 "  %14s\n", i,
            fmt_bytes(a, sizeof a, d->peak), fmt_bytes(b, sizeof b, d->current), d->n_allocs,
            d->n_frees, d->n_failed,
            d->n_failed ? fmt_bytes(c, sizeof c, d->largest_failed) : "-");
  }

  for (int i = 0; i < m->num_devices; i++) {
    const memprof_device_stats *d = &m->devices[i];
    if (d->managed_peak)
      fprintf(f, "  managed: device %d peak %s, current %s\n", i,
              fmt_bytes(a, sizeof a, d->managed_peak), fmt_bytes(b, sizeof b, d->managed_current));
  }
  if (s.host_pinned_peak)
    fprintf(f, "  host pinned: peak %s, current %s\n", fmt_bytes(a, sizeof a, s.host_pinned_peak),
            fmt_bytes(b, sizeof b, s.host_pinned_current));

  for (int i = 0; i < m->n_reasons; i++)
    fprintf(f, "  incomplete: %s (x%" PRIu64 ")\n", m->reasons[i].text, m->reasons[i].count);
  if (m->reasons_dropped)
    fprintf(f, "  incomplete: %" PRIu64 " more reasons not recorded\n", m->reasons_dropped);
  if (s.internal_errors)
    fprintf(f, "  incomplete: profiler ran out of memory %" PRIu64 " times\n", s.internal_errors);

  if (s.unknown_frees || s.invalid_args || s.duplicate_allocs || s.null_allocs)
    fprintf(f,
            "  anomalies: %" PRIu64 " unknown frees, %" PRIu64 " invalid args, %" PRIu64
            " duplicate allocs, %" PRIu64 " null allocs\n",
            s.unknown_frees, s.invalid_args, s.duplicate_allocs, s.null_allocs);
  else
    fprintf(f, "  anomalies: none\n");

  fprintf(f, "  working set: %s; %" PRIu64 " completed phases, maximum completed device footprint %s\n",
          m->ws.enabled ? "caller-reported byte ranges" : "not measured",
          m->ws.completed_phases, fmt_bytes(a, sizeof a, m->ws.peak_phase_device_bytes));
  if (m->ws.active) phase_text_locked(m, &m->active_phase, f);
  if (m->ws.completed_phases) phase_text_locked(m, &m->last_phase, f);
  if (m->ws.invalid_phase_transitions || m->ws.internal_errors)
    fprintf(f, "  working-set errors: %" PRIu64 " invalid phase transitions, %" PRIu64
               " internal errors\n", m->ws.invalid_phase_transitions, m->ws.internal_errors);

  pthread_mutex_unlock(lock_of(m));
  return ferror(f) ? -1 : 0;
}
