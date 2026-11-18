CC ?= cc
CFLAGS ?= -O2 -g -Wall -Wextra -std=c11 -fPIC -pthread
BUILD = build

all: $(BUILD)/libmemprof.a

$(BUILD):
	mkdir -p $@

$(BUILD)/memprof.o: memprof.c memprof.h | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ memprof.c

$(BUILD)/libmemprof.a: $(BUILD)/memprof.o
	ar rcs $@ $^

$(BUILD)/test_memprof: tests/test_memprof.c $(BUILD)/libmemprof.a
	$(CC) $(CFLAGS) -I. -o $@ $< $(BUILD)/libmemprof.a

# A separate object exposes fault injection only to the working-set tests.
# The production archive has no test controls and no allocator-hook branches.
$(BUILD)/test_working_set: tests/test_working_set.c memprof.c memprof.h | $(BUILD)
	$(CC) $(CFLAGS) -DMEMPROF_TESTING -I. -o $@ tests/test_working_set.c memprof.c

test: $(BUILD)/test_memprof $(BUILD)/test_working_set
	$(BUILD)/test_memprof $(BUILD)/example_report.json
	$(BUILD)/test_working_set $(BUILD)/working_set_reports.json
	@if command -v python3 >/dev/null; then \
	  python3 -m json.tool $(BUILD)/example_report.json >/dev/null && \
	  python3 tests/check_working_set_reports.py $(BUILD)/working_set_reports.json; \
	fi

$(BUILD)/working_set_example: examples/working_set.c $(BUILD)/libmemprof.a
	$(CC) $(CFLAGS) -I. -o $@ $< $(BUILD)/libmemprof.a

example: $(BUILD)/working_set_example
	$(BUILD)/working_set_example $(BUILD)/phases.jsonl > $(BUILD)/working_set_example.json

$(BUILD)/working_set_bench: benchmarks/working_set_bench.c $(BUILD)/libmemprof.a
	$(CC) $(CFLAGS) -I. -o $@ $< $(BUILD)/libmemprof.a

benchmark: $(BUILD)/working_set_bench
	$(BUILD)/working_set_bench

clean:
	rm -rf $(BUILD)

.PHONY: all test example benchmark clean
