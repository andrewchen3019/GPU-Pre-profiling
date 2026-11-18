"""Parse reports produced by test_working_set.c and check their public contract.

The fixture contains successive JSON documents (full reports are pretty printed,
whereas exported phases use JSON Lines). raw_decode handles both without imposing
whitespace requirements on the serializer.
"""
import json
from pathlib import Path
import sys


def load_documents(path):
    remaining = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    documents = []
    while remaining.strip():
        document, end = decoder.raw_decode(remaining.lstrip())
        documents.append(document)
        remaining = remaining.lstrip()[end:]
    return documents


def check_phase(phase):
    assert phase["format_version"] == 2
    assert type(phase["complete"]) is bool
    assert phase["status"] in ("active", "completed")
    assert phase["access_events"] == sum(phase[key] for key in
                                          ("read_events", "write_events", "read_write_events"))
    for key in ("device_bytes", "managed_bytes", "host_pinned_bytes", "access_events"):
        assert type(phase[key]) is int and phase[key] >= 0
    assert phase["device_bytes"] == sum(d["device_bytes"] for d in phase["devices"])
    assert phase["managed_bytes"] == sum(d["managed_bytes"] for d in phase["devices"])
    assert [d["device"] for d in phase["devices"]] == list(range(len(phase["devices"])))
    assert len(phase["incomplete_reasons"]) <= 32
    assert all(type(value) is int and value >= 0 for value in phase["anomalies"].values())


def main(path):
    disabled, active, exported, completed, next_phase, incomplete = load_documents(path)
    ws = disabled["working_set"]
    assert disabled["format_version"] == 2
    assert ws["enabled"] is False
    assert ws["active_phase"] is None and ws["last_completed_phase"] is None
    assert ws["completed_phases"] == ws["peak_phase_device_bytes"] == 0

    ws = active["working_set"]
    assert ws["enabled"] is True and ws["last_completed_phase"] is None
    assert ws["coverage_basis"] == "caller_reported"
    assert ws["metric"] == "unique_bytes_per_allocation_lifetime"
    assert ws["peak_phase_device_bytes"] == 0  # active phase is not yet a completed maximum
    assert ws["active_phase"] == exported
    assert exported["label"] == 'iteration "one"\n\\'
    assert exported["phase_id"] == 1 and exported["status"] == "active"
    assert exported["complete"] is True and exported["device_bytes"] == 24
    assert exported["access_events"] == 2
    assert exported["devices"][0]["device_bytes"] == 0
    assert exported["devices"][1]["device_bytes"] == 24

    assert completed["status"] == "completed" and completed["complete"] is False
    assert completed["device_bytes"] == 24
    assert completed["incomplete_reasons"][0] == {"reason": 'kernel "unknown"\n\\', "count": 2}
    assert len(completed["incomplete_reasons"]) == 32
    assert completed["incomplete_reasons_dropped"] == 9
    ws = next_phase["working_set"]
    assert ws["last_completed_phase"] == completed
    assert ws["active_phase"]["phase_id"] == 2
    assert ws["active_phase"]["device_bytes"] == 0
    assert ws["active_phase"]["complete"] is True
    assert ws["peak_phase_device_bytes"] == 24 and ws["completed_phases"] == 1
    assert next_phase["complete"] is True  # missing accesses did not taint allocations
    assert incomplete["complete"] is False
    assert incomplete["working_set"]["active_phase"]["complete"] is False
    assert incomplete["working_set"]["active_phase"]["phase_id"] == 3
    for report in (disabled, active, next_phase, incomplete):
        for key in ("active_phase", "last_completed_phase"):
            phase = report["working_set"][key]
            if phase is not None:
                check_phase(phase)
    for phase in (exported, completed):
        check_phase(phase)
    print("working-set JSON reports: schema, values, coverage and escaping passed")


if __name__ == "__main__":
    main(sys.argv[1])
