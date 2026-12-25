#!/usr/bin/env python3
"""Demo: audit the planted-defect benchmark, then the sound control."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_audit import (audit_benchmark, format_report,
                             generate_benchmark, generate_sound_benchmark)


def main():
    bench = generate_benchmark()
    result = audit_benchmark(bench["items"], bench["matrix"], bench["corpus"],
                             [a["id"] for a in bench["agents"]])
    print(format_report(result, "Main benchmark (planted defects)"))
    planted = set(bench["planted_broken_ids"])
    detected = set(result["broken_item_ids"])
    print(f"Planted broken: {len(planted)}  Detected broken: {len(detected)}  "
          f"Caught: {len(planted & detected)}  "
          f"False flags: {len(detected - planted)}")
    print()
    sound = generate_sound_benchmark()
    sound_result = audit_benchmark(sound["items"], sound["matrix"],
                                   sound["corpus"],
                                   [a["id"] for a in sound["agents"]])
    print(format_report(sound_result, "Sound control benchmark (no defects)"))


if __name__ == "__main__":
    main()
