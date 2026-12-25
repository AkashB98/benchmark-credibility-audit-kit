#!/usr/bin/env python3
"""Generate the synthetic benchmark, response matrix, corpus and the
sound control benchmark into data/ (seeded, deterministic)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_audit.data import generate_benchmark, generate_sound_benchmark


def dump(name, payload):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"wrote data/{name}")


def main():
    bench = generate_benchmark()
    dump("benchmark.json", {
        "items": bench["items"], "agents": bench["agents"],
        "matrix": bench["matrix"], "corpus": bench["corpus"],
        "planted_broken_ids": bench["planted_broken_ids"],
        "planted_leaked_ids": bench["planted_leaked_ids"],
    })
    sound = generate_sound_benchmark()
    dump("sound_benchmark.json", {
        "items": sound["items"], "agents": sound["agents"],
        "matrix": sound["matrix"], "corpus": sound["corpus"],
    })
    print(f"items={len(bench['items'])} agents={len(bench['agents'])} "
          f"planted_broken={len(bench['planted_broken_ids'])} "
          f"planted_leaked={len(bench['planted_leaked_ids'])}")
    print(f"sound_items={len(sound['items'])} sound_agents={len(sound['agents'])}")


if __name__ == "__main__":
    main()
