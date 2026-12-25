#!/usr/bin/env python3
"""Golden evals. Deterministic, byte-stable output: fixed check order,
no timestamps, no randomness beyond the seeded generators.
Prints one line per check and a final PASS/FAIL count."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_audit import (InsufficientAgentsError, audit_benchmark,
                             check_leakage, generate_benchmark,
                             generate_sound_benchmark, item_stats)
from benchmark_audit.metrics import saturation

CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


BENCH = generate_benchmark()
SOUND = generate_sound_benchmark()
MAIN = audit_benchmark(BENCH["items"], BENCH["matrix"], BENCH["corpus"],
                       [a["id"] for a in BENCH["agents"]])
SOUND_AUDIT = audit_benchmark(SOUND["items"], SOUND["matrix"], SOUND["corpus"],
                              [a["id"] for a in SOUND["agents"]])


@check("benchmark_has_100_items")
def _():
    return len(BENCH["items"]) == 100


@check("at_least_60_agents")
def _():
    return len(BENCH["agents"]) >= 60


@check("generation_is_deterministic")
def _():
    again = generate_benchmark()
    return again["matrix"] == BENCH["matrix"] and again["items"] == BENCH["items"]


@check("all_planted_broken_detected")
def _():
    return set(BENCH["planted_broken_ids"]) <= set(MAIN["broken_item_ids"])


@check("false_flag_rate_at_most_0.10_of_good_items")
def _():
    good = {i["id"] for i in BENCH["items"]} - set(BENCH["planted_broken_ids"])
    false_flags = set(MAIN["broken_item_ids"]) - set(BENCH["planted_broken_ids"])
    return len(false_flags) / len(good) <= 0.10


@check("main_benchmark_verdict_fail")
def _():
    return MAIN["verdict"] == "FAIL"


@check("main_benchmark_ranking_refused")
def _():
    return MAIN["ranking_refused"] is True and MAIN["agent_ranking"] is None


@check("sound_control_verdict_pass")
def _():
    return SOUND_AUDIT["verdict"] == "PASS"


@check("sound_control_ranking_published")
def _():
    return SOUND_AUDIT["agent_ranking"] is not None and len(SOUND_AUDIT["agent_ranking"]) == 65


@check("discrimination_miss_rate_published_and_exact")
def _():
    # 5 constant items have undefined discrimination out of 100 items.
    return MAIN["discrimination_miss_rate"] == 0.05


@check("discrimination_refused_with_too_few_agents")
def _():
    try:
        item_stats(BENCH["matrix"][:10])
    except InsufficientAgentsError:
        return True
    return False


@check("small_sample_audit_verdict_refused_no_ranking")
def _():
    small = audit_benchmark(BENCH["items"][:20],
                            [row[:20] for row in BENCH["matrix"][:10]],
                            BENCH["corpus"])
    return (small["verdict"] == "REFUSED" and small["agent_ranking"] is None
            and small["discrimination_miss_rate"] == 1.0)


@check("all_planted_leaks_detected")
def _():
    return set(BENCH["planted_leaked_ids"]) == set(MAIN["leaked_item_ids"])


@check("hard_negatives_cause_no_leak_flags_in_sound_control")
def _():
    leaks = check_leakage(SOUND["items"], SOUND["corpus"])
    return not any(r["leaked"] for r in leaks)


@check("saturation_detected_on_ceiling_matrix")
def _():
    matrix = [[1] * 20 for _ in range(40)]
    stats = item_stats(matrix)
    return saturation(matrix, stats)["saturated"] is True


@check("main_benchmark_not_saturated")
def _():
    return MAIN["saturation"]["saturated"] is False


@check("mean_discrimination_reported_for_main")
def _():
    return MAIN["mean_discrimination"] is not None and MAIN["mean_discrimination"] >= 0.20


@check("slice_coverage_balanced_25_each")
def _():
    return MAIN["slice_coverage"] == {"coding": 25, "knowledge": 25,
                                      "math": 25, "reasoning": 25}


def main():
    passed = failed = 0
    for name, fn in CHECKS:
        ok = bool(fn())
        print(f"{'PASS' if ok else 'FAIL'} {name}")
        passed += ok
        failed += not ok
    print(f"PASS: {passed} FAIL: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
