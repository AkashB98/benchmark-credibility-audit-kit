"""Credibility audit: should anyone trust this benchmark's rankings?

Gate floors (all must hold for a PASS):
  * broken-item rate      <= 0.10
  * mean discrimination   >= 0.20   (over items that could be judged)
  * leaked-item rate      <= 0.05
  * not saturated (ceiling detection in metrics.saturation)

Verdicts:
  * PASS    -- floors hold; an agent ranking may be published.
  * FAIL    -- a floor was breached; the report REFUSES to rank agents.
  * REFUSED -- discrimination could not be judged at all (too few
               agents); the report refuses to rank agents and publishes
               a discrimination miss rate of 1.0.
"""
from .leakage import check_leakage
from .metrics import (InsufficientAgentsError, discrimination_miss_rate,
                      item_stats, saturation)

MAX_BROKEN_RATE = 0.10
MIN_MEAN_DISCRIMINATION = 0.20
MAX_LEAKAGE_RATE = 0.05
DISCRIMINATION_FLOOR = 0.15


def detect_broken(stats):
    """An item is flagged broken when it is constant (zero variance,
    discrimination undefined) or its discrimination falls below the floor
    (miskeyed items go strongly negative; noise items hover near zero)."""
    flagged = []
    for s in stats:
        if s["variance"] == 0.0:
            flagged.append((s["item_index"], "constant"))
        elif s["discrimination"] is not None and s["discrimination"] < DISCRIMINATION_FLOOR:
            flagged.append((s["item_index"], "low_discrimination"))
    return flagged


def slice_coverage(items):
    counts = {}
    for item in items:
        counts[item["slice"]] = counts.get(item["slice"], 0) + 1
    return dict(sorted(counts.items()))


def audit_benchmark(items, matrix, corpus, agent_ids=None):
    n_items = len(items)
    n_agents = len(matrix)
    if agent_ids is None:
        agent_ids = [f"agent-{i:02d}" for i in range(n_agents)]
    base = {
        "n_items": n_items,
        "n_agents": n_agents,
        "slice_coverage": slice_coverage(items),
    }
    try:
        stats = item_stats(matrix)
    except InsufficientAgentsError as exc:
        return {
            **base,
            "verdict": "REFUSED",
            "reasons": [str(exc)],
            "discrimination_judged": False,
            "discrimination_miss_rate": 1.0,
            "mean_discrimination": None,
            "broken_item_ids": [],
            "broken_rate": None,
            "leaked_item_ids": [],
            "leakage_rate": None,
            "saturation": None,
            "agent_ranking": None,
            "ranking_refused": True,
        }
    flagged = detect_broken(stats)
    broken_ids = [items[j]["id"] for j, _ in flagged]
    leaks = check_leakage(items, corpus)
    leaked_ids = [r["item_id"] for r in leaks if r["leaked"]]
    sat = saturation(matrix, stats)
    judged = [s["discrimination"] for s in stats if s["discrimination"] is not None]
    mean_disc = round(sum(judged) / len(judged), 6) if judged else None
    miss_rate = discrimination_miss_rate(stats)
    broken_rate = round(len(broken_ids) / n_items, 6) if n_items else 1.0
    leakage_rate = round(len(leaked_ids) / n_items, 6) if n_items else 1.0

    reasons = []
    if broken_rate > MAX_BROKEN_RATE:
        reasons.append(f"broken_rate {broken_rate} > floor {MAX_BROKEN_RATE}")
    if mean_disc is None or mean_disc < MIN_MEAN_DISCRIMINATION:
        reasons.append(f"mean_discrimination {mean_disc} < floor {MIN_MEAN_DISCRIMINATION}")
    if leakage_rate > MAX_LEAKAGE_RATE:
        reasons.append(f"leakage_rate {leakage_rate} > floor {MAX_LEAKAGE_RATE}")
    if sat["saturated"]:
        reasons.append("benchmark saturated (ceiling reached)")

    verdict = "PASS" if not reasons else "FAIL"
    ranking = None
    if verdict == "PASS":
        totals = sorted(
            ((agent_ids[i], sum(matrix[i])) for i in range(n_agents)),
            key=lambda kv: (-kv[1], kv[0]),
        )
        ranking = [{"agent_id": a, "score": s} for a, s in totals]
    return {
        **base,
        "verdict": verdict,
        "reasons": reasons,
        "discrimination_judged": True,
        "discrimination_miss_rate": miss_rate,
        "mean_discrimination": mean_disc,
        "broken_item_ids": broken_ids,
        "broken_reasons": {items[j]["id"]: r for j, r in flagged},
        "broken_rate": broken_rate,
        "leaked_item_ids": leaked_ids,
        "leakage_rate": leakage_rate,
        "saturation": sat,
        "agent_ranking": ranking,
        "ranking_refused": verdict != "PASS",
        "item_stats": stats,
    }


def format_report(result, title="Benchmark credibility audit"):
    lines = [title, "=" * len(title)]
    lines.append(f"Items: {result['n_items']}  Agents: {result['n_agents']}")
    cov = ", ".join(f"{k}={v}" for k, v in result["slice_coverage"].items())
    lines.append(f"Slice coverage: {cov}")
    lines.append(f"Discrimination judged: {result['discrimination_judged']}")
    lines.append(f"Discrimination miss rate: {result['discrimination_miss_rate']}")
    lines.append(f"Mean discrimination: {result['mean_discrimination']}")
    lines.append(f"Broken items: {len(result['broken_item_ids'])} "
                 f"(rate {result['broken_rate']})")
    lines.append(f"Leaked items: {len(result['leaked_item_ids'])} "
                 f"(rate {result['leakage_rate']})")
    if result["saturation"] is not None:
        lines.append(f"Saturated: {result['saturation']['saturated']} "
                     f"(mean score {result['saturation']['mean_score']})")
    lines.append(f"Verdict: {result['verdict']}")
    for reason in result["reasons"]:
        lines.append(f"  - {reason}")
    if result["ranking_refused"]:
        lines.append("RANKING REFUSED: this benchmark failed its credibility "
                     "floors, so no agent ranking is published.")
    else:
        top = result["agent_ranking"][:3]
        lines.append("Top agents: " + ", ".join(
            f"{r['agent_id']}={r['score']}" for r in top))
    return "\n".join(lines) + "\n"
