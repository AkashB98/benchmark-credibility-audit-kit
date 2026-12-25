"""Per-item difficulty and discrimination (item-rest correlation).

Difficulty -- plain English: the share of agents who got the item wrong.
    High difficulty means few agents answered correctly.
Discrimination -- plain English: whether agents who do well on the rest of
    the benchmark also do well on this item. It is the Pearson correlation
    between the item score (0/1) and each agent's total score on all *other*
    items (the "rest" score). Good items have positive discrimination:
    stronger agents get them right more often. Broken items (miskeyed,
    random, or constant) have near-zero or negative discrimination.
"""
import math

MIN_AGENTS_FOR_DISCRIMINATION = 30


class InsufficientAgentsError(ValueError):
    """Raised when discrimination is requested with too few agents."""


def pearson(xs, ys):
    n = len(xs)
    if n == 0:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def item_stats(matrix, min_agents=MIN_AGENTS_FOR_DISCRIMINATION):
    """matrix: list of agent rows, each a list of 0/1 scores per item.

    Refuses to judge discrimination when there are too few agents: a
    correlation computed on a handful of agents is noise, so we raise
    instead of publishing a number that looks precise but is not.
    """
    n_agents = len(matrix)
    if n_agents < min_agents:
        raise InsufficientAgentsError(
            f"discrimination refused: {n_agents} agents < minimum {min_agents}"
        )
    if not matrix:
        raise ValueError("empty response matrix")
    n_items = len(matrix[0])
    totals = [sum(row) for row in matrix]
    stats = []
    for j in range(n_items):
        column = [row[j] for row in matrix]
        p_correct = sum(column) / n_agents
        rest = [totals[i] - column[i] for i in range(n_agents)]
        disc = pearson(column, rest)
        stats.append(
            {
                "item_index": j,
                "p_correct": round(p_correct, 6),
                "difficulty": round(1.0 - p_correct, 6),
                "discrimination": None if disc is None else round(disc, 6),
                "variance": round(p_correct * (1.0 - p_correct), 6),
            }
        )
    return stats


def discrimination_miss_rate(stats):
    """Share of items whose discrimination could not be judged (e.g. a
    constant item has zero variance, so its correlation is undefined).
    Always published alongside any discrimination claim."""
    if not stats:
        return 1.0
    missed = sum(1 for s in stats if s["discrimination"] is None)
    return round(missed / len(stats), 6)


def saturation(matrix, stats):
    """Ceiling / saturation detection.

    A benchmark is saturated when it can no longer tell agents apart at the
    top: mean score is very high, many items are answered correctly by
    almost everyone, or many agents sit at the ceiling.
    """
    n_agents = len(matrix)
    n_items = len(matrix[0]) if matrix else 0
    if n_agents == 0 or n_items == 0:
        return {"saturated": True, "mean_score": 0.0,
                "easy_item_rate": 1.0, "ceiling_agent_rate": 0.0}
    mean_score = sum(sum(r) for r in matrix) / (n_agents * n_items)
    easy_rate = sum(1 for s in stats if s["p_correct"] >= 0.95) / n_items
    ceiling_rate = sum(
        1 for r in matrix if sum(r) / n_items >= 0.95
    ) / n_agents
    saturated = mean_score >= 0.90 or easy_rate >= 0.25 or ceiling_rate >= 0.20
    return {
        "saturated": saturated,
        "mean_score": round(mean_score, 6),
        "easy_item_rate": round(easy_rate, 6),
        "ceiling_agent_rate": round(ceiling_rate, 6),
    }
