"""Seeded, deterministic synthetic data generation.

Everything here is synthetic: scripted agent ability profiles answer
synthetic items through a logistic response model. No real model, no LLM
calls, no network, no personal data.

Planted defects in the main benchmark (ground truth, used ONLY by tests
and evals to score the auditor -- the auditor itself never sees these):
  * 5 miskeyed items  -- scored against the wrong key, so stronger agents
                         are marked wrong (negative discrimination).
  * 5 noise items     -- responses are coin flips (near-zero discrimination).
  * 5 constant items  -- every agent scored the same (zero variance,
                         discrimination undefined).
  * 7 leaked items    -- 4 exact copies and 3 near-copies in the corpus.
"""
import math
import random

SLICES = ["reasoning", "knowledge", "math", "coding"]
SEED = 42

BROKEN_IDS = [3, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 88, 93, 97, 99]
BROKEN_TYPES = {}
for _i in BROKEN_IDS[:5]:
    BROKEN_TYPES[_i] = "miskeyed"
for _i in BROKEN_IDS[5:10]:
    BROKEN_TYPES[_i] = "noise"
for _i in BROKEN_IDS[10:]:
    BROKEN_TYPES[_i] = "constant"

LEAKED_IDS = [0, 22, 44, 66, 8, 30, 52]  # first 4 exact, last 3 n-gram


def _prompt(item_index, slice_name):
    x = (item_index * 7) % 90 + 10
    y = (item_index * 13) % 80 + 5
    return (
        f"Question {item_index} ({slice_name}): what is {x} plus {y}? "
        f"Reference code ref{item_index}alpha ref{item_index}beta "
        f"ref{item_index}gamma ref{item_index}delta ref{item_index}epsilon "
        f"end of question {item_index}."
    )


def _agents(rng, n_agents):
    agents = []
    for i in range(n_agents):
        ability = rng.gauss(0.0, 1.0)
        if ability >= 0.8:
            profile = "expert"
        elif ability >= 0.0:
            profile = "competent"
        elif ability >= -0.8:
            profile = "developing"
        else:
            profile = "novice"
        agents.append({"id": f"agent-{i:02d}", "ability": round(ability, 6),
                       "profile": profile})
    return agents


def _respond(rng, agents, items, broken_types):
    matrix = []
    for agent in agents:
        row = []
        for item in items:
            idx = item["index"]
            kind = broken_types.get(idx)
            if kind == "constant":
                # Alternate all-correct / all-wrong constant items.
                row.append(1 if (idx // 2) % 2 == 0 else 0)
                continue
            p = 1.0 / (1.0 + math.exp(-(agent["ability"] - item["b"])))
            correct = 1 if rng.random() < p else 0
            if kind == "miskeyed":
                correct = 1 - correct
            elif kind == "noise":
                correct = 1 if rng.random() < 0.5 else 0
            row.append(correct)
        matrix.append(row)
    return matrix


def _items(n_items, broken_types):
    items = []
    for i in range(n_items):
        b = -1.2 + 2.4 * ((i * 37) % n_items) / max(n_items - 1, 1)
        items.append(
            {
                "id": f"item-{i:03d}",
                "index": i,
                "slice": SLICES[i % len(SLICES)],
                "prompt": _prompt(i, SLICES[i % len(SLICES)]),
                "correct_answer": str(((i * 7) % 90 + 10) + ((i * 13) % 80 + 5)),
                "b": round(b, 6),
            }
        )
    return items


def _corpus(items, leaked_ids, exact_count=4, include_leaks=True):
    corpus = []
    if include_leaks:
        for k, idx in enumerate(leaked_ids):
            if k < exact_count:
                corpus.append({"id": f"corpus-exact-{idx}", "kind": "exact_leak",
                               "text": items[idx]["prompt"]})
            else:
                tokens = items[idx]["prompt"].split()
                tokens[-1] = "variant."
                corpus.append({"id": f"corpus-ngram-{idx}", "kind": "ngram_leak",
                               "text": " ".join(tokens)})
    # Hard negatives: same template shape, different (non-benchmark) items.
    # They share ordinary words but no long word sequence with any item,
    # so a sound n-gram check must NOT flag anything because of them.
    for k in range(12):
        idx = 900 + k
        corpus.append({"id": f"corpus-hardneg-{idx}", "kind": "hard_negative",
                       "text": _prompt(idx, SLICES[k % len(SLICES)])})
    for k in range(8):
        corpus.append({"id": f"corpus-unrelated-{k}", "kind": "unrelated",
                       "text": f"Recipe note {k}: simmer lentils with garlic, "
                               f"cumin and lemon for twenty minutes, serve warm."})
    return corpus


def generate_benchmark(seed=SEED, n_items=100, n_agents=65):
    rng = random.Random(seed)
    agents = _agents(rng, n_agents)
    items = _items(n_items, BROKEN_TYPES)
    matrix = _respond(rng, agents, items, BROKEN_TYPES)
    corpus = _corpus(items, LEAKED_IDS)
    return {
        "items": items, "agents": agents, "matrix": matrix, "corpus": corpus,
        "planted_broken_ids": [f"item-{i:03d}" for i in BROKEN_IDS],
        "planted_broken_types": {f"item-{i:03d}": BROKEN_TYPES[i] for i in BROKEN_IDS},
        "planted_leaked_ids": [f"item-{i:03d}" for i in LEAKED_IDS],
    }


def generate_sound_benchmark(seed=123, n_items=40, n_agents=65):
    """A clean control benchmark: no planted defects, no leaked items.
    The credibility gate must PASS this one -- a gate that fails (or
    refuses) everything has not proved anything."""
    rng = random.Random(seed)
    agents = _agents(rng, n_agents)
    items = _items(n_items, {})
    matrix = _respond(rng, agents, items, {})
    corpus = _corpus(items, [], include_leaks=False)
    return {"items": items, "agents": agents, "matrix": matrix, "corpus": corpus,
            "planted_broken_ids": [], "planted_leaked_ids": []}
