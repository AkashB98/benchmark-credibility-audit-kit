# benchmark-credibility-audit-kit

**Audit the benchmark, not the model.** Before anyone ranks agents on a
benchmark, this kit asks whether the benchmark itself deserves trust — and
it *refuses to publish a ranking* when the answer is no.

Pure Python standard library. No LLM calls, no network, no API keys. All
data is synthetic and generated deterministically from a seed.

## What it proves

Agent evaluation work usually grades the model and assumes the test is
sound. This project flips that: it builds a benchmark with *known* planted
defects, runs a credibility auditor that never sees the ground truth, and
scores the auditor against what was planted — including a clean control
benchmark that the gate must pass, so the gate cannot "win" by failing or
refusing everything.

## How it works

1. **Generate** a synthetic benchmark of 100 items and responses from 65
   simulated agents with scripted ability profiles (expert / competent /
   developing / novice), answered through a logistic response model. The
   result is a 65 × 100 response matrix.
2. **Plant defects** (ground truth, hidden from the auditor): 5 miskeyed
   items, 5 noise items, 5 constant items — 15 broken items in total — plus
   7 items leaked into a training corpus (4 exact copies, 3 near-copies).
3. **Audit** the benchmark on four checks (below) and apply credibility
   floors. Verdicts: `PASS`, `FAIL`, or `REFUSED`.
4. **Rank only on PASS.** A failing or refused audit publishes no agent
   ranking.

Slice coverage: 25 items each across reasoning, knowledge, math, and coding — for how to design balanced slices in a customer benchmark, see [customer-benchmark-design-kit](https://github.com/AkashB98/customer-benchmark-design-kit).

## The four checks, in plain English

- **Difficulty** — the share of agents who got an item wrong. High
  difficulty means few agents answered it correctly. An item everyone or
  no one gets right carries no information.
- **Discrimination** — whether agents who do well on the *rest* of the
  benchmark also do well on this item (the item–rest correlation). Good
  items discriminate positively: stronger agents get them right more
  often. Miskeyed items discriminate *negatively* (stronger agents are
  marked wrong), noise items sit near zero, and constant items cannot be
  judged at all. **The auditor refuses to judge discrimination with fewer
  than 30 agents** — a correlation on a handful of agents is noise — and
  it always publishes its **discrimination miss rate**: the share of items
  whose discrimination could not be judged.
- **Leakage** — exact-match and word n-gram overlap (5-grams, Jaccard
  ≥ 0.50) between benchmark items and a training corpus, tested against
  hard negatives that share ordinary wording but no long word sequence.
  Scope limit, stated plainly: **this does not detect paraphrases**, and
  it never claims to.
- **Ceiling / saturation** — a benchmark is saturated when it can no
  longer tell top agents apart: mean score ≥ 0.90, ≥ 25% of items answered
  correctly by ≥ 95% of agents, or ≥ 20% of agents scoring ≥ 95%.

**Credibility floors for a PASS:** broken-item rate ≤ 0.10, mean
discrimination ≥ 0.20, leaked-item rate ≤ 0.05, and not saturated.

## Measured results (seeded demo)

| Benchmark | Verdict | Broken flagged | Leaked flagged | Mean discrimination | Miss rate |
|---|---|---|---|---|---|
| Planted-defect benchmark (100 items, 65 agents) | **FAIL — ranking refused** | 21 | 7 | 0.279 | 0.05 |
| Sound control (40 items, 65 agents, no defects) | **PASS — ranking published** | 3 | 0 | 0.281 | 0.00 |

Against ground truth on the planted-defect benchmark:

- **Broken items: 15 planted, 15 caught (100% recall).** 6 additional
  good items were false-flagged — a **false-flag rate of 7.1%** of the 85
  good items. The auditor is deliberately conservative: it would rather
  flag a borderline item than bless a broken benchmark.
- **Leaked items: 7 planted, 7 caught** (4 exact, 3 n-gram), with zero
  leak flags caused by the hard-negative corpus documents.
- The sound control passes with a broken rate of 0.075, under the 0.10
  floor — the gate passes a good benchmark and fails a broken one.

## Quick start

```bash
python3 generate_data.py   # writes data/benchmark.json + data/sound_benchmark.json
python3 run_demo.py        # audits both benchmarks and prints the verdicts
python3 run_evals.py       # golden evals: prints PASS/FAIL per check and totals
python3 -m unittest discover -s tests   # 25 tests (also pytest-compatible)
```

`run_evals.py` output is byte-stable across runs: fixed check order, no
timestamps, seeded data only.

## Project layout

```
benchmark_audit/
  data.py      seeded synthetic benchmark / agent / corpus generation
  metrics.py   difficulty, item-rest discrimination, saturation
  leakage.py   exact + n-gram overlap only (no paraphrase claims)
  audit.py     credibility gate, verdicts, ranking refusal, report
generate_data.py
run_demo.py
run_evals.py
tests/test_audit.py
```

## Honest scope

This is a personal portfolio project built on synthetic data only. No real
models were evaluated, no LLM was called, and the "agents" are scripted
ability profiles, not AI systems. The numbers above measure the *auditor*
against planted ground truth; they are not evidence about any real
benchmark. The leakage check detects verbatim and near-verbatim overlap
only — a paraphrased leak would pass it, by design and by disclosure.

## License

MIT — see `LICENSE`.
