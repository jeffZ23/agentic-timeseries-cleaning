# Experiment: Heterogeneous Corruption — Does the Agent Actually Earn Its Keep?

## Motivation

The first live agent run (2026-07-31) produced numbers **identical** to the fixed
expert pipeline (RMSE 8.165, episode RMSE 9.344). This is not a bug — on a single
benchmark whose defect mix matches the pipeline's default order and parameters,
the fixed script *is* optimal, so a reasoning agent has nothing to adapt.

That is the exact weakness a reviewer will attack:

> "If a hard-coded pipeline ties your agent, why do you need the agent?"

This experiment is designed to answer that question with evidence. The claim to
test is precise:

> **A single fixed pipeline cannot be optimal across datasets with different
> defect profiles. An agent that profiles each dataset and adapts its plan
> matches the *best* pipeline on every profile, which no single fixed pipeline
> does.**

If true, the agent's value is not "better than the pipeline on one dataset" but
**robustness across heterogeneity** — which is what real sensor archives are.

## Hypotheses

- **H1 (headline).** Across a suite of datasets with differing defect profiles,
  the agent's mean error is lower than that of any *single* fixed pipeline, even
  though on any individual dataset some fixed pipeline ties or beats it.
- **H2.** Each fixed pipeline has a profile on which it fails badly (its
  "kryptonite" dataset); the agent has no such failure profile.
- **H3.** The agent's chosen tool order / parameters correlate with the injected
  profile (e.g. it raises `n_sigma` on spike-heavy data, lowers `min_offset` on
  drift-heavy data) — evidence the adaptation is *reasoned*, not random.

## Design

### Datasets (the corruption profiles)

Reuse `signals.py` unchanged (same clean ground truth every time; only the
`DefectConfig` varies). Generate N profiles, each a differently-weighted
`DefectConfig`, all with the same overall ~20% corruption budget so difficulty
is comparable and differences come from *composition*, not amount:

| Profile | Dominant defects | Stresses |
|---|---|---|
| `P_drift` | heavy linear/step drift, many co-drifting sensors | cross-sensor reference, `correct_drift` |
| `P_gaps` | long multi-day outages, high missing rate | `impute_gaps` gap-length policy |
| `P_spikes` | dense spikes + real episodes | `detect_outliers` episode guard vs threshold |
| `P_temporal` | jitter, duplicates, out-of-order, DST | `standardize_timeline` |
| `P_mixed` | balanced (the current default) | everything |
| `P_clean` | very light corruption | over-cleaning / false positives |

Seed each profile ≥5 different ways → ~30 datasets, so results have variance
bars, not single points. All share the hidden `clean.csv` for scoring.

### Methods compared

1. **dirty** — no cleaning (floor).
2. **naive** — z-score removal + linear interpolation (domain-blind baseline;
   the one that deletes episodes).
3. **Fixed pipelines F1..Fk** — several hand-ordered pipelines, each tuned for
   one profile (e.g. `F_drift` runs drift aggressively; `F_spikes` uses tight
   `n_sigma`). The current `pipeline.py` is one of these.
4. **agent** — `agent.py`, same tools, chooses order + params per dataset from
   `profile_data` evidence.
5. **agent-ablations** (for H3): (a) agent with `profile_data` withheld / order
   forced; (b) agent forbidden from changing default params. If these collapse
   toward a fixed pipeline, the profiling/adaptation is what matters.

### Metrics

Per dataset, per method: overall RMSE, MAE, coverage, **episode RMSE** (headline),
plus per-defect detection precision/recall from the defect log. Then aggregate:

- **Mean rank** of each method across all datasets (the agent should have the
  best mean rank even if never rank-1 everywhere).
- **Worst-case error** per method (H2: agent's worst case ≪ any fixed pipeline's
  worst case).
- **Regret** = method error − best-fixed-pipeline error on that dataset (agent
  regret should be ≈0 everywhere; each fixed pipeline's regret should be large on
  its kryptonite profile).

### The money figure

A grouped bar / heatmap: rows = methods, columns = profiles, cell = episode RMSE.
The fixed pipelines light up (bad) on off-target profiles; the agent row stays
uniformly low. That single figure *is* the paper's argument.

## What would falsify the claim

- If one fixed pipeline is within noise of the agent on *every* profile, the
  agent adds no value → pivot: either the tool library is too small to require
  planning, or the benchmark isn't heterogeneous enough. Report honestly.
- If the agent underperforms fixed pipelines (e.g. burns budget, mis-orders),
  that's a finding about agent reliability — also publishable, but changes the
  framing from "agent wins" to "agent needs guardrails."

## Cost & logistics

- ~30 datasets × 1 agent run each. At ~57k in / 2.4k out tokens per low-effort
  run (~$1), a full sweep is ~$30–40. Run the sweep at `--effort low`; spot-check
  a few at `high` to confirm effort doesn't change the plan.
- Fixed pipelines and naive/dirty are free (local).
- Determinism: agent runs vary run-to-run; do ≥3 agent seeds per dataset and
  report variance (the agent is the only stochastic method).

## Build order

1. Parameterize `DefectConfig` presets for the 6 profiles (small addition to
   `defects.py`).
2. Batch generator: `scripts/gen_suite.py --profiles all --seeds 5`.
3. Define the fixed pipelines F1..Fk in `pipeline.py` (named presets).
4. Batch runner: `scripts/run_suite.py` → runs every method on every dataset,
   writes a tidy results table (`results/suite.csv`).
5. Analysis notebook: mean rank, worst-case, regret, the money heatmap.
6. Ablations for H3.

Step 1–2 are the immediate next task; everything else consumes their output.
