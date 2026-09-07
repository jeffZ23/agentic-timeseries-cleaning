# Experiment: Does Expert Knowledge Transfer?

## Motivation

The heterogeneous-corruption experiment asks whether an agent that *adapts* beats
a fixed pipeline. This one asks a sharper question, and the answer is the
strongest claim this project can make:

> Does knowledge extracted from one expert review session make the system better
> on data that expert never saw?

If yes, the system does something no pipeline and no stateless agent can: it
accumulates institutional expertise. That is directly valuable to a government
agency, where domain knowledge lives in a few people's heads and is lost to staff
turnover — the exact operational problem EnviSmart identifies but addresses with
governance rather than learning.

## Hypotheses

- **H1 (transfer).** A run with an accumulated knowledge base produces lower
  repair error than the same run without it, on datasets whose review sessions
  did not contribute to that knowledge.
- **H2 (expert economy).** Knowledge reduces the number of questions the expert
  must answer per dataset, and the reduction grows with sessions completed.
  This is the metric an agency actually cares about: analyst hours.
- **H3 (robustness).** The benefit survives an imperfect expert. Degrading oracle
  accuracy from 1.0 toward 0.5 degrades results gracefully rather than
  catastrophically — a system that only works with a flawless human is useless.
- **H4 (no runaway).** Auto-resolution never exceeds what the knowledge base can
  justify: suppressed events remain traceable to a high-confidence rule, and the
  false-suppression rate stays bounded as the base grows.

## Design

### Datasets

Generate `N = 12` benchmark instances with different seeds (and, once the
heterogeneous suite exists, different corruption profiles). Split into:

- **train sessions** — 6 datasets, reviewed in sequence, each contributing to a
  single growing knowledge base
- **held-out** — 6 datasets, never reviewed, used only for measurement

### Conditions

Every held-out dataset is cleaned four ways:

| Condition | Knowledge | Review | Purpose |
|---|---|---|---|
| `pipeline` | none | none | deterministic floor |
| `agent` | none | none | current stateless agent |
| `hitl-cold` | none | yes | value of review alone |
| `hitl-warm` | accumulated | yes | value of review **plus** memory |

H1 is `hitl-warm` vs `hitl-cold`. H2 is the number of queue items presented in
each. The `pipeline` and `agent` rows anchor both against the existing results.

### Protocol

1. Start with an empty `knowledge/`.
2. For each training dataset in order: run `hitl.py` with the oracle, distil,
   and record how many events the knowledge base auto-resolved *before* review.
3. After each training session, evaluate all 6 held-out datasets under
   `hitl-warm`, giving a learning curve rather than a single before/after point.
4. Repeat the whole protocol at oracle accuracies 1.0, 0.9, 0.75, 0.5 (H3).
5. Repeat with 3 seeds per configuration; report mean and spread.

### Metrics

**Quality:** RMSE, MAE, coverage, episode RMSE — comparable to the existing table.

**Expert economy (the headline):**
- events auto-resolved by knowledge, per dataset
- events still requiring human review, per dataset
- both plotted against number of prior sessions — the curve should fall

**Knowledge health:**
- items learned per session, and how many are rejected as unsafe at distillation
- false-suppression rate: events auto-rejected by a rule that ground truth says
  were genuine faults. **This is the safety metric and must be reported even if
  it is unflattering** — an agency needs to know the cost of automation.

### The money figure

Two panels sharing an x-axis of "review sessions completed":

- top: episode RMSE on held-out data, one line per oracle accuracy
- bottom: expert questions required per dataset, same lines

A falling bottom curve with a flat-or-falling top curve is the result: the system
asks less and stays as good. If the top curve rises while the bottom falls, the
system is trading correctness for convenience, which is the failure mode to watch
for and report honestly.

## What would falsify the claim

- `hitl-warm` indistinguishable from `hitl-cold` → knowledge does not transfer;
  the rules are too narrowly scoped to fire, or too generic to help. Report it,
  and inspect which rules never matched anything.
- False-suppression rate climbing with knowledge-base size → the system is
  learning to ignore real faults. This would be a serious negative result and
  must be published as such; it is exactly the "fail-open" failure mode
  EnviSmart warns about.
- Benefit collapsing below oracle accuracy ~0.9 → too fragile for deployment
  with real analysts, who disagree with each other.

## Cost

Training runs need triage and distillation (LLM); held-out evaluation runs can
reuse cached triage. Estimate ~12 LLM calls per session, 6 sessions × 4
accuracies × 3 seeds ≈ 850 calls. Budget for the sweep at low effort and
spot-check at high.

## Build order

1. `scripts/gen_suite.py` — N seeded datasets (shared with heterogeneous experiment)
2. `scripts/run_transfer.py` — the train/held-out protocol above
3. `scripts/analyze_transfer.py` — learning curves and the safety metric

Depends on the same batch-generation harness as the heterogeneous experiment, so
build that first and both experiments share it.
