# Agentic Cleaning of Environmental Time Series

An LLM agent that reasons about data quality in air-quality sensor networks and
orchestrates a library of deterministic cleaning tools — evaluated against a
synthetic benchmark with complete ground truth.

## Why synthetic data

Every defect in the benchmark is injected deliberately and logged with the value
it replaced. That makes the agent's behaviour *measurable* rather than merely
demonstrable: we can compute detection precision/recall per defect family and
repair error against the true values, which is not possible on real archives
where the ground truth is unknown.

## Architecture

```
AGENT LAYER    any LLM, tool-calling loop  (src/agent.py + src/llm/)
               profiles data, decides which tools to run and in what order,
               emits a natural-language cleaning report
      | calls
TOOL LAYER     8 deterministic tools  (src/tools/)
               profile_data, standardize_timeline, validate_ranges,
               detect_flatlines, detect_outliers, correct_drift,
               impute_gaps, visualize
      | operates on
DATA LAYER     synthetic generator  (src/signals.py, src/defects.py)
               clean signal + injected defects + ground-truth defect log
```

The separation is the point: the agent contributes *reasoning and
orchestration*, the tools contribute *reliability*. The agent selects and
parameterises tools — it never writes cleaning code, and it cannot add tools.

`src/domain.py` sits beside all three layers and holds the air-quality priors
(valid ranges, units, sentinel codes) that a practitioner knows before seeing
data. The cleaning tools import it; they never import the defect generator. That
keeps the tools runnable on real archives and makes it explicit that the cleaner
does not read the benchmark's answer key.

## Status

- [x] **Data layer** — generator, defect injection, verification suite (15 checks)
- [x] **Tool layer** — 8 deterministic tools + expert-pipeline baseline
- [x] **Agent loop** — model-agnostic; verified live with Claude Opus 4.8
- [x] **Evaluation harness** — repair RMSE + episode preservation, baselines
- [x] **Visualization** — tool + diagnostic figures
- [ ] **Unit tests for the tool layer** — `tests/` is empty (see Testing)
- [ ] **Multi-seed / variance reporting** — all numbers are currently single-seed
- [ ] **Heterogeneous-corruption experiment** — designed, not yet run
- [ ] **Real-data adapter** — synthetic only so far

## Positioning (related work)

Two recent papers are adjacent but leave the target gap open:

- **EnviSmart** (Guan et al., arXiv 2604.01647) — environmental domain, but about
  *governance* (audited handoffs, fail-stop before irreversible publication),
  not cleaning. Explicitly a practice report with **no quantitative benchmark**.
  Complementary: it is the governance layer *downstream* of this work.
- **TimeSeriesScientist** (Zhao et al., 2510.01538) — has a Curator agent that
  does LLM-chosen preprocessing, but it is **univariate and domain-agnostic**,
  and cleaning is only a means to forecasting — measured *indirectly* by forecast
  error (MAE/MAPE), never by whether the data was actually cleaned correctly.

**The gap:** nobody measures cleaning against ground truth, in a multi-sensor
environmental setting, with domain physics as signal. Two capabilities here are
structurally impossible for a univariate agent: **cross-sensor drift correction**
and **physical-consistency constraints** (PM10 >= PM2.5, NO2/O3 titration). The
**episode-vs-fault** distinction (preserving real haze episodes a threshold would
delete) is the headline example.

## Quickstart

The whole workflow, one command:

```bash
pip install -r requirements.txt
./run_demo.sh --no-llm      # deterministic path: no API key, no cost
./run_demo.sh               # full demo including the LLM agent
./run_demo.sh --web         # also builds the expert review page
```

Or run the stages individually:

```bash
python src/generate.py --out data_golden --profile golden --wide
python src/verify.py --data data_golden --figures figures_golden
python src/pipeline.py --data data_golden --out data_golden/cleaned_pipeline.csv
python src/hitl.py --data data_golden --reviewer oracle --no-triage
python src/evaluate.py --data data_golden
```

The LLM stages need credentials for whichever provider you use:

```bash
export ANTHROPIC_API_KEY=...
python src/agent.py --data data_golden --provider anthropic --model claude-opus-4-8
python src/hitl.py  --data data_golden --reviewer oracle --provider anthropic
```

## Tool layer

Eight deterministic tools the agent orchestrates. Each mutates a shared
`CleaningSession` and returns a compact JSON summary (the agent never handles the
317k-row frame directly).

| Tool | Method | Targets |
|---|---|---|
| `profile_data` | descriptive stats, missingness | reconnaissance |
| `standardize_timeline` | snap-to-grid, median dedup, reindex | jitter, out-of-order, duplicates, DST |
| `validate_ranges` | physical range + sentinel rules | impossible values, sentinel codes |
| `detect_flatlines` | exact-repeat runs | stuck sensors |
| `detect_outliers` | Hampel filter + **episode guard** | spikes (preserving real episodes) |
| `correct_drift` | **cross-sensor** two-pass robust reference + CUSUM | linear drift, step recalibration, unit switch |
| `impute_gaps` | gap-length-aware interpolation / climatology | missing, outages |
| `visualize` | matplotlib before/after with flags | reporting |

The underlying methods are standard and citable (Hampel filter, MAD scaling,
CUSUM change-point detection, diurnal climatology), but they are **implemented
here directly on numpy/pandas** rather than delegated to scipy/statsmodels. That
keeps dependencies light and the numerics inspectable, at the cost of needing
its own test coverage — see Testing.

`src/pipeline.py` runs the tools in a fixed expert order and scores against
ground truth: **RMSE 364 -> 8.2 (97.8% reduction)**, coverage 0.963 -> 0.997.
It doubles as the deterministic baseline the agent must beat.

### Tool ordering

The order is not arbitrary; it follows real dependencies:

1. `profile_data` first — pure reconnaissance, everything downstream responds to it
2. `standardize_timeline` before any value tool — outlier/drift/imputation logic
   all assume a regular, deduplicated grid
3. `validate_ranges` / `detect_flatlines` early — cheapest and highest-precision,
   and they NaN the wild values that would otherwise corrupt the drift reference
4. `correct_drift` after the detectors — it needs clean neighbours to build a
   trustworthy peer reference
5. `impute_gaps` last — it fills whatever the earlier steps turned into NaN

In live runs the agent reconstructs this ordering from the tool descriptions
alone, without being given the sequence.

## Agent layer

`src/agent.py` is the core contribution. An LLM agent receives the corrupted
panel, profiles it, reasons about which defects are present, and decides which
tools to call and in what order. It never writes cleaning code — the tools do the
math. The agent sees only the compact JSON summaries each tool returns (never the
317k-row frame), so context stays small and the approach scales to real archives.
Every call is recorded on the `CleaningSession`, giving a full provenance trace
(`data/agent_run_<provider>_<model>.json`).

### Model-agnostic by construction

The provider lives behind a small interface in `src/llm/`, so switching models is
a command-line flag and the tools never change:

| File | Role |
|---|---|
| `llm/base.py` | `ToolSpec` / `LLMProvider` / `RunResult` contract |
| `llm/tools_adapter.py` | the 8 tool schemas — one source of truth, every model sees the same contract |
| `llm/anthropic_provider.py` | Claude (manual `messages.create` loop; optional extended thinking) |
| `llm/openai_provider.py` | OpenAI **and** local models (Ollama/vLLM/LM Studio) via `--base-url` |
| `llm/registry.py` | `make_provider` factory |

```bash
python src/agent.py --provider anthropic --model claude-opus-4-8
python src/agent.py --provider openai --model gpt-4o
python src/agent.py --provider openai --model llama-3.3-70b \
    --base-url http://localhost:11434/v1     # local, no API cost
```

Outputs are tagged by provider and model, so `evaluate.py` picks up each run as
its own row — a model ablation requires no extra plumbing.

## Human-in-the-loop review

`src/hitl.py` runs the loop that makes the agent irreplaceable: it reviews its
own findings with a domain expert and keeps what it learns.

```
scan → group → recall → triage → review → apply → distill
```

1. **scan** — the deterministic detectors flag suspect cells
2. **group** — contiguous flags become `AnomalyEvent`s (18,380 flagged points
   collapse to ~131 reviewable events)
3. **recall** — established knowledge auto-resolves questions already settled
4. **triage** — the model explains each event from its evidence and rates its own
   certainty as `definite` or `dubious`
5. **review** — an expert adjudicates the ambiguous ones, giving a reason
6. **apply** — rejected findings are restored to their original values;
   confirmed ones are repaired and imputed
7. **distill** — the expert's reasoning becomes durable knowledge in `knowledge/`

```bash
# automated, for experiments — no human, no API cost
python src/hitl.py --reviewer oracle --no-triage

# full loop with a real expert at the terminal
python src/hitl.py --reviewer cli --provider anthropic
```

### Why events, not cells

The cleaning tools flag individual cells, which is right for repair and useless
for review — nobody adjudicates 900 separate spike cells. Events group contiguous
flags, and recurring findings in one series collapse further: a sensor emitting
1,893 negative readings across a year is *one* question ("is this sensor's zero
calibration broken?"), not 1,893. A review budget then selects the most
informative events, balanced across detectors, so expert time goes to genuine
ambiguity.

### The oracle

`OracleReviewer` answers from the ground-truth defect log behind the same
interface as the human. Without it no experiment is repeatable — thousands of
adjudications across dozens of datasets cannot come from a person. Its `accuracy`
parameter degrades it deliberately, because a system that only works with a
flawless expert is not a deployable result.

### Auditability

Every changed value traces to an event; every event carries the evidence that
produced it, the model's explanation, and the named expert who ruled on it. Only
`high`-confidence knowledge may auto-resolve anything, and each auto-resolution
records which rule fired. This is what makes the pipeline defensible when the
output is a public air-quality record.

See [`docs/experiments/knowledge-transfer.md`](docs/experiments/knowledge-transfer.md)
for the experiment measuring whether accumulated knowledge transfers to unseen
data — including the false-suppression safety metric.

## Evaluation

`src/evaluate.py` scores every method against the clean signal:

| method | RMSE | MAE | coverage | episode RMSE |
|---|---|---|---|---|
| dirty (no cleaning) | 364.3 | 16.6 | 0.963 | 448.2 |
| naive (z-score + interp) | 30.2 | 3.1 | 1.000 | **40.0** |
| expert pipeline | 8.2 | 2.0 | 0.997 | **9.3** |
| LLM agent (Claude Opus 4.8) | 8.2 | 2.0 | 0.997 | **9.3** |

**Episode RMSE** — error restricted to genuine high-pollution peaks (top 2% of
true values) — is the paper's headline. The naive z-score baseline's episode
error (40.0) is *worse* than its overall error: it deletes real pollution
episodes as outliers and interpolates through them. The domain-aware pipeline
preserves them (9.3). That gap is the quantitative form of the central claim,
and it is exactly what a univariate/threshold method cannot achieve.

### The open question: why the agent?

The agent's scores are **identical** to the fixed expert pipeline. That is not a
bug — on a single benchmark whose defect mix matches the pipeline's defaults, the
fixed order *is* optimal, so there is nothing to adapt. The agent independently
rediscovering that order is evidence its reasoning is sound, but it is not
evidence the agent is *needed*.

Closing that gap is the next experiment: a suite of datasets with **different**
defect profiles, where no single fixed pipeline wins everywhere. See
[`docs/experiments/heterogeneous-corruption.md`](docs/experiments/heterogeneous-corruption.md).

### Per-defect detection (expert pipeline, single seed)

| Defect | Precision | Recall | Notes |
|---|---|---|---|
| sentinel codes | 1.00 | 0.88 | |
| out-of-range | 1.00* | 0.96 | *precision vs *any* defect; also catches out-of-range drift/unit-switch/spikes |
| flatlines | 1.00 | 0.93 | |
| spikes | 0.69 | 0.52 | large spikes are caught earlier by range validation |
| drift (series-level) | high | 2/10 series | **the open frontier — see below** |

These numbers were computed ad hoc and are **not yet reproducible from a
committed script** — see Testing.

### The drift frontier

Cross-sensor drift correction is the hard, interesting problem. When several
sensors of the same variable drift at once (e.g. 3 of 6 PM2.5 sensors), the
network-median reference is *contaminated*: healthy sensors look drifted and real
drifters are masked. A two-pass robust reference (estimate drifters, rebuild the
reference from stable sensors) mitigates but does not solve this. The current
tool favours **precision over recall** — it only corrects drift it is confident
about (zero false corrections), and range validation independently cleans the
out-of-range portion of large drifts. Subtle in-range drift under a contaminated
reference is where an agent that reasons over physical constraints and a trusted
sensor subset should add value. This is a research contribution, not a bug.

## Testing

What is currently verified, and what is not:

| Scope | Status |
|---|---|
| **Data generator** | `src/verify.py` — 15 assertions on signal physics (PM10 >= PM2.5, NO2/O3 anticorrelation, diurnal peaks, seasonality) and defect coverage. All pass. |
| **Tool layer** | **No unit tests.** `tests/` is empty. Tools are exercised end-to-end by `pipeline.py` and by agent runs, which confirms they execute and produce plausible aggregate counts — not that they are individually correct. |
| **Agent loop** | Verified live end-to-end (Claude Opus 4.8): sensible tool ordering, grounded report, provenance written. |
| **Evaluation** | Runs and produces the table; metric definitions not yet sensitivity-tested. |

The gap that matters: the statistical numerics are hand-implemented, so
"it ran and the totals look reasonable" is weaker evidence than it appears.
Unit tests on small fixtures with known answers (one injected spike plus one real
episode → assert the spike is flagged and the episode spared) are the highest-
value next step.

## Corruption profiles

Two named profiles, both containing all 14 defect families -- they differ in
*rate*, not taxonomy, so results stay comparable.

| Profile | Anomalous cells | Purpose |
|---|---|---|
| `default` | ~15.8% | stress test: heavy damage, exercises every detector hard |
| `golden` | **~5.1%** | realistic evaluation set, in the range reported for operational low-cost networks |

```bash
python src/generate.py --out data_golden --profile golden --wide
python src/verify.py --data data_golden --figures figures_golden
```

The rate is measured as *value-level* anomalous cells (spikes, drift, sentinels,
flatlines, outages, ...) over all cells; row-level defects such as timestamp
jitter are counted separately since they corrupt a row's position rather than
its value.

An unrealistically dirty panel flatters the cleaning step -- when a sixth of the
data is visibly broken, almost any method posts a large improvement -- so the
golden set is the fairer basis for reported results. Drift extents are reduced
rather than drift removed: it is the widest family, and at default span two
drifting sensors alone would exceed the whole 5% budget.

## The dataset

Six sensors across three site types (urban / suburban / background), six
variables, hourly for calendar year 2024 — roughly 317k rows.

| Artifact | Contents |
|---|---|
| `data/clean.csv` | defect-free ground truth (never shown to the agent) |
| `data/dirty.csv` | the corrupted panel — the agent's input |
| `data/dirty_wide.csv` | same, one column per variable |
| `data/defect_log.csv` | one row per injected defect, with the true value |
| `data/metadata.json` | config, units, valid ranges, summary statistics |

Long format (`timestamp, sensor_id, site_type, variable, value`) is primary; it
joins cleanly against the defect log and matches how sensor networks publish.

### Signal realism

The clean signal is not noise with a trend. It encodes:

- winter-high seasonality for primary pollutants, summer-high for O3
- twin-peaked weekday rush-hour NO2, afternoon-peaked photochemical O3
- AR(1) persistence (pollution is autocorrelated hour to hour)
- multi-day regional haze episodes from a heavy-tailed distribution
- PM10 physically containing PM2.5, plus independent coarse dust
- O3 titration by NO2; humidity anticorrelated with temperature
- per-site pollution scaling, so background sites are genuinely cleaner

`src/verify.py` asserts each of these relationships holds.

### Defect taxonomy (14 families)

**Value-level:** `missing_random`, `missing_outage`, `spike`,
`impossible_value`, `sentinel_code`, `drift_linear`, `drift_step`, `flatline`,
`noise_burst`, `unit_switch`

**Row/temporal:** `duplicate_row`, `timestamp_jitter`, `out_of_order`,
`dst_artifact`

Roughly 23% of rows are affected by at least one defect; ~3.7% of cells are
missing.

Two invariants keep the benchmark scoreable:

1. `true_value` is always read from the pristine clean panel, never from the
   running dirty state — otherwise stacked defects would record an
   already-corrupted value as "truth" and silently poison the evaluation.
2. Cells already missing are skipped by later injectors, so each cell carries at
   most one value-level defect. An offline sensor cannot also emit a spike.

### Deliberately hard cases

The benchmark includes defects that defeat naive cleaning, which is the argument
for an agent that reasons rather than a fixed threshold pipeline:

- **Genuine pollution episodes** look like extreme outliers but must be
  preserved. Threshold-based outlier removal destroys real signal.
- **Flatlines** consist of individually plausible values; only their
  repetition betrays the fault.
- **Drift** is invisible in any single reading — it needs cross-sensor
  comparison against the network.
- **Near-duplicates** differ slightly, so exact-match deduplication misses them.
- **Unit switches** produce values that are in-range but wrong.

To avoid confounding the evaluation, pollutants use a smooth softplus floor at
the sensor detection limit rather than hard-clipping at zero — hard clipping
produces runs of exactly 0.0 that are indistinguishable from injected flatlines.

## Layout

```
src/domain.py     air-quality priors (ranges, units, sentinel codes) — imports nothing
src/signals.py    clean signal generation (physics)
src/defects.py    defect injection + ground-truth logging
src/generate.py   CLI orchestrator, writes benchmark artifacts
src/verify.py     generator checks + diagnostic figures
src/tools/        the 8 deterministic cleaning tools + CleaningSession
src/llm/          provider abstraction (anthropic, openai/local) + tool schemas
src/agent.py      the LLM agent loop
src/pipeline.py   fixed expert-order baseline over the same tools
src/evaluate.py   scores every method against ground truth
docs/experiments/ experiment designs
data/             generated artifacts (regenerate; not for version control)
figures/          diagnostic plots
tests/            (empty — see Testing)
```

## Reproducibility

Generation is seeded (`--seed`, `--defect-seed`) and deterministic; regenerate
rather than committing `data/`. The tools are deterministic, so the expert
pipeline is exactly reproducible. **The agent is not** — LLM sampling varies
between runs, so agent results should be reported over multiple runs with
variance, which is not yet done.
