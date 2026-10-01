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
TOOL LAYER     10 deterministic tools (src/tools/)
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
- [x] **Tool layer** — 10 deterministic tools + expert-pipeline baseline
- [x] **Agent loop** — model-agnostic; verified live with Claude Opus 4.8
- [x] **Evaluation harness** — repair RMSE + episode preservation, baselines
- [x] **Visualization** — tool + diagnostic figures
- [x] **Human-in-the-loop review** — web page, CLI, and oracle behind one protocol
- [x] **Three-tier memory** — expert judgement reaches detection, not just filtering
- [x] **Unit tests for the tool layer** — 36 golden-set tests, `pytest tests/`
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

## The application

A local web application is the primary interface. It covers the whole workflow,
not just review:

```bash
python src/hydro_fetch.py --out data_hydro    # real USGS gauge data
python src/lro_fetch.py --out data_lro        # raw + technician-corrected sensor data (ground truth)
python src/app.py --data data_hydro           # then open http://127.0.0.1:8000
python src/app.py --data data_hydro --llm sonnet   # same app; Claude also writes rules
python src/compare_usgs.py --data data_hydro  # our flags vs USGS's own quality codes
```

Two versions, chosen at start-up. Both learn from every answer: a check that
people keep turning down at a station becomes stricter there, and each new flag
leans the way the most similar answered flags went. With `--llm sonnet` (or
`opus`), Claude also reads the answers and their reasons and writes them up as
readable rules; without it nothing leaves the machine and there is no API cost.
On the Logan River test the rules removed about 20% more false alarms
(see *Real-data development cycle*). Step 4 shows which version is running and
what each way of learning has done.

Four numbered steps, in plain language for an analyst who is not a programmer:

| Step | What it shows |
|---|---|
| **1 · The data** | Which gauges, what they measure, how complete the record is |
| **2 · Find problems** | Runs the checks; reports what each one found. Nothing is changed yet |
| **3 · Review findings** | One reading at a time, with the evidence and a chart, confirm or reject |
| **4 · What it learned** | Every decision, who made it, and the thresholds they moved |

It runs on the Python standard library alone -- no web framework -- and talks to
nothing outside the machine. That is deliberate: this is meant for staff at an
agency where installing packages needs approval and data must not leave the
workstation.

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
| `detect_noise_bursts` | rolling MAD of second differences vs seasonal noise floor, network-spared | degraded precision (variance, not level) |
| `detect_outliers` | Hampel filter + **episode guard** | spikes (preserving real episodes) |
| `check_consistency` | physical identities across channels (PM2.5 ≤ PM10), blame by network deviation | one faulty channel of a two-channel instrument |
| `correct_drift` | **cross-sensor** two-pass robust reference + CUSUM | linear drift, step recalibration, unit switch |
| `impute_gaps` | gap-length-aware interpolation / climatology | missing, outages |
| `visualize` | matplotlib before/after with flags | reporting |

Together the detectors cover the standard anomaly taxonomy: **point** (range,
sentinel), **contextual** in time (Hampel), across the network (drift, episode
guard) and across channels (consistency), and **collective** (flatline, drift
span, noise burst).

The underlying methods are standard and citable (Hampel filter, MAD scaling,
CUSUM change-point detection, diurnal climatology), but they are **implemented
here directly on numpy/pandas** rather than delegated to scipy/statsmodels. That
keeps dependencies light and the numerics inspectable, at the cost of needing
its own test coverage — see Testing.

`src/pipeline.py` runs the tools in a fixed expert order and scores against
ground truth: heavy set **RMSE 364 -> 7.15**, golden set **316 -> 1.79**. It
doubles as the deterministic baseline the agent must beat.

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

By default the agent runs on stock detector thresholds so that model ablations
stay comparable. Pass `--knowledge knowledge` to give it the same expert memory
the HITL loop uses: calibrated per-series thresholds are applied inside the
tools, and distilled rules are added to its prompt as context. The fixed
`pipeline.py` never reads memory — it is the control.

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
# an analyst's whole session in one command: scan, review in the browser,
# then the agent applies, remembers and learns. Memory accumulates in knowledge/.
./review.sh                       # data_golden, LLM explains each flag
./review.sh data_golden2          # another dataset
./review.sh --no-llm              # free: deterministic explanations, no distillation

# the same, spelled out
python src/hitl.py --data data_golden --reviewer web --expert-name jeffrey

# hand-off mode: write the page now, replay the exported decisions later
python src/hitl.py --data data_golden --reviewer web --offline
python src/hitl.py --data data_golden --decisions ~/Downloads/decisions.json

# automated, for experiments — no human, no API cost
python src/hitl.py --reviewer oracle --no-triage
```

The web page is served on loopback by the pipeline itself; clicking **Finish
review** posts the decisions straight back and the run continues in-process.
Nothing leaves the machine.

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

Cross-sensor drift correction is the hard problem, and it went through four
real fixes, each caught by a golden-set test or a ground-truth measurement:

1. **The residual was wrong for a heterogeneous network.** Sensors legitimately
   sit at different levels, so `sensor - median(peers)` oscillated with the
   shared diurnal signal by several units a day and drowned every real step.
   Fixed with the standard co-location remedy: a robust affine alignment
   (`sensor ~ a*ref + b`, fitted on the majority mode) before taking the residual.
2. **Significance was judged against per-point scatter.** Drift is small per
   hour and obvious over weeks; demanding a 1,000-hour shift exceed 4x the
   hourly noise rejected every drift in the benchmark. Gates now use the
   standard error over the points that support the shift.
3. **The trusted reference was too small.** Two peers is not a median; the
   reference jumped between instruments and manufactured 15-20 unit steps on
   healthy sensors. The reference now keeps at least three peers.
4. **Seasonality masqueraded as drift.** Humidity on five of six sensors
   "stepped" in April; PM2.5 on all six "trended" through winter. A shift
   shared by a majority of the network is the season, not five instruments
   failing in unison -- so shared steps and trends are spared, the same
   principle as the episode guard.

Recall went from 2/10 to **22/25 across three datasets**. The remaining lever
is `practical_floor` (minimum correction as a multiple of the series' own
scatter), calibrated against ground truth on both benchmark sets:

| floor | golden RMSE | golden TP/FP | heavy RMSE | heavy TP/FP |
|---|---|---|---|---|
| off | 1.949 | 0/8 · 0 | 7.259 | 0/10 · 0 |
| 1.0 | 1.827 | 4/8 · 4 | 7.158 | 9/10 · 4 |
| **1.25** (default) | **1.790** | 2/8 · **1** | **7.151** | 9/10 · 3 |
| 1.5 | 1.779 | 2/8 · 0 | 7.092 | 8/10 · 2 |

The default is precision-first: net-positive on both sets with one false
correction on realistic data. The memory calibration tier lowers the floor
per-series as experts confirm drift on specific sensors, which is how recall
grows without paying for it globally.

## Real-data development cycle (Logan River)

The goal for an agency is to automate what technicians do by hand: deleting and
correcting bad sensor readings. The Logan River Observatory (Utah State
University) publishes, for every 15-minute reading at six river sites, the raw
value, the technician's corrected value and their qualifier code (Jones, Jones
& Horsburgh 2022, doi:10.4211/hs.a6ea89ae20354e39b3c9f1228997e27a). That is a
real answer key. Following pyhydroqc, a reading is anomalous when the
technician attached a qualifier; an hour is anomalous when most of its readings
are.

Splits are by time and site, never random: **learn** 2014-2017 (five sites),
**validation** 2018, **test** 2019 plus every year of Blacksmith Fork, a site
never seen while learning. The test data was used once, after every choice had
been made on validation.

Each quarter of the learning years: scan with everything learned so far -> the
30 readings whose answers teach most go to an analyst, simulated from the
technician's record -> verdicts and their evidence go to the ledger -> an LLM
(Claude Opus 5.5) distils rules -> the product is scored on 2018.

```bash
python src/lro_fetch.py && python src/lro_load.py          # data + answer key
python src/experiment_lro.py --tag nollm --no-llm            # learning, no API
python src/experiment_lro.py --tag opus --model claude-opus-5-5
python src/experiment_lro.py --tag opus --test-existing      # once, at the end
python src/plot_lro.py nollm opus                            # learning curves
```

**Test results** (hour level; "needs review" = flagged readings still left for a
person; LLM rows are the mean of repeated runs, range in brackets):

| Test set | Configuration | Runs | Precision | Recall | F1 | False alarms | Needs review |
|---|---|---|---|---|---|---|---|
| 2019, same sites | no memory | 1 | 0.49 | 0.39 | 0.43 | 3,871 | 6,275 |
| | learned, no LLM | 1 | 0.73 | 0.36 | 0.48 | 1,288 | 3,948 |
| | learned + Opus 5.5 rules | 3 | **0.77** (0.769-0.771) | 0.35 | 0.49 | **1,023** (1,019-1,026) | 3,589 (2,990-3,901) |
| | learned + Sonnet 5.5 rules | 1 | **0.77** | 0.36 | 0.49 | **1,013** | 3,895 |
| Blacksmith Fork, unseen | no memory | 1 | 0.22 | 0.11 | 0.15 | 1,853 | 1,801 |
| | learned, no LLM | 1 | 0.43 | 0.07 | 0.12 | 445 | 517 |
| | learned + Opus 5.5 rules | 3 | 0.44 (0.441-0.447) | 0.07 | 0.12 | 412 (405-417) | 494 (488-498) |
| | learned + Sonnet 5.5 rules | 1 | 0.44 | 0.07 | 0.12 | 409 | 520 |

The statistical learner is deterministic; LLM output varies between runs, so the
final configuration was repeated three times. `python src/summarize_lro.py` prints
this table and the cost.

What the cycle showed:

- **Learning mostly buys precision and analyst time.** About 440 answers cut
  false alarms by 74% on 2019 and 78% at the unseen site, and the review queue
  by 38% and 72%, at the cost of 8% (2019) and 38% (new site) of caught faults.
- **LLM rules add a small but consistent gain.** In all three Opus runs they
  left about 20% fewer false alarms than statistical learning alone on 2019
  (1,019-1,026 vs 1,288), and about 7% fewer at the unseen site. Sonnet 5.5
  matched Opus at half the cost.
- **Recall is capped by the detectors, not the learning.** The checks ever
  flag only 10% (2018) to 39% (2019) of technician-marked hours. Most
  technician fixes are small offset corrections, ice periods and deleted
  malfunction stretches that are not visible in the readings -- they come
  from field calibration visits. Catching them needs those visit records, or
  pyhydroqc-style detection of the jump a sensor makes when it is serviced.
- **Value corrections should stay off on rivers.** Correcting a gauge against
  its neighbours moved values *away* from the technician's (35% of 2018
  readings touched, at chance accuracy), so drift correction is now gated on
  measured peer agreement; even gated, corrections were slightly worse than
  leaving the raw values.
- **Guards the cycle added.** Point-by-point propagation used to cap every
  shift and barely changed a decision in 463 labels; it is now a
  kernel-weighted vote. An LLM rule loosened a threshold calibration had
  tightened and added 382 flags, 375 of them false; distilled rules may now only move a detector in the
  direction of their evidence, and only for a whole series.

API use: 90 distillation calls over six runs, about $8 in total at Sept 2026
prices (a run costs about $1.55 with Opus 5.5 and $0.80 with Sonnet 5.5). One
run stopped after 10 of 16 rounds when the account ran out of credit and was
not eligible for selection.

## Testing

```bash
python -m pytest tests/
```

| Scope | Coverage |
|---|---|
| **Data generator** | `src/verify.py` -- 15 assertions on signal physics and defect coverage |
| **Tool layer** | `tests/test_outliers.py`, `tests/test_cleaning_tools.py` -- golden fixtures where the right answer is known by construction: one spike + one corroborated episode (spike flagged, episode spared), a step on one sensor (corrected, peers untouched), sentinels, jitter/duplicates/gaps, imputation by gap length |
| **Memory** | `tests/test_memory.py` -- exact recall, reviewer conflict surfaced not averaged, calibration waits for evidence then moves bounded, a single voice can never earn `high`, a model-written rule cannot loosen what calibration tightened |
| **Agent loop** | verified live end to end; not unit-tested (LLM) |

Every fixture is deterministic and none calls a model. The step-correction test
is the one that caught drift fixes 1-3 above; the golden-set measurement caught
fix 4.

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
src/tools/        the 10 deterministic cleaning tools + CleaningSession
src/llm/          provider abstraction (anthropic, openai/local) + tool schemas
src/agent.py      the LLM agent loop
src/hitl.py       human-in-the-loop loop: remember -> scan -> recall -> triage -> review -> apply -> learn
src/review/       anomaly events, triage, reviewers (web/CLI/oracle), knowledge, memory, distillation
src/pipeline.py   fixed expert-order baseline over the same tools
src/evaluate.py   scores every method against ground truth
src/compare_usgs.py  compares our flags with USGS qualifiers on real data (no ground truth)
src/hydro_fetch.py   downloads USGS gauge data; dated snapshots keep provisional values
src/lro_fetch.py     downloads Logan River Observatory raw + technician-corrected data
tests/            36 golden-set tests (pytest)
run_demo.sh       one-command end-to-end demo
docs/experiments/ experiment designs
data/             generated artifacts (regenerate; not for version control)
figures/          diagnostic plots
```

## Reproducibility

Generation is seeded (`--seed`, `--defect-seed`) and deterministic; regenerate
rather than committing `data/`. The tools are deterministic, so the expert
pipeline is exactly reproducible. **The agent is not** — LLM sampling varies
between runs, so agent results should be reported over multiple runs with
variance, which is not yet done.
