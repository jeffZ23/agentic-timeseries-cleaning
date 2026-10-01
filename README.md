# River sensor QC that learns from analysts

Agencies that run river sensors spend technician time finding and fixing bad
readings by hand: stuck sensors, sudden spikes, logger error codes, drifting
gauges. This project automates the first pass and learns from the people who
check it.

1. **Checks** flag suspect readings with deterministic, explainable methods.
2. **Review** asks an analyst about one reading at a time -- only the readings
   whose answers would teach the system the most.
3. **Learning** uses every answer: a check people keep turning down becomes
   stricter, new flags lean the way similar answered ones went, and optionally
   Claude writes the answers up as readable rules.

It runs locally (Python standard library web server, no framework) and keeps an
audit trail of every decision, who made it, and what it changed.

## Data

Two real datasets, both public:

| Dataset | What it is | Answer key |
|---|---|---|
| **Logan River Observatory** (Utah State University) | 6 river sites, 2014-2019, every 15 minutes: water temperature, conductivity, pH, dissolved oxygen, turbidity, water level | Yes: for every reading, the raw value, the technician's corrected value and their qualifier code ([Jones, Jones & Horsburgh 2022](https://doi.org/10.4211/hs.a6ea89ae20354e39b3c9f1228997e27a)) |
| **USGS Illinois River** | 5 gauges, 2024 (approved by USGS), plus a dated snapshot of recent provisional data | Partly: USGS's own quality codes |

The USGS snapshot (`data_hydro_snapshot_2026-09-30/`) is the only copy of that
provisional data. Once USGS approves the period, downloading the same window
again and comparing the two gives USGS's own deletions and corrections.

## Quick start

```bash
pip install -r requirements.txt
python src/lro_fetch.py && python src/lro_load.py      # Logan River data + answer key
python src/hydro_fetch.py --out data_hydro             # USGS Illinois River data
```

The application, in either of its two versions:

```bash
ENVCLEAN_DOMAIN=lro python src/app.py --data data_lro_hourly/test_later_year --knowledge knowledge_lro_nollm
ENVCLEAN_DOMAIN=lro python src/app.py --data data_lro_hourly/test_later_year --knowledge knowledge_lro_llm --llm sonnet --port 8001
```

Then open http://127.0.0.1:8000. The `--llm` version needs `ANTHROPIC_API_KEY`.
`ENVCLEAN_DOMAIN` picks the river's priors (`hydrology`, the default, or `lro`).

## The application

Four numbered steps, in plain language for an analyst who is not a programmer:

| Step | What it shows |
|---|---|
| **1 · The data** | Which stations, what they measure, how complete the record is |
| **2 · Find problems** | Runs the checks and reports what each found. Nothing is changed yet |
| **3 · Review findings** | One reading at a time: a one-line reason it was flagged (full detail on request) and a chart to zoom from close-up to three weeks and read exact values. Answer for the reading, for its whole flagged stretch, or drag across the chart to mark just the faulty part. Batches of 10-100 questions |
| **4 · What it learned** | Every decision and who made it, how each check was retuned, and the rules |

**Two versions**, chosen at start-up. Both learn from every answer. With
`--llm sonnet` (or `opus`), Claude also reads the answers and their reasons and
writes them up as rules; without it nothing leaves the machine and there is no
API cost. A badge in the header says which version is running.

## Results

### Logan River: learning from a technician's record

The system met the record one quarter at a time (2014-2017), asking an analyst
-- simulated from the technician's record -- 30 questions per quarter. Choices
were made on 2018; the test data (2019, and Blacksmith Fork, a site never seen
while learning) was used once at the end.

| Test set | Configuration | Runs | Precision | Recall | False alarms | Needs review |
|---|---|---|---|---|---|---|
| 2019, same sites | no memory | 1 | 0.49 | 0.39 | 3,871 | 6,275 |
| | learned, no LLM | 1 | 0.73 | 0.36 | 1,288 | 3,948 |
| | learned + Opus 5.5 rules | 3 | **0.77** (0.769-0.771) | 0.35 | **1,023** (1,019-1,026) | 3,589 |
| | learned + Sonnet 5.5 rules | 1 | **0.77** | 0.36 | **1,013** | 3,895 |
| Blacksmith Fork, unseen | no memory | 1 | 0.22 | 0.11 | 1,853 | 1,801 |
| | learned, no LLM | 1 | 0.43 | 0.07 | 445 | 517 |
| | learned + Opus 5.5 rules | 3 | 0.44 (0.441-0.447) | 0.07 | 412 (405-417) | 494 |
| | learned + Sonnet 5.5 rules | 1 | 0.44 | 0.07 | 409 | 520 |

- **Learning mostly saves analyst time.** About 440 answers cut false alarms by
  74% (2019) and 78% (new site), and the review queue by 38% and 72%, at the
  cost of 8% and 38% of the faults it caught.
- **LLM rules add a small, consistent gain**: about 20% fewer false alarms than
  learning without them on 2019, 7% at the new site. Sonnet 5.5 matched Opus at
  half the cost (about $0.80 against $1.55 per run).
- **Recall is capped by the checks, not the learning.** The checks ever flag
  10-39% of technician-marked hours. Most technician fixes are small offset
  corrections, ice periods and deleted malfunction stretches made from field
  calibration visits, not visible in the readings.
- **Value corrections stay off on rivers.** Correcting a gauge against its
  neighbours moved values away from the technician's, so drift correction runs
  only where stations measurably move together.

`python src/summarize_lro.py "no LLM=nollm-pw1" "Opus 5.5=opus-v2,opus-v2-r2,opus-v2-r3"`
reprints the table with ranges and cost; `python src/plot_lro.py ...` draws the
learning curves.

### USGS Illinois River: our flags against USGS's review

USGS had approved 99.3% of the 2024 readings, after its own staff corrected
drift and deleted bad values, so flags on approved data are disagreements with
USGS. Before drift correction was gated on peer agreement, the checks flagged
31% of approved hours (drift alone 28%); they now flag 3.2% (stuck sensor 2.7%,
mostly water at freezing in winter; spikes 0.4%). `python src/compare_usgs.py`.

## How learning works, and what keeps it safe

| Way of learning | What an answer does | Guard |
|---|---|---|
| Check sensitivity | When people mostly turn down a check's flags (at least 5 answers), that check tightens one step there | Only ever tightens; broader scopes need more answers from more stations |
| Similar past answers | Each new flag's confidence becomes a vote of the closest answered flags (same check and measurement) | Informs, never decides; a stretch answer counts once, a marked stretch twice (its faulty and its fine part) |
| Rules (optional, Claude) | The answers and reasons are written up as rules with an explicit scope and action | A rule acts alone only after 2+ people uphold it in 3+ sessions; until then it leans a decision by 0.25. A model-written rule may move a check only the way its evidence points |

## Layout

```text
src/
  app.py                 web application entry point (--llm off|sonnet|opus)
  webapp/                server, state, and the page (static/)
  tools/                 the five checks: timeline, ranges, stuck sensor, spikes, drift
  review/
    loop.py              one pass over a dataset, shared by the app and experiments
    points.py            flagged readings, their evidence, active selection, propagation
    memory.py            ledger of answers, calibration, detector policy
    knowledge.py         rules: matching, graded confidence, storage as markdown
    distill.py           Claude writes answers up as rules, with safety checks
    peers.py             do the other stations move with this one?
    technician.py        simulated analyst answering from the technician record
  domains/               river priors: hydrology (USGS), lro (Logan River)
  llm/                   model-agnostic access (Anthropic, OpenAI-compatible)
  lro_fetch.py, lro_load.py        Logan River data and answer key
  experiment_lro.py                the development cycle (learn, validate, test once)
  summarize_lro.py, plot_lro.py    results table with spread and cost; learning curves
  hydro_fetch.py, compare_usgs.py  USGS data and the comparison with USGS codes
tests/                   32 tests: checks, learning guarantees, the end-to-end scan, app answers
```

Data and run outputs (`data_*`, `runs/`, `knowledge_*`) are not in git.

## Tests

```bash
python -m pytest tests/
```

Fixtures are small panels where the right answer is known by construction, so a
failure means a real bug. No test calls a model.

## Related work

The closest prior work is pyhydroqc (Jones, Jones & Horsburgh 2022, *Toward
automating post processing of aquatic sensor data*, Environmental Modelling &
Software 151), which detects and corrects anomalies on the same Logan River data
with model-based residuals. This project adds the analyst in the loop: learning
from answers over time, with an audit trail fit for an agency.

## History

An earlier phase used a synthetic air-quality benchmark, a tool-calling LLM
agent and an event-based review loop. They are preserved in git under the tag
`pre-cleanup` (`git checkout pre-cleanup`).
