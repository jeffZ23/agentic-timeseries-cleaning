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
4. **New checks**: Claude studies the faults the built-in checks miss in past
   records and designs extra checks for them, testing and revising each one
   against those records before it is used.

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
ENVCLEAN_DOMAIN=lro python src/app.py --data data_lro_hourly/test_later_year --knowledge knowledge_lro_llm --llm sonnet --checks checks_lro --port 8001
```

Then open http://127.0.0.1:8000. The `--llm` version needs `ANTHROPIC_API_KEY`.
`ENVCLEAN_DOMAIN` picks the river's priors (`hydrology`, the default, or `lro`).

## The application

Five steps down the left side, each showing where it stands:

| Step | What it does |
|---|---|
| **1 · Data** | Upload a CSV (button or drag and drop), drag the training/validation split along whole quarters, and see every station's whole record with faulty hours in red. Drag across a chart to zoom every station to that stretch (down to single hours), pan earlier or later, and click a reading for its hourly detail: which check flagged each hour, whether the answer key marks it, and where its review stands. Marks inside the holdout stay hidden |
| **2 · Scan** | Runs the checks and shows what each found. Nothing is changed. The rules behind each flag are one click away |
| **3 · Review** | One question at a time, with the quarters along the top. A one-line reason, a chart to zoom and read exact values, and a confidence meter. Answer for the reading, for its whole flagged stretch, or drag across the chart to mark just the faulty part. Keys: `F` fine, `E` error, `S` skip, `A` whole stretch on or off, `R` reason, `1`-`4` zoom |
| **4 · Validate** | Runs on the held-out data, read-only, against the checks alone, and charts each period as it looked before anyone answered about it |
| **5 · Memory** | Every decision and who made it, how each check was retuned, and rules you can switch off |

Light and dark themes, and it works at phone width. No downloads: the page is plain HTML, CSS and JavaScript served locally.

**Each batch updates the timeline.** When a batch of answers is finished, Claude
writes rules from the answers and reasons (LLM version), and the checks re-run
with everything learned. A summary says what changed: readings settled, flags
that flipped from leaning error to leaning fine or back, flags no longer raised.
It gives examples to spot-check (*That's wrong* counts as an answer) and lets
you turn off any rule. The next questions avoid readings much like ones already
answered.

**Reviewed in time order.** By default a batch asks about one quarter, oldest
first, then the review moves to the next (`--segments month` or `whole`, or the
buttons in step 3). An update only changes later quarters: reviewed quarters
stay exactly as they were, and that survives a restart (`segments.json` and
`reviewed_points.json.gz` in the memory folder). Turning off a rule does not
reach back into them either, and gauge-drift findings are still re-checked over
the whole record. *Whole timeline* re-scores everything on each update.

**A fair measure of learning.** Each quarter is scored the moment it comes up,
before anyone has answered about it, next to the same quarter with no memory.
Rows are marked when memory already held answers from that quarter or later.

**Upload your own data.** *Upload a CSV* in step 1 takes long files (one reading
per row) or wide ones (one column per measurement or station). Columns are
guessed from their names and can be corrected; a label column, if there is one,
becomes an answer key. Data must be hourly or finer. An upload gets its own
`uploads/<name>/` folder and an empty memory, with no physical limits and no
checks from another river; common logger error codes are still caught. To come
back to one: `python src/app.py --data uploads/<name>`.

**Training and validation.** The split is chronological, never shuffled, in whole
quarters, and can be changed in step 1. Two years or more: the last 4 quarters
are held out, so every season is on both sides. Shorter: about the last quarter
of the record, with a warning about the seasons it misses. Under 3 full quarters:
nothing is held out. Questions only come from training, and the holdout is not
loaded until *Validate* in step 4, which is read-only for memory and compares the
checks alone with what was learned. Without an answer key it can show how the
workload changed, not whether the decisions are right. Repeat runs are counted,
and answers from inside the holdout are reported. A Logan River `learn` folder
uses its `validation` folder instead.

**Demo with the answer key.** On data that ships the technician's answer key
(the Logan River splits), step 3 adds a demo button: *Answer from the record*
answers the questions the way the technician did (the simulated
analyst of the experiments), and every run and batch is scored against the
record, so the learning can be watched. Answers are recorded as the
technician's, never the analyst's, and the panel only scores on test data, so
test answers never reach memory. With a fresh memory folder on the training
years:

```bash
ENVCLEAN_DOMAIN=lro python src/app.py --data data_lro_hourly/learn --knowledge knowledge_demo --llm sonnet --checks checks_lro --port 8002
```

**Two versions**, chosen at start-up. Both learn from every answer. With
`--llm sonnet` (or `opus`), Claude also reads the answers and their reasons and
writes them up as rules; without it nothing leaves the machine and there is no
API cost. A badge in the header says which version is running.

## Results

### Headline: the whole system on data it never saw

Logan River, test data used once. Each part was fixed before testing; the
ranges are over four LLM development runs (three Opus 5.5, one Sonnet 5.5).

| Test set | Setup | Precision | Recall | F1 | False alarms | Needs review |
|---|---|---|---|---|---|---|
| 2019, same sites | built-in checks, no memory | 0.49 | 0.39 | 0.43 | 3,871 | 6,275 |
| | + learning from ~440 answers | 0.73 | 0.36 | 0.48 | 1,288 | 3,948 |
| | + Claude's rules | 0.77 | 0.36 | 0.49 | 1,013-1,026 | 2,990-3,901 |
| | **+ Claude's extra checks: full system** | **0.76** | **0.50** | **0.60** | 1,548-1,561 | 4,957-5,868 |
| Blacksmith Fork, unseen | built-in checks, no memory | 0.22 | 0.11 | 0.15 | 1,853 | 1,801 |
| | full system | 0.44 | 0.07 | 0.12 | 405-417 | 488-520 |

- **The parts add up on 2019.** Answers cut false alarms by 67%, Claude's
  rules bring that to 74%, and Claude's extra checks then catch 41% more
  faults (recall 0.36 to 0.50) for about 535 more false alarms. Their flags
  bring the review queue back near its starting size, but at 0.76 precision
  rather than 0.49.
- **At a new site only the learning from answers carries over**: 78% fewer
  false alarms, at the cost of recall (0.11 to 0.07). Rules and extra checks
  are station-specific.
- `python src/experiment_checks.py --tag sonnet --full-system opus-v2 opus-v2-r2 opus-v2-r3 sonnet-v2`

### Reviewing quarter by quarter, then validating

Logan River 2014-17, fresh memory, the 25 extra checks, no rules written:
16 batches of up to 30 questions answered from the technician's record, 461
answers in all. The reasons are templated technician text, so expert reasoning
is still untested.

Each quarter from 2014Q2 on, scored before any answer about it, summed:
false alarms **13,141 without memory, 4,332 with (-67%)**.

Validation on 2018, held out throughout:

| | Checks alone | With 461 answers |
|---|---:|---:|
| Precision | 0.38 | **0.79** |
| Recall | 0.17 | 0.13 |
| F1 | 0.235 | 0.225 |
| False alarms | 3,856 | **474** |
| Left for review | 6,080 | **3,454** |

The gain is fewer false alarms and less to review, at a cost in faults caught; F1
does not improve. Some quarters paid heavily for it: 2016Q2 recall fell from 27.5%
to 0.7%, and 2016Q3 from 42.8% to 19.7%.

### Updating the timeline after each batch

Scan at the front, then answer batches of 30 questions, simulated from the
technician's record, on 2014-2017. The arms differ only in what a batch changes
before the next is asked. Scored on hours nobody has answered; one deterministic
run per arm, no LLM, test data untouched.

| After each batch | Answers | False alarms left (from 11,510) | Recall (from 0.099) | Answers to 70% fewer false alarms | Repeat questions | 2018 precision / false alarms |
|---|---|---|---|---|---|---|
| Nothing: the front scan stands | 477 | 11,384 | 0.098 | never | 267 (56%) | 0.60 / 747 |
| Re-score similar flags | 476 | 7,766 | 0.081 | never | 144 (30%) | 0.34 / 2,260 |
| Re-scan with what was learned | 476 | 3,349 | 0.065 | 416 | 140 (29%) | 0.62 / 653 |
| **+ ask later about repeats** (the app) | 452 | **1,263** | 0.066 | 179 | **48 (11%)** | **0.78 / 273** |
| + one quarter at a time | 445 | 1,624 | 0.067 | 118 | 79 (18%) | 0.79 / 259 |
| + Claude's rules from the answers and reasons | 473 | **685** | 0.066 | 180 | 65 (14%) | 0.79 / 241 |

A repeat is a question whose answer the closest earlier answer (same check and
measurement, closely similar evidence) already gave. The gain costs recall, a
third of the faults caught on this record, because learning only makes checks
stricter. Claude's rules cut false alarms on this record by a further 46% (the
"+ ask later" row against the rules row) at no further loss of recall, for 16 calls
and $0.93; they do not reach the 70% mark sooner. The reasons here are the
technician record's short, templated ones, not an expert's free text.
`python src/experiment_updates.py --tag nollm`, then `--tag sonnet --arms rules_novel`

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

### Claude designs checks for the faults the built-in checks miss

The built-in checks ever flag only 10-39% of technician-marked hours. For each
measurement, Claude (Sonnet 5.5) was shown the faults they missed in the
2014-2017 record, summarised as evidence next to normal readings, and proposed
checks from a fixed menu (`tools/learned_checks.py`: nine check types such as
"far from its 1-week normal", "daily cycle lost", "water near freezing", each
with bounded settings, a minimum duration, and optional stations and months).
Each proposal was run on the record and the results went back to Claude, for
four rounds; a check was kept only if at least half its new flags were real
faults. A plain search over the same menu (2,736 combinations per measurement,
against Claude's ~25) is the baseline. Test data used once:

| Test set | With the learned memory | Precision | Recall | F1 | False alarms | Needs review |
|---|---|---|---|---|---|---|
| 2019, same sites | built-in checks | 0.73 | 0.36 | 0.48 | 1,288 | 3,948 |
| | **+ Claude's 25 checks** | **0.73** | **0.50** | **0.60** | 1,823 | 5,915 |
| | + 48 search checks | 0.42 | 0.58 | 0.49 | 7,615 | 12,575 |
| Blacksmith Fork, unseen | built-in checks | 0.43 | 0.07 | 0.12 | 445 | 517 |
| | + Claude's checks | 0.43 | 0.07 | 0.12 | 445 | 517 |
| | + search checks | 0.22 | 0.09 | 0.13 | 1,484 | 1,656 |

- On a later year, Claude's checks raise recall from 0.36 to 0.50 at unchanged
  precision -- the best F1 of any configuration. The search catches more but
  at six times the false alarms and three times the review work.
- They do not transfer to a new site: nearly all are tied to the stations they
  were designed on (ice at Tony Grove, a low-flow exposed sensor at Mendon).
  A new site needs checks designed from its own history.
- No check helped dissolved oxygen or water temperature: those missed faults are
  not visible in the readings.
- Design cost: 24 calls, $0.76. `python src/experiment_checks.py --tag NAME`.

The accepted checks run as an extra detection stage (`--checks` in the app);
their flags say which check raised them and its track record.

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
    scoring.py           agreement with the answer key (experiments and the demo)
  domains/               river priors: hydrology (USGS), lro (Logan River)
  llm/                   model-agnostic access (Anthropic, OpenAI-compatible)
  lro_fetch.py, lro_load.py        Logan River data and answer key
  experiment_lro.py                the development cycle (learn, validate, test once)
  summarize_lro.py, plot_lro.py    results table with spread and cost; learning curves
  hydro_fetch.py, compare_usgs.py  USGS data and the comparison with USGS codes
  tools/learned_checks.py          the menu of extra checks, and running them
  review/check_agent.py            Claude designs checks from missed faults; search baseline
  experiment_checks.py             design, validate on 2018, test once
  experiment_updates.py            does updating after each batch spare repeat questions?
tests/                   46 tests: checks, learning guarantees, the end-to-end scan, app answers
```

Data, run outputs, memories and designed checks (`data_*`, `runs/`, `knowledge_*`,
`checks_*`) are not in git.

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
