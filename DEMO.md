# Demo script (≈ 12 minutes)

Everything below runs from the project folder. Open a terminal, then:

```bash
cd ~/Desktop/agentic-env-cleaning
```

State before you start: `knowledge/` holds three review sessions by the
author (35 decisions, 5 rules). That is deliberate — the memory is the
point. To start from a blank slate instead: `./reset_memory.sh`.

---

## 1 · The benchmark and the fixed baseline — 1 minute, free

```bash
./run_demo.sh --no-llm
```

**Say while it runs:**
- No real data yet, so we built a benchmark with **ground truth**: 6 sensors ×
  6 variables × a year, ~317k hourly cells, with ~5% corrupted by **14 defect
  families** logged cell by cell. Every result is scored against truth.
- 15 physics checks confirm the synthetic world is plausible (PM10 ≥ PM2.5,
  ozone peaks in the afternoon, winter PM higher than summer…).
- The **expert pipeline** is ten deterministic tools in a fixed order. It is
  the control. RMSE 315 → 1.66.
- **Watch the last table.** The naive z-score baseline is *worse on episode
  RMSE than overall* — it deletes real pollution episodes as outliers. Every
  domain-aware row stays low. That is the central claim, quantified.

## 2 · The agent plans the cleaning itself — 30 seconds, free

```bash
python3 src/agent.py --data data_golden --model claude-opus-4-8 --show-last
```

**Say:**
- This replays the saved run (a live run is ~3 minutes and ~$1; do it live
  if there is time: drop `--show-last`).
- The model never touches a number. It sees ten tools and chooses the order
  and parameters from evidence. It found "structure before values", put the
  noise-burst detector **before** the spike filter and the cross-channel
  check **after** the single-series detectors — the same order we arrived at
  empirically — and then visualised one of the three series it had just
  drift-corrected, to inspect its own least-certain action.
- Same tools, any model: `--provider openai --model …` is the ablation axis.

## 3 · Human-in-the-loop, live — 5 minutes, ≈ $0.50

```bash
./review.sh --budget 8
```

**Watch the first lines of output:** the system reads its memory *before*
scanning — `ledger: N events already decided` — and the tool thresholds it
will use. Then the browser opens.

**In the browser** (the professor drives): each card is one anomaly event —
what was flagged, how sure the system is, the model's plain-language
explanation, the series with the flagged span hatched in red, the network
median for comparison.

- **R** = remove (it is a fault) · **K** = keep (real data; a reason is
  required — this sentence is what the system learns from) · **S** = skip ·
  **N / P** = next / previous.
- Try keeping one flag with a real-world reason: *"fireworks night"*,
  *"construction next to the inlet that week"*, *"this unit runs 2° warm"*.
- Click **Finish review**. The page says "back to the terminal".

**Back in the terminal**, the run continues on its own: applies the
verdicts, records them, distils rules, and prints where each landed.

## 4 · What it learned — 30 seconds, free

```bash
python3 src/memory_report.py
```

**Say, section by section:**
- **Calibration** — thresholds the *next* scan will use, each with its reason
  (e.g. a sensor note pinning `n_sigma 8` on a unit an analyst called noisy).
  Calibration only tightens; loosening needs an explicit expert rule.
- **Ledger** — every decision, who, when, why. Append-only. Disagreements
  between analysts are kept and re-asked, never averaged.
- **Rules** — distilled by the model, *gated by code*: a rule whose direction
  contradicts the verdicts is rejected; confidence is earned (three sessions,
  two reviewers) and never declared; only `high` rules act on their own, the
  rest inform the model's explanations. Open one file — it is plain markdown
  an auditor can read, edit, or delete.

## 5 · Run it again — 1 minute (optional)

```bash
./review.sh --budget 8
```

The events just decided are **not asked again** (`ledger: … already
decided`); the queue is new questions. This is the loop closing.

---

## If something goes wrong

| Symptom | Fix |
|---|---|
| `credit balance is too low` | API credit ran out; use `./review.sh --no-llm` (same loop, deterministic explanations, no distillation) |
| Browser did not open | copy the `http://127.0.0.1:…` URL from the terminal into any browser |
| Want a blank memory | `./reset_memory.sh` |
| Want the numbers again | `python3 src/evaluate.py --data data_golden` |

Cost of the whole script with the LLM steps: about $1–2. Without: $0.
