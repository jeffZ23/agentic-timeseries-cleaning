"""Generate a self-contained HTML review page for a domain expert.

The CLI reviewer works, but it asks an expert to judge a time series from
summary statistics alone. Anomaly review is a fundamentally visual task: whether
a flat run is a stuck sensor or a calm night, or whether a spike is a fault or a
plume, is obvious from the shape of the surrounding data and nearly impossible
from a table of numbers.

This module renders each queued event as a plot of its series in context, with
the flagged region highlighted and the rest of the network drawn behind it for
comparison, plus the evidence and the model's explanation. The expert confirms
or rejects with a reason, and exports a decisions file that feeds back into
`hitl.py`.

The page is a single file with no external requests: it opens from disk, works
offline, and can be emailed to an analyst at an agency that will not install
anything. Everything it needs is embedded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from review.candidates import AnomalyEvent
from tools.session import ORIGINAL_VALUE, CleaningSession

# Hours of surrounding data drawn on each side of an event, so the expert sees
# what "normal" looks like for that sensor rather than judging in isolation.
CONTEXT_HOURS = 96
MAX_POINTS = 320  # downsample target, keeps the page small and the SVG legible
# Below this many flagged points an event counts as sparse, and every flagged
# point is kept through downsampling so none is lost.
SPARSE_FLAG_LIMIT = 400


def _series_payload(
    session: CleaningSession, event: AnomalyEvent
) -> dict:
    """Values around one event, plus the network median for comparison."""
    df = session.frame
    col = ORIGINAL_VALUE if ORIGINAL_VALUE in df.columns else "value"

    # Context scales with the event: 96 fixed hours around a 1,500-hour drift
    # span would leave the flagged region filling the entire plot with no
    # baseline to compare against.
    event_hours = max(
        1, int((pd.Timestamp(event.end) - pd.Timestamp(event.start)).total_seconds() // 3600)
    )
    pad_hours = max(CONTEXT_HOURS, int(event_hours * 0.35))
    start = pd.Timestamp(event.start) - pd.Timedelta(hours=pad_hours)
    end = pd.Timestamp(event.end) + pd.Timedelta(hours=pad_hours)

    same_var = df[df["variable"] == event.variable]
    window = same_var[
        (same_var["timestamp"] >= start) & (same_var["timestamp"] <= end)
    ]
    if window.empty:
        return {"t": [], "v": [], "peers": [], "flagged": []}

    subject = (
        window[window["sensor_id"] == event.sensor_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    if subject.empty:
        return {"t": [], "v": [], "peers": [], "flagged": []}

    # Peer median gives the expert the cross-sensor context that decides most
    # of these calls -- is this sensor alone, or is the whole network moving?
    peers = (
        window[window["sensor_id"] != event.sensor_id]
        .pivot_table(index="timestamp", columns="sensor_id", values=col)
        .median(axis=1)
        .reindex(subject["timestamp"])
    )

    # Mark which points belong to the event itself, using its real sub-ranges so
    # a recurring event highlights each occurrence rather than one long block.
    ts = subject["timestamp"].to_numpy()
    flagged = np.zeros(len(subject), dtype=bool)
    for run_start, run_end in event.runs or [[event.start, event.end]]:
        flagged |= (ts >= np.datetime64(pd.Timestamp(run_start))) & (
            ts <= np.datetime64(pd.Timestamp(run_end))
        )

    # Downsample for page size, but never drop a flagged point. Plain striding
    # loses them: 54 spikes scattered over a year, sampled every 27th hour,
    # leaves 2 visible -- the plot would contradict the "54 occurrences" caption
    # and hide most of what the expert is being asked to judge.
    n = len(subject)
    step = max(1, n // MAX_POINTS)
    keep = np.zeros(n, dtype=bool)
    keep[::step] = True
    # Protect sparse anomalies only. A handful of scattered spikes must all
    # survive or the plot contradicts its own caption; but a 5,000-hour drift
    # span is contiguous, so striding it keeps the band perfectly visible while
    # leaving room for the surrounding normal data the expert compares against.
    if int(flagged.sum()) <= SPARSE_FLAG_LIMIT:
        keep |= flagged
    idx = np.flatnonzero(keep)

    def clean_list(arr):
        return [None if (x is None or not np.isfinite(x)) else round(float(x), 2) for x in arr]

    return {
        "t": [str(pd.Timestamp(x))[:16] for x in ts[idx]],
        "v": clean_list(subject[col].to_numpy()[idx]),
        "peers": clean_list(peers.to_numpy()[idx]),
        "flagged": [bool(x) for x in flagged[idx]],
        # True number of separate occurrences, from the event itself, so the
        # label never depends on what survived sampling.
        "n_runs": len(event.runs or [[event.start, event.end]]),
    }


_DETECTOR_PLAIN = {
    "sentinel": "error code",
    "impossible": "impossible value",
    "spike": "sudden jump",
    "flatline": "stuck reading",
    "noise_burst": "unusually jittery readings",
    "inconsistent": "fine particles exceed total particles",
    "drift": "drifting away from neighbours",
}

_VARIABLE_PLAIN = {
    "pm25": "PM2.5 (fine particles)",
    "pm10": "PM10 (coarse particles)",
    "no2": "nitrogen dioxide",
    "o3": "ozone",
    "temperature": "temperature",
    "humidity": "humidity",
}


def _plain_facts(event: AnomalyEvent) -> list[str]:
    """Translate detector evidence into sentences a monitoring analyst reads.

    The evidence dict is right for the model and wrong for a person: nobody at
    an agency should have to know what a robust z-score is to decide whether a
    reading is real. Each detector gets the two or three facts that actually
    decide the call, in the order an analyst would ask for them.
    """
    ev = event.evidence
    d = event.detector
    facts: list[str] = []
    n = ev.get("n_points", event.n_points)

    if d == "sentinel":
        v = ev.get("observed_min", ev.get("observed_max"))
        facts.append(f"The logger wrote {v:g} -- an error code, not a measurement." if v is not None
                     else "The logger wrote an error code instead of a measurement.")
    elif d == "impossible":
        lo, hi = ev.get("observed_min"), ev.get("observed_max")
        if lo is not None and lo < 0:
            facts.append(f"Readings as low as {lo:g}, which is below zero and physically impossible.")
        elif hi is not None:
            facts.append(f"Readings up to {hi:g}, beyond what this instrument can physically measure.")
    elif d == "spike":
        hi, med = ev.get("observed_max"), ev.get("local_median")
        z = ev.get("robust_z") or ev.get("robust_z_max")
        if hi is not None and med is not None:
            facts.append(f"Reading jumped to {hi:g}, against a normal level of about {med:g} here.")
        if z is not None:
            facts.append(f"That is roughly {z:.0f}x the usual hour-to-hour variation.")
    elif d == "flatline":
        v = ev.get("observed_min")
        facts.append(f"Reported exactly {v:g} for {n} hours in a row." if v is not None
                     else f"Reported the same value for {n} hours in a row.")
        facts.append("Real air changes hour to hour; an identical value usually means the sensor stopped updating.")
    elif d == "drift":
        mean, med = ev.get("observed_mean"), ev.get("local_median")
        if mean is not None and med is not None:
            delta = mean - med
            facts.append(f"Ran about {abs(delta):g} {'above' if delta > 0 else 'below'} neighbouring sensors for {n} hours.")
        facts.append("Neighbouring sensors did not shift, which points to this instrument rather than the air.")

    frac = ev.get("network_elevated_fraction")
    if frac is not None and d in {"spike", "drift", "flatline"}:
        pct = round(frac * 100)
        if frac >= 0.5:
            facts.append(f"{pct}% of the other sensors were also elevated at the time -- consistent with a real regional event.")
        elif frac <= 0.2:
            facts.append(f"Only {pct}% of other sensors were elevated -- this sensor moved on its own.")
        else:
            facts.append(f"{pct}% of other sensors were elevated -- partial agreement across the network.")

    if ev.get("recurring"):
        facts.append(f"Happened {ev.get('n_occurrences', '?')} separate times across the record.")

    return facts[:4]


def _certainty(event: AnomalyEvent) -> dict:
    """Plain-language certainty label and the one-line reason behind it."""
    c = event.confidence if event.confidence is not None else 0.5
    if event.verdict == "definite":
        return {"level": "obvious", "label": "Obvious error",
                "line": "The physics settles this one; it is listed so you can audit it, not because it needs a decision."}
    if c >= 0.65:
        return {"level": "likely", "label": "Probably an error",
                "line": "The evidence leans toward a sensor fault. Worth a quick look."}
    if c >= 0.4:
        return {"level": "unclear", "label": "Unclear -- your call",
                "line": "The evidence could support either a fault or real data. This is exactly the case your judgement is for."}
    return {"level": "doubtful", "label": "Probably real data",
            "line": "The detector fired, but the pattern looks more like genuine air quality than a fault."}


def build_review_page(
    session: CleaningSession,
    events: list[AnomalyEvent],
    out_path: str = "review.html",
    session_id: str = "",
) -> str:
    """Write the review page and return its path."""
    payload = []
    for e in events:
        payload.append(
            {
                "id": e.id,
                "sensor": e.sensor_id,
                "variable": e.variable,
                "detector": e.detector,
                "start": e.start,
                "end": e.end,
                "n_points": e.n_points,
                "verdict": e.verdict or "dubious",
                "confidence": e.confidence if e.confidence is not None else 0.5,
                "explanation": e.explanation,
                "action": e.proposed_action,
                "facts": _plain_facts(e),
                "certainty": _certainty(e),
                "detector_plain": _DETECTOR_PLAIN.get(e.detector, e.detector),
                "variable_plain": _VARIABLE_PLAIN.get(e.variable, e.variable),
                "series": _series_payload(session, e),
            }
        )

    html = _TEMPLATE.replace("__DATA__", json.dumps(payload)).replace(
        "__SESSION__", session_id or "review"
    )
    path = Path(out_path)
    path.write_text(html)
    return str(path)


def serve_and_wait(html_path: str, open_browser: bool = True) -> dict[str, dict]:
    """Serve the review page locally and block until the expert finishes.

    The page POSTs its decisions to `/decisions`; this returns them in the same
    shape `load_decisions` produces, so the pipeline continues in-process with
    no file handling by the reviewer. Loopback only -- nothing leaves the
    machine.
    """
    import http.server
    import threading
    import webbrowser

    html = Path(html_path).read_bytes()
    result: dict = {}
    done = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):  # keep the terminal for the pipeline's own output
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_POST(self):
            if self.path != "/decisions":
                self.send_response(404); self.end_headers(); return
            n = int(self.headers.get("Content-Length", 0))
            raw = json.loads(self.rfile.read(n) or b"{}")
            entries = raw.get("decisions", raw) if isinstance(raw, dict) else raw
            result.update({d["id"]: d for d in entries if d.get("verdict")})
            self.send_response(200); self.end_headers()
            done.set()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"\n  review page: {url}")
    print("  decide each flagged event in the browser, then click 'Finish review'.")
    print("  (waiting -- Ctrl-C to abandon this session)")
    if open_browser:
        webbrowser.open(url)
    try:
        done.wait()
    finally:
        server.shutdown()
    return result


def load_decisions(path: str) -> dict[str, dict]:
    """Read a decisions file exported by the review page."""
    raw = json.loads(Path(path).read_text())
    entries = raw.get("decisions", raw) if isinstance(raw, dict) else raw
    return {d["id"]: d for d in entries if d.get("verdict")}


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sensor data review</title>
<style>
:root{
  color-scheme:light;
  --page:#f4f3f0; --surface:#fcfcfb; --ink:#0b0b0b; --ink-2:#52514e; --line:#dedcd6;
  --series:#2a78d6; --peer:#8a8983;
  --critical:#d03b3b; --critical-bg:#fbe9e9; --critical-ink:#8f1f1f;
  --warning-bg:#fdf1d3; --warning-ink:#6b4a00;
  --unclear-bg:#e9e7f7; --unclear-ink:#3b2f8a;
  --good:#0ca30c; --good-bg:#e4f5e4; --good-ink:#0b5c0b;
  --focus:#2a78d6;
}
@media (prefers-color-scheme:dark){:root{
  color-scheme:dark;
  --page:#111110; --surface:#1a1a19; --ink:#ffffff; --ink-2:#c3c2b7; --line:#34342f;
  --series:#3987e5; --peer:#8a8983;
  --critical:#e05a5a; --critical-bg:#3a1c1c; --critical-ink:#ffb3b3;
  --warning-bg:#3a2f12; --warning-ink:#ffd777;
  --unclear-bg:#26224a; --unclear-ink:#c9c2ff;
  --good:#3fbf3f; --good-bg:#173a17; --good-ink:#a6e8a6;
}}
*{box-sizing:border-box}
html{font-size:16px}
body{margin:0;background:var(--page);color:var(--ink);
  font:1rem/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
:focus-visible{outline:3px solid var(--focus);outline-offset:2px;border-radius:6px}

header{position:sticky;top:0;z-index:20;background:var(--surface);border-bottom:1px solid var(--line)}
.hwrap{max-width:960px;margin:0 auto;padding:12px 20px;display:flex;align-items:center;gap:16px;flex-wrap:wrap}
h1{font-size:1.05rem;font-weight:600;margin:0}
.sub{color:var(--ink-2);font-size:.9rem}
.spacer{flex:1}
.progress{display:flex;align-items:center;gap:10px;font-size:.9rem;color:var(--ink-2);font-variant-numeric:tabular-nums}
.bar{width:160px;height:6px;background:var(--line);border-radius:3px;overflow:hidden}
.bar>i{display:block;height:100%;width:0;background:var(--good);transition:width .25s}
button{font:inherit;font-size:.95rem;border:1.5px solid var(--line);background:var(--surface);color:var(--ink);
  border-radius:8px;padding:9px 14px;cursor:pointer;line-height:1.2}
button:hover{border-color:var(--ink-2)}
button:disabled{opacity:.45;cursor:not-allowed}
button.export{background:var(--series);border-color:var(--series);color:#fff;font-weight:600}
button.remove{background:var(--critical);border-color:var(--critical);color:#fff;font-weight:600;padding:12px 18px}
button.keep{background:var(--surface);border:2px solid var(--series);color:var(--series);font-weight:600;padding:12px 18px}
button.ghost{border-color:transparent;color:var(--ink-2)}
button.undo{border-color:transparent;color:var(--series);padding:4px 8px}
kbd{font:.75rem/1 ui-monospace,Menlo,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:2px 5px;color:var(--ink-2);margin-left:6px}

main{max-width:960px;margin:0 auto;padding:20px}
.intro{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 20px;margin-bottom:20px;font-size:.95rem}
.intro b{font-weight:600}
.intro .keys{color:var(--ink-2);margin-top:8px;font-size:.85rem}

.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin-bottom:18px;scroll-margin-top:90px}
.card.done{padding:14px 22px}
.head{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.num{color:var(--ink-2);font-size:.85rem;font-variant-numeric:tabular-nums}
.badge{display:inline-flex;align-items:center;gap:6px;font-size:.8rem;font-weight:600;padding:4px 10px;border-radius:999px;letter-spacing:.2px}
.badge.obvious{background:var(--critical-bg);color:var(--critical-ink)}
.badge.likely{background:var(--warning-bg);color:var(--warning-ink)}
.badge.unclear{background:var(--unclear-bg);color:var(--unclear-ink)}
.badge.doubtful{background:var(--good-bg);color:var(--good-ink)}
.where{font-weight:600;font-size:1.05rem}
.when{color:var(--ink-2);font-size:.9rem}
.line{margin:8px 0 14px;color:var(--ink-2);font-size:.95rem}

.plotwrap{position:relative;background:var(--page);border-radius:10px;padding:10px 10px 6px}
.legend{display:flex;gap:18px;font-size:.82rem;color:var(--ink-2);padding:2px 6px 8px;flex-wrap:wrap}
.legend span{display:inline-flex;align-items:center;gap:7px}
.sw{display:inline-block;width:18px;height:0;border-top:2.5px solid var(--series)}
.sw.peer{border-top:2px dashed var(--peer)}
.sw.flag{width:16px;height:12px;border:1.5px solid var(--critical);
  background:repeating-linear-gradient(135deg,transparent 0 3px,var(--critical) 3px 4px);opacity:.85}
svg.plot{display:block;width:100%;height:220px;overflow:visible}
.tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--surface);font-size:.78rem;
  padding:6px 9px;border-radius:6px;white-space:nowrap;transform:translate(-50%,-115%);display:none;z-index:5}
.tip b{font-weight:600}

h3{font-size:.8rem;font-weight:600;letter-spacing:.4px;text-transform:uppercase;color:var(--ink-2);margin:18px 0 6px}
ul.facts{margin:0;padding-left:20px;font-size:.95rem}
ul.facts li{margin:3px 0}
.note{font-size:.9rem;color:var(--ink-2);border-left:3px solid var(--line);padding:6px 12px;margin-top:8px}

.decide{margin-top:18px;padding-top:16px;border-top:1px solid var(--line)}
.q{font-weight:600;margin-bottom:10px}
.btns{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.consq{font-size:.82rem;color:var(--ink-2);margin-top:8px}
textarea{width:100%;margin-top:12px;padding:10px 12px;border:1.5px solid var(--line);border-radius:8px;
  background:var(--page);color:var(--ink);font:inherit;font-size:.95rem;resize:vertical;min-height:58px}
textarea.req{border-color:var(--critical)}
.reqmsg{display:none;color:var(--critical-ink);font-size:.85rem;margin-top:6px}
.reqmsg.show{display:block}

.receipt{display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:.95rem}
.receipt .v{font-weight:600}
.receipt .v.removed{color:var(--critical-ink)}
.receipt .v.kept{color:var(--series)}
.receipt .why{color:var(--ink-2)}
.empty{text-align:center;color:var(--ink-2);padding:60px 20px}
.sr{position:absolute;left:-9999px}
</style></head><body>

<header><div class="hwrap">
  <div><h1>Sensor data review</h1><div class="sub" id="summary"></div></div>
  <div class="spacer"></div>
  <div class="progress"><div class="bar"><i id="fill"></i></div><span id="prog"></span></div>
  <button class="export" id="export" title="Send your decisions back to the pipeline">Finish review</button>
</div></header>

<main>
  <div class="intro" id="intro"></div>
  <div id="cards"></div>
</main>

<div class="tip" id="tip"></div>

<script>
const EVENTS = __DATA__;
const SESSION = "__SESSION__";
const decisions = {};
let cursor = 0;

const ICON = {obvious:"&#9888;", likely:"&#9888;", unclear:"?", doubtful:"&#10003;"};

function fmtWhen(e){
  const s=e.start.slice(0,16).replace("T"," "), en=e.end.slice(0,16).replace("T"," ");
  return e.n_points>1 ? `${s} &rarr; ${en}` : s;
}
function esc(s){return String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));}

/* ---------- plot ---------- */
function plot(e){
  const s=e.series;
  if(!s.t||!s.t.length) return '<div class="sub" style="padding:30px;text-align:center">No surrounding data available to draw.</div>';
  const W=920,H=220,L=44,R=14,T=26,B=28;
  const all=[...s.v,...s.peers].filter(x=>x!==null);
  if(!all.length) return '<div class="sub" style="padding:30px;text-align:center">No finite values in this window.</div>';
  const sorted=[...all].sort((a,b)=>a-b);
  const q=p=>sorted[Math.min(sorted.length-1,Math.max(0,Math.floor(p*(sorted.length-1))))];
  let lo=q(0.02),hi=q(0.98);
  if(hi-lo<1e-9){lo=Math.min(...all);hi=Math.max(...all);}
  if(hi-lo<1e-9){hi=lo+1;}
  const pad=(hi-lo)*0.14; lo-=pad; hi+=pad;
  const clipped=all.filter(v=>v<lo||v>hi).length;
  const n=s.t.length;
  const X=i=>L+(i/(n-1||1))*(W-L-R);
  const cl=v=>Math.max(lo,Math.min(hi,v));
  const Y=v=>T+(1-(cl(v)-lo)/(hi-lo))*(H-T-B);

  const path=arr=>{let d="",pen=false;arr.forEach((v,i)=>{if(v===null){pen=false;return;}
    d+=(pen?"L":"M")+X(i).toFixed(1)+" "+Y(v).toFixed(1)+" ";pen=true;});return d;};

  // flagged runs -> hatched bands + red segment + label
  let bands="",segs="",labels="",i=0,runs=0;
  while(i<n){
    if(s.flagged[i]){let j=i;while(j<n&&s.flagged[j])j++;runs++;
      const x1=X(i),x2=X(Math.max(j-1,i)),w=Math.max(6,x2-x1);
      const bx=(x2-x1<6)?x1-3:x1;
      bands+=`<rect x="${bx.toFixed(1)}" y="${T}" width="${w.toFixed(1)}" height="${H-T-B}" fill="url(#hatch)" stroke="var(--critical)" stroke-width="1.2" rx="2"/>`;
      // red overlay on the sensor line inside the run
      let d="",pen=false;
      for(let k=i;k<j;k++){const v=s.v[k];if(v===null){pen=false;continue;}
        d+=(pen?"L":"M")+X(k).toFixed(1)+" "+Y(v).toFixed(1)+" ";pen=true;}
      segs+=`<path d="${d}" fill="none" stroke="var(--critical)" stroke-width="3" stroke-linecap="round"/>`;
      s.v.slice(i,j).forEach((v,k)=>{if(v!==null)segs+=`<circle cx="${X(i+k).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="3.5" fill="var(--critical)" stroke="var(--surface)" stroke-width="1.5"/>`;});
      if(runs===1){ // one label is enough; the legend covers the rest
        const cx=(x1+x2)/2;
        labels+=`<g transform="translate(${cx.toFixed(1)},${T-8})"><rect x="-38" y="-14" width="76" height="18" rx="9" fill="var(--critical)"/><text x="0" y="-1" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">&#9888; FLAGGED</text></g>`;
      }
      i=j;} else i++;
  }
  const clipMarks=s.v.map((v,k)=>{if(v===null||(v>=lo&&v<=hi))return"";
    const y=v>hi?T+2:H-B-2, dir=v>hi?1:-1;
    return `<path d="M${(X(k)-4).toFixed(1)} ${y+4*dir} L${X(k).toFixed(1)} ${y} L${(X(k)+4).toFixed(1)} ${y+4*dir}" fill="none" stroke="var(--critical)" stroke-width="1.6"/>`;}).join("");

  // recessive grid: 3 y ticks
  let grid="";[0,0.5,1].forEach(f=>{const y=T+f*(H-T-B),val=hi-f*(hi-lo);
    grid+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="var(--line)" stroke-width="1"/><text x="${L-6}" y="${y+4}" text-anchor="end" font-size="11" fill="var(--ink-2)">${val.toFixed(val<10?1:0)}</text>`;});

  return `<svg class="plot" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" data-n="${n}" role="img" aria-label="Sensor readings over time with the flagged period marked">
    <defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" fill="var(--critical)" opacity=".10"/><line x1="0" y1="0" x2="0" y2="7" stroke="var(--critical)" stroke-width="1.6" opacity=".55"/></pattern></defs>
    ${grid}${bands}
    <path d="${path(s.peers)}" fill="none" stroke="var(--peer)" stroke-width="2" stroke-dasharray="5 4"/>
    <path d="${path(s.v)}" fill="none" stroke="var(--series)" stroke-width="2"/>
    ${segs}${labels}${clipMarks}
    <text x="${L}" y="${H-8}" font-size="11" fill="var(--ink-2)">${esc(s.t[0])}</text>
    <text x="${W-R}" y="${H-8}" text-anchor="end" font-size="11" fill="var(--ink-2)">${esc(s.t[n-1])}</text>
    ${clipped?`<text x="${W-R}" y="${T-10}" text-anchor="end" font-size="11" fill="var(--ink-2)">${clipped} extreme value${clipped>1?"s":""} beyond the axis (arrows)</text>`:""}
    <line id="xh" x1="0" x2="0" y1="${T}" y2="${H-B}" stroke="var(--ink-2)" stroke-width="1" stroke-dasharray="2 3" style="display:none"/>
  </svg>`;
}

/* hover: nearest point, one tooltip for both series */
function attachHover(card,e){
  const svg=card.querySelector("svg.plot"); if(!svg) return;
  const tip=document.getElementById("tip"), xh=svg.querySelector("#xh"), s=e.series;
  const n=+svg.dataset.n, W=920,L=44,R=14;
  svg.addEventListener("mousemove",ev=>{
    const r=svg.getBoundingClientRect(); const px=(ev.clientX-r.left)/r.width*W;
    let i=Math.round((px-L)/(W-L-R)*(n-1)); i=Math.max(0,Math.min(n-1,i));
    const xs=L+(i/(n-1||1))*(W-L-R);
    xh.setAttribute("x1",xs); xh.setAttribute("x2",xs); xh.style.display="";
    const v=s.v[i], pv=s.peers[i];
    tip.innerHTML=`<b>${esc(s.t[i])}</b>${s.flagged[i]?' &middot; <b>flagged</b>':''}<br>this sensor: <b>${v===null?"no data":v}</b><br>network median: ${pv===null?"n/a":pv}`;
    tip.style.left=(r.left+window.scrollX+xs/W*r.width)+"px";
    tip.style.top=(ev.clientY+window.scrollY)+"px"; tip.style.display="block";
  });
  svg.addEventListener("mouseleave",()=>{tip.style.display="none"; xh.style.display="none";});
}

/* ---------- cards ---------- */
function card(e,idx){
  const d=decisions[e.id], c=e.certainty;
  if(d && d.verdict!=="skipped"){
    const removed=d.verdict==="confirmed";
    return `<article class="card done" id="c-${e.id}" data-idx="${idx}">
      <div class="receipt"><span class="num">${idx+1}</span>
        <span class="v ${removed?"removed":"kept"}">${removed?"&#10003; Readings removed":"&#8635; Readings kept as real"}</span>
        <span>${esc(e.sensor)} &middot; ${esc(e.variable_plain)}</span>
        ${d.reason?`<span class="why">&mdash; &ldquo;${esc(d.reason)}&rdquo;</span>`:""}
        <span class="spacer"></span><button class="undo" onclick="undo('${e.id}')">Undo</button></div></article>`;
  }
  return `<article class="card" id="c-${e.id}" data-idx="${idx}" aria-labelledby="t-${e.id}">
    <div class="head">
      <span class="num">${idx+1} of ${EVENTS.length}</span>
      <span class="badge ${c.level}" title="How sure the system is">${ICON[c.level]} ${esc(c.label)}</span>
      <span class="where" id="t-${e.id}">Sensor ${esc(e.sensor)} &middot; ${esc(e.variable_plain)}</span>
      <span class="when">${esc(e.detector_plain)} &middot; ${e.n_points} reading${e.n_points>1?"s":""} &middot; ${fmtWhen(e)}</span>
    </div>
    <p class="line">${esc(c.line)}</p>

    <div class="plotwrap">
      <div class="legend">
        <span><i class="sw"></i>this sensor</span>
        <span><i class="sw peer"></i>rest of the network (median)</span>
        <span><i class="sw flag"></i>flagged period${e.series.n_runs>1?` (${e.series.n_runs} occurrences)`:""}</span>
      </div>
      ${plot(e)}
    </div>

    <h3>What the system saw</h3>
    <ul class="facts">${(e.facts||[]).map(f=>`<li>${esc(f)}</li>`).join("")||"<li>No additional detail.</li>"}</ul>
    ${e.explanation?`<div class="note"><b>Assistant's note:</b> ${esc(e.explanation)}</div>`:""}

    <div class="decide">
      <div class="q">Are these readings a sensor fault, or real air quality?</div>
      <div class="btns">
        <button class="remove" onclick="decide('${e.id}','confirmed')">Sensor fault &mdash; remove them<kbd>R</kbd></button>
        <button class="keep" onclick="decide('${e.id}','rejected')">Real data &mdash; keep them<kbd>K</kbd></button>
        <button class="ghost" onclick="decide('${e.id}','skipped')">Skip for now<kbd>S</kbd></button>
      </div>
      <div class="consq"><b>Remove</b> deletes the flagged readings and fills the gap from surrounding data. <b>Keep</b> restores them exactly as recorded and teaches the system not to flag this pattern again.</div>
      <label class="sr" for="why-${e.id}">Reason</label>
      <textarea id="why-${e.id}" placeholder="Why? One line is enough. Your reason is saved for audit and becomes a rule the system can apply next time (e.g. 'fireworks every 4 July', 'sensor was being serviced', 'known noisy unit')."></textarea>
      <div class="reqmsg" id="req-${e.id}">Please give a reason when keeping readings the system flagged &mdash; it overrides the detector and needs to be on record.</div>
    </div>
  </article>`;
}

function render(){
  const total=EVENTS.length, done=Object.values(decisions).filter(d=>d.verdict!=="skipped").length;
  const obvious=EVENTS.filter(e=>e.certainty.level==="obvious").length;
  document.getElementById("summary").textContent=`Session ${SESSION}`;
  document.getElementById("intro").innerHTML=
    `<b>${total} flagged item${total!==1?"s":""} need your review.</b> ${obvious?`${obvious} ${obvious===1?"is":"are"} an obvious error shown for audit; the rest need your judgement. `:""}
     For each one: look at the plot, read what the system saw, then decide whether the readings are a <b>sensor fault</b> or <b>real air quality</b>.
     <div class="keys">Keyboard: <kbd>R</kbd> remove &nbsp;<kbd>K</kbd> keep &nbsp;<kbd>S</kbd> skip &nbsp;<kbd>N</kbd> next &nbsp;<kbd>P</kbd> previous</div>`;
  document.getElementById("cards").innerHTML = total ? EVENTS.map(card).join("") : '<div class="empty">Nothing needs review &mdash; every flag was resolved automatically from prior decisions.</div>';
  document.getElementById("prog").textContent=`${done} of ${total} decided`;
  document.getElementById("fill").style.width=(total?done/total*100:0)+"%";
  EVENTS.forEach(e=>{const el=document.getElementById("c-"+e.id); if(el&&!el.classList.contains("done")) attachHover(el,e);});
}

function decide(id,verdict){
  const box=document.getElementById("why-"+id), reason=box?box.value.trim():"";
  if(verdict==="rejected" && !reason){ // keeping overrides the detector: reason required
    box.classList.add("req"); document.getElementById("req-"+id).classList.add("show"); box.focus(); return;
  }
  decisions[id]={id,verdict,reason,decided_at:new Date().toISOString()};
  const idx=EVENTS.findIndex(e=>e.id===id);
  render();
  goTo(nextOpen(idx+1));
}
function undo(id){ delete decisions[id]; render(); goTo(EVENTS.findIndex(e=>e.id===id)); }
function nextOpen(from){ for(let i=from;i<EVENTS.length;i++){const d=decisions[EVENTS[i].id]; if(!d||d.verdict==="skipped") return i;} return Math.min(from,EVENTS.length-1); }
function goTo(i){ if(i<0||i>=EVENTS.length) return; cursor=i;
  const el=document.getElementById("c-"+EVENTS[i].id); if(el) el.scrollIntoView({behavior:"smooth",block:"start"}); }

document.addEventListener("keydown",ev=>{
  if(ev.target.tagName==="TEXTAREA"||ev.metaKey||ev.ctrlKey) return;
  const e=EVENTS[cursor]; if(!e) return;
  const k=ev.key.toLowerCase();
  if(k==="r"){decide(e.id,"confirmed");}
  else if(k==="k"){decide(e.id,"rejected");}
  else if(k==="s"){decide(e.id,"skipped");}
  else if(k==="n"){goTo(Math.min(EVENTS.length-1,cursor+1));}
  else if(k==="p"){goTo(Math.max(0,cursor-1));}
});
// keep cursor in sync with what's on screen
const io=new IntersectionObserver(es=>{es.forEach(x=>{if(x.isIntersecting)cursor=+x.target.dataset.idx;});},{rootMargin:"-40% 0px -55% 0px"});
new MutationObserver(()=>document.querySelectorAll(".card").forEach(c=>io.observe(c))).observe(document.getElementById("cards"),{childList:true});

document.getElementById("export").onclick=async()=>{
  const out={session_id:SESSION,reviewed_at:new Date().toISOString(),reviewer:"expert(web)",
    decisions:Object.values(decisions).filter(d=>d.verdict!=="skipped")};
  const body=JSON.stringify(out,null,2);
  if(location.protocol==="http:"){
    // Served by the pipeline itself: hand the decisions straight back to it.
    const btn=document.getElementById("export"); btn.disabled=true; btn.textContent="Sending…";
    try{
      const r=await fetch("/decisions",{method:"POST",headers:{"Content-Type":"application/json"},body});
      if(!r.ok) throw new Error(r.status);
      btn.textContent="Done — back to the terminal";
      document.getElementById("intro").innerHTML=
        "<strong>Thanks.</strong> Your "+out.decisions.length+" decisions were handed to the pipeline. "+
        "It is now applying them, recording them, and distilling what you taught it. You can close this tab.";
      window.scrollTo({top:0,behavior:"smooth"});
    }catch(err){ btn.disabled=false; btn.textContent="Retry send"; alert("Could not reach the pipeline ("+err+"). Is the terminal still running?"); }
    return;
  }
  const blob=new Blob([body],{type:"application/json"});
  const a=document.createElement("a"); a.href=URL.createObjectURL(blob); a.download="decisions.json"; a.click();
};
render();
</script></body></html>
"""
