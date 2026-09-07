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
                "evidence": e.evidence,
                "series": _series_payload(session, e),
            }
        )

    html = _TEMPLATE.replace("__DATA__", json.dumps(payload)).replace(
        "__SESSION__", session_id or "review"
    )
    path = Path(out_path)
    path.write_text(html)
    return str(path)


def load_decisions(path: str) -> dict[str, dict]:
    """Read a decisions file exported by the review page."""
    raw = json.loads(Path(path).read_text())
    entries = raw.get("decisions", raw) if isinstance(raw, dict) else raw
    return {d["id"]: d for d in entries if d.get("verdict")}


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anomaly review</title>
<style>
:root{
  --bg:#f7f7f5; --card:#fff; --ink:#1c1c1a; --muted:#6b6b66; --line:#e4e4de;
  --bad:#c0392b; --bad-bg:#fbeae7; --maybe:#9a6410; --maybe-bg:#fbf1dd;
  --ok:#1d6f4f; --peer:#b8b8b2; --normal:#4a72a8;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#161619; --card:#1f1f23; --ink:#ececea; --muted:#9c9c96; --line:#32323a;
  --bad:#f08074; --bad-bg:#3a1e1a; --maybe:#eab963; --maybe-bg:#382c16;
  --ok:#7ecfa8; --peer:#5c5c58; --normal:#8fb6ef;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:9;background:var(--card);
  border-bottom:1px solid var(--line);padding:12px 20px;
  display:flex;align-items:center;gap:14px}
h1{font-size:16px;font-weight:600;margin:0}
.spacer{flex:1}
.count{color:var(--muted);font-size:13px;font-variant-numeric:tabular-nums}
button{font:inherit;font-size:14px;border:1px solid var(--line);background:var(--card);
  color:var(--ink);border-radius:6px;padding:6px 12px;cursor:pointer}
button:hover{border-color:var(--muted)}
button.bad{background:var(--bad);border-color:var(--bad);color:#fff}
button.good{background:var(--ok);border-color:var(--ok);color:#fff}
main{max-width:860px;margin:0 auto;padding:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
  padding:16px 18px;margin-bottom:14px}
.card.done{opacity:.45}
.top{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:2px}
.tag{font-size:11px;font-weight:700;padding:2px 8px;border-radius:4px;letter-spacing:.3px}
.tag.definite{background:var(--bad-bg);color:var(--bad)}
.tag.dubious{background:var(--maybe-bg);color:var(--maybe)}
.who{font-weight:600}
.when{color:var(--muted);font-size:13px}
.facts{color:var(--muted);font-size:13px;margin:8px 0 0}
.facts b{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
.says{font-size:14px;margin:9px 0 0;color:var(--ink)}
svg{display:block;width:100%;height:160px;margin:10px 0 2px}
.acts{display:flex;gap:8px;margin-top:12px;align-items:center}
textarea{width:100%;margin-top:10px;padding:8px 10px;border:1px solid var(--line);
  border-radius:6px;background:var(--bg);color:var(--ink);font:inherit;font-size:14px;
  resize:vertical;min-height:38px}
.done-tag{font-size:13px;font-weight:600}
.done-tag.c{color:var(--bad)} .done-tag.r{color:var(--ok)}
.empty{text-align:center;color:var(--muted);padding:48px}
</style></head><body>
<header>
  <h1>Anomaly review</h1>
  <div class="spacer"></div>
  <span class="count" id="prog"></span>
  <button class="good" id="export">Export decisions</button>
</header>
<main id="app"></main>
<script>
const EVENTS = __DATA__;
const SESSION = "__SESSION__";
const decisions = {};

// One line of the facts that actually decide the call, in plain words.
function facts(e){
  const v=e.evidence, out=[];
  if(v.observed_max!==undefined && v.local_median!==undefined)
    out.push(`reaches <b>${v.observed_max}</b> where normal is <b>${v.local_median}</b>`);
  else if(v.observed_mean!==undefined)
    out.push(`value <b>${v.observed_mean}</b>`);
  if(v.network_elevated_fraction!==undefined)
    out.push(`<b>${Math.round(v.network_elevated_fraction*100)}%</b> of the network moved too`);
  if(v.n_occurrences) out.push(`<b>${v.n_occurrences}</b> separate occurrences`);
  else out.push(`<b>${e.n_points}</b> point${e.n_points>1?'s':''}`);
  return out.join(' · ');
}

function plot(s){
  if(!s.t||!s.t.length) return '';
  const W=820,H=160,P=22;
  const all=[...s.v,...s.peers].filter(x=>x!==null);
  if(!all.length) return '';
  // Robust range: one 9999 spike must not flatten everything else.
  const srt=[...all].sort((a,b)=>a-b);
  const q=p=>srt[Math.min(srt.length-1,Math.max(0,Math.floor(p*(srt.length-1))))];
  let lo=q(0.02), hi=q(0.98);
  if(hi-lo<1e-9){lo=Math.min(...all);hi=Math.max(...all);}
  if(hi-lo<1e-9){hi=lo+1;}
  const pad=(hi-lo)*0.14; lo-=pad; hi+=pad;
  const n=s.t.length;
  const X=i=>P+(i/(n-1||1))*(W-2*P);
  const Y=v=>H-P-((Math.max(lo,Math.min(hi,v))-lo)/(hi-lo))*(H-2*P);

  // Bands behind each flagged run, so every occurrence is visible.
  let bands='',runs=[],i=0;
  while(i<n){
    if(s.flagged[i]){let j=i;while(j<n&&s.flagged[j])j++;runs.push([i,j-1]);i=j;}else i++;
  }
  runs.forEach(([a,b])=>{
    const x1=X(a),x2=X(b);
    bands+=`<rect x="${(x1-1.5).toFixed(1)}" y="${P-6}" width="${Math.max(3,x2-x1+3).toFixed(1)}" height="${H-2*P+12}" fill="var(--bad)" opacity="0.13"/>`;
  });

  // Full series muted, then the flagged stretches redrawn bold red on top --
  // the anomaly is the thing the eye should land on first.
  const seg=(from,to,arr)=>{let d='',pen=false;
    for(let k=from;k<=to;k++){const v=arr[k];
      if(v===null||v===undefined){pen=false;continue;}
      d+=(pen?'L':'M')+X(k).toFixed(1)+' '+Y(v).toFixed(1)+' ';pen=true;}
    return d;};

  let redPaths='';
  runs.forEach(([a,b])=>{
    const from=Math.max(0,a-1), to=Math.min(n-1,b+1);
    redPaths+=`<path d="${seg(from,to,s.v)}" fill="none" stroke="var(--bad)" stroke-width="2.6" stroke-linecap="round"/>`;
    if(b-a<2){ const v=s.v[a]; if(v!==null&&v!==undefined)
      redPaths+=`<circle cx="${X(a).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="3.4" fill="var(--bad)"/>`;}
  });

  // Label the first flagged run so the marking is explicit, not just colour.
  let label='';
  if(runs.length){
    const [a,b]=runs[0], mid=(X(a)+X(b))/2;
    const nr = s.n_runs || runs.length;
    const txt = nr>1 ? `flagged (${nr} places)` : 'flagged';
    // Clamp by the label's own half-width, or it runs off the left edge and
    // renders as "agged (54 places)".
    const half = txt.length*3.2 + 6;
    const lx = Math.min(W-P-half, Math.max(P+half, mid));
    label=`<text x="${lx.toFixed(1)}" y="${P-9}" font-size="11" font-weight="600" fill="var(--bad)" text-anchor="middle">${txt}</text>`;
  }
  const clipped=all.filter(v=>v<lo||v>hi).length;

  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    ${bands}
    <path d="${seg(0,n-1,s.peers)}" fill="none" stroke="var(--peer)" stroke-width="1.1" stroke-dasharray="3 3"/>
    <path d="${seg(0,n-1,s.v)}" fill="none" stroke="var(--normal)" stroke-width="1.3" opacity="0.85"/>
    ${redPaths}${label}
    <text x="${P}" y="${H-5}" font-size="10.5" fill="var(--muted)">${s.t[0]}</text>
    <text x="${W-P}" y="${H-5}" font-size="10.5" fill="var(--muted)" text-anchor="end">${s.t[n-1]}</text>
    <text x="${W-P}" y="12" font-size="10.5" fill="var(--muted)" text-anchor="end">red = flagged · blue = this sensor · grey = network${clipped?` · ${clipped} off-scale`:''}</text>
  </svg>`;
}

function card(e){
  const d=decisions[e.id];
  const label = e.verdict==='definite' ? 'CLEAR ERROR' : 'COULD BE WRONG';
  return `<div class="card ${d?'done':''}" id="card-${e.id}">
    <div class="top">
      <span class="tag ${e.verdict}">${label}</span>
      <span class="who">${e.sensor} · ${e.variable}</span>
      <span class="when">${e.detector} · ${e.start.slice(0,10)}${e.n_points>1?' → '+e.end.slice(0,10):''}</span>
      <div class="spacer"></div>
      ${d?`<span class="done-tag ${d.verdict==='confirmed'?'c':'r'}">${d.verdict==='confirmed'?'✓ anomaly':d.verdict==='rejected'?'✓ real data':'skipped'}</span>`:''}
    </div>
    ${plot(e.series)}
    <p class="facts">${facts(e)}</p>
    ${e.explanation?`<p class="says">${e.explanation}</p>`:''}
    <textarea id="why-${e.id}" placeholder="Why? (becomes a reusable rule)">${d?d.reason:''}</textarea>
    <div class="acts">
      <button class="bad" onclick="decide('${e.id}','confirmed')">Anomaly — remove it</button>
      <button class="good" onclick="decide('${e.id}','rejected')">Real data — keep it</button>
      <button onclick="decide('${e.id}','skipped')">Skip</button>
    </div>
  </div>`;
}

function render(){
  const app=document.getElementById('app');
  app.innerHTML = EVENTS.length ? EVENTS.map(card).join('')
    : '<div class="empty">No events queued for review.</div>';
  document.getElementById('prog').textContent =
    `${Object.keys(decisions).length} of ${EVENTS.length} reviewed`;
}

function decide(id,verdict){
  const box=document.getElementById('why-'+id);
  decisions[id]={id,verdict,reason:box?box.value.trim():''};
  render();
  const el=document.getElementById('card-'+id);
  if(el){const nx=el.nextElementSibling;(nx||el).scrollIntoView({behavior:'smooth',block:'center'});}
}

document.getElementById('export').onclick=()=>{
  const out={session_id:SESSION,reviewed_at:new Date().toISOString(),
    reviewer:'expert(web)',decisions:Object.values(decisions)};
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));
  a.download='decisions.json'; a.click();
};
render();
</script></body></html>
"""
