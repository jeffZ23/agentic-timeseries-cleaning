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

    step = max(1, len(subject) // MAX_POINTS)
    sl = slice(None, None, step)

    def clean_list(arr):
        return [None if (x is None or not np.isfinite(x)) else round(float(x), 2) for x in arr]

    return {
        "t": [str(pd.Timestamp(x))[:16] for x in ts[sl]],
        "v": clean_list(subject[col].to_numpy()[sl]),
        "peers": clean_list(peers.to_numpy()[sl]),
        "flagged": [bool(x) for x in flagged[sl]],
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
  --bg:#f7f7f5; --card:#fff; --ink:#1c1c1a; --muted:#63635e; --line:#e2e2dc;
  --definite:#a32d2d; --definite-bg:#fceaea;
  --dubious:#9a6410; --dubious-bg:#fbf0dc;
  --ok:#1d6f4f; --peer:#9a9a94; --accent:#2f5fa8;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#17171a; --card:#202024; --ink:#ececea; --muted:#a0a09a; --line:#33333a;
  --definite:#f09595; --definite-bg:#3a1f1f; --dubious:#f0c070; --dubious-bg:#3a2e18;
  --ok:#7ecfa8; --peer:#6a6a66; --accent:#8fb6ef;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:10;background:var(--card);
  border-bottom:1px solid var(--line);padding:14px 22px;
  display:flex;align-items:center;gap:18px;flex-wrap:wrap}
h1{font-size:17px;font-weight:600;margin:0}
.spacer{flex:1}
.progress{font-variant-numeric:tabular-nums;color:var(--muted);font-size:13px}
.bar{height:5px;background:var(--line);border-radius:3px;width:180px;overflow:hidden}
.bar>div{height:100%;background:var(--ok);width:0;transition:width .25s}
button{font:inherit;border:1px solid var(--line);background:var(--card);
  color:var(--ink);border-radius:7px;padding:7px 13px;cursor:pointer}
button:hover{border-color:var(--muted)}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
button.danger{background:var(--definite);border-color:var(--definite);color:#fff}
button.ghost{background:transparent}
main{max-width:1000px;margin:0 auto;padding:22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
  padding:20px;margin-bottom:18px}
.card.done{opacity:.5}
.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.badge{font-size:12px;font-weight:600;padding:3px 9px;border-radius:20px;
  text-transform:uppercase;letter-spacing:.4px}
.badge.definite{background:var(--definite-bg);color:var(--definite)}
.badge.dubious{background:var(--dubious-bg);color:var(--dubious)}
.title{font-weight:600;font-size:15px}
.meta{color:var(--muted);font-size:13px}
.conf{display:flex;align-items:center;gap:9px;margin:14px 0 4px}
.conf .track{flex:1;height:7px;border-radius:4px;background:var(--line);
  position:relative;overflow:hidden;max-width:340px}
.conf .fill{height:100%;border-radius:4px}
.conf .label{font-size:12px;color:var(--muted);min-width:190px}
.explain{margin:12px 0;padding:11px 13px;border-left:3px solid var(--accent);
  background:var(--bg);border-radius:0 7px 7px 0;font-size:14px}
table{border-collapse:collapse;font-size:13px;margin-top:10px;width:100%}
td{padding:3px 10px 3px 0;color:var(--muted);vertical-align:top}
td.k{white-space:nowrap;width:210px}
td.v{color:var(--ink);font-variant-numeric:tabular-nums}
svg{display:block;width:100%;height:190px;margin:14px 0 4px;
  background:var(--bg);border-radius:8px}
.legend{display:flex;gap:16px;font-size:12px;color:var(--muted);margin-bottom:6px}
.swatch{display:inline-block;width:16px;height:3px;vertical-align:middle;margin-right:5px}
.actions{display:flex;gap:9px;margin-top:15px;flex-wrap:wrap;align-items:center}
textarea{width:100%;margin-top:11px;padding:9px 11px;border:1px solid var(--line);
  border-radius:7px;background:var(--bg);color:var(--ink);font:inherit;
  font-size:14px;resize:vertical;min-height:52px}
.verdictTag{font-size:13px;font-weight:600}
.verdictTag.c{color:var(--ok)} .verdictTag.r{color:var(--definite)}
.hint{font-size:12px;color:var(--muted);margin-top:7px}
.empty{text-align:center;color:var(--muted);padding:50px}
</style></head><body>
<header>
  <h1>Anomaly review</h1>
  <span class="badge dubious" id="sess"></span>
  <div class="spacer"></div>
  <div class="bar"><div id="barfill"></div></div>
  <span class="progress" id="prog"></span>
  <button class="primary" id="export">Export decisions</button>
</header>
<main id="app"></main>
<script>
const EVENTS = __DATA__;
const SESSION = "__SESSION__";
const decisions = {};

function confColor(c, verdict){
  return verdict === 'definite' ? 'var(--definite)' : 'var(--dubious)';
}
function confLabel(c, verdict){
  if (verdict === 'definite') return 'obvious error — clear fault';
  if (c >= 0.65) return 'probably an error — worth a look';
  if (c >= 0.4)  return 'genuinely unclear — needs your judgement';
  return 'probably real data — likely a false alarm';
}

function plot(s){
  if(!s.t || !s.t.length) return '<div class="meta">no series context available</div>';
  const W=920,H=190,P=26;
  const all=[...s.v,...s.peers].filter(x=>x!==null);
  if(!all.length) return '<div class="meta">no finite values in window</div>';

  // Robust y-range. A single 9999 spike would otherwise set the scale and
  // squash every other point onto a flat line -- which hides exactly the shape
  // the expert is being asked to judge. Scale to the bulk of the data and clamp
  // extremes to the edge, marking them so nothing is silently hidden.
  const sorted=[...all].sort((a,b)=>a-b);
  const q=p=>sorted[Math.min(sorted.length-1,Math.max(0,Math.floor(p*(sorted.length-1))))];
  let lo=q(0.02), hi=q(0.98);
  if(hi-lo<1e-9){lo=Math.min(...all); hi=Math.max(...all);}
  if(hi-lo<1e-9){hi=lo+1;}
  const pad=(hi-lo)*0.12; lo-=pad; hi+=pad;
  const nClipped=all.filter(v=>v<lo||v>hi).length;

  const n=s.t.length;
  const X=i=>P+(i/(n-1||1))*(W-2*P);
  const clamp=v=>Math.max(lo,Math.min(hi,v));
  const Y=v=>H-P-((clamp(v)-lo)/(hi-lo))*(H-2*P);

  const path=(arr)=>{let d='',pen=false;
    arr.forEach((v,i)=>{ if(v===null){pen=false;return;}
      d += (pen?'L':'M')+X(i).toFixed(1)+' '+Y(v).toFixed(1)+' '; pen=true;});
    return d;};

  // Mark values pushed outside the view so a clipped extreme stays visible.
  const clipMarks=s.v.map((v,i)=>{
    if(v===null||(v>=lo&&v<=hi)) return '';
    const y=v>hi?P+3:H-P-3;
    return `<path d="M${(X(i)-4).toFixed(1)} ${y+(v>hi?4:-4)} L${X(i).toFixed(1)} ${y} L${(X(i)+4).toFixed(1)} ${y+(v>hi?4:-4)}" fill="none" stroke="var(--definite)" stroke-width="1.6"/>`;
  }).join('');

  // Shade each flagged run so recurring events show every occurrence.
  let bands='',i=0;
  while(i<n){
    if(s.flagged[i]){let j=i; while(j<n&&s.flagged[j])j++;
      const x1=X(i), x2=X(Math.max(j-1,i));
      bands+=`<rect x="${x1.toFixed(1)}" y="${P}" width="${Math.max(2,x2-x1).toFixed(1)}" height="${H-2*P}" fill="var(--definite)" opacity="0.15"/>`;
      i=j;} else i++;
  }
  const pts=s.v.map((v,i)=>v!==null&&s.flagged[i]
      ?`<circle cx="${X(i).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="2.6" fill="var(--definite)"/>`:'').join('');
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    ${bands}
    <path d="${path(s.peers)}" fill="none" stroke="var(--peer)" stroke-width="1.2" stroke-dasharray="4 3"/>
    <path d="${path(s.v)}" fill="none" stroke="var(--accent)" stroke-width="1.6"/>
    ${pts}
    ${clipMarks}
    <text x="${P}" y="14" font-size="11" fill="var(--muted)">${lo.toFixed(1)}–${hi.toFixed(1)}${nClipped?`  (${nClipped} value${nClipped>1?'s':''} beyond axis, shown as arrows)`:''}</text>
    <text x="${P}" y="${H-6}" font-size="11" fill="var(--muted)">${s.t[0]}</text>
    <text x="${W-P}" y="${H-6}" font-size="11" fill="var(--muted)" text-anchor="end">${s.t[n-1]}</text>
  </svg>`;
}

function evidenceRows(ev){
  const nice={n_points:'points flagged',duration_hours:'duration (hours)',
    observed_min:'lowest value',observed_max:'highest value',observed_mean:'mean value',
    local_median:'normal level here',robust_z:'deviation from normal (robust z)',
    robust_z_max:'largest deviation (robust z)',
    network_elevated_fraction:'fraction of network also elevated',
    n_occurrences:'separate occurrences',recurring:'recurring pattern',span:'span'};
  return Object.entries(ev).map(([k,v])=>
    `<tr><td class="k">${nice[k]||k}</td><td class="v">${v}</td></tr>`).join('');
}

function card(e,idx){
  const d=decisions[e.id];
  const pct=Math.round((e.confidence||0)*100);
  return `<div class="card ${d?'done':''}" id="card-${e.id}">
    <div class="row">
      <span class="badge ${e.verdict}">${e.verdict==='definite'?'obvious error':'could be wrong'}</span>
      <span class="title">${e.sensor} · ${e.variable}</span>
      <span class="meta">${e.detector} · ${e.n_points} points · ${e.start.slice(0,16)}${e.n_points>1?' → '+e.end.slice(0,16):''}</span>
      <div class="spacer"></div>
      ${d?`<span class="verdictTag ${d.verdict==='confirmed'?'c':'r'}">${d.verdict==='confirmed'?'✓ confirmed anomaly':'✕ rejected — real data'}</span>`:''}
    </div>
    <div class="conf">
      <span class="label">${confLabel(e.confidence,e.verdict)}</span>
      <span class="track"><span class="fill" style="width:${pct}%;background:${confColor(e.confidence,e.verdict)}"></span></span>
      <span class="meta">${pct}% sure it is a fault</span>
    </div>
    ${e.explanation?`<div class="explain">${e.explanation}${e.action?` <em>Proposed: ${e.action}.</em>`:''}</div>`:''}
    <div class="legend">
      <span><span class="swatch" style="background:var(--accent)"></span>this sensor</span>
      <span><span class="swatch" style="background:var(--peer)"></span>rest of network (median)</span>
      <span><span class="swatch" style="background:var(--definite);opacity:.35"></span>flagged region</span>
    </div>
    ${plot(e.series)}
    <table>${evidenceRows(e.evidence)}</table>
    <textarea id="why-${e.id}" placeholder="Why? Your domain knowledge here becomes a reusable rule — e.g. 'city fireworks every July 4', 'sensor serviced that week'.">${d?d.reason:''}</textarea>
    <div class="actions">
      <button class="danger" onclick="decide('${e.id}','confirmed')">Confirm anomaly</button>
      <button class="primary" onclick="decide('${e.id}','rejected')">Reject — this is real data</button>
      <button class="ghost" onclick="decide('${e.id}','skipped')">Skip</button>
      <span class="hint">Confirming removes and repairs it. Rejecting restores the original readings.</span>
    </div>
  </div>`;
}

function render(){
  document.getElementById('sess').textContent = SESSION;
  const app=document.getElementById('app');
  app.innerHTML = EVENTS.length ? EVENTS.map(card).join('')
    : '<div class="empty">No events queued for review.</div>';
  const done=Object.keys(decisions).length;
  document.getElementById('prog').textContent=`${done} of ${EVENTS.length} reviewed`;
  document.getElementById('barfill').style.width=
    (EVENTS.length? (done/EVENTS.length*100):0)+'%';
}

function decide(id,verdict){
  const box=document.getElementById('why-'+id);
  decisions[id]={id,verdict,reason:box?box.value.trim():''};
  render();
  const el=document.getElementById('card-'+id);
  if(el){const next=el.nextElementSibling; (next||el).scrollIntoView({behavior:'smooth',block:'center'});}
}

document.getElementById('export').onclick=()=>{
  const out={session_id:SESSION,reviewed_at:new Date().toISOString(),
    reviewer:'expert(web)',decisions:Object.values(decisions)};
  const blob=new Blob([JSON.stringify(out,null,2)],{type:'application/json'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob); a.download='decisions.json'; a.click();
};
render();
</script></body></html>
"""
