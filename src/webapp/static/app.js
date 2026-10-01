/* Gauge data review — client.
   Plain ES modules-free JS so it runs from file:// or the local server with no
   build step. Written for clarity over cleverness: an agency IT reviewer
   should be able to read this file top to bottom. */

const $  = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const api = async (p, opts) => (await fetch(p, opts)).json();
const post = (p, body) => api(p, {
  method: 'POST', headers: {'Content-Type': 'application/json'},
  body: JSON.stringify(body || {})
});
const fmt = (n, d = 1) =>
  n === null || n === undefined ? '—'
  : Math.abs(n) >= 1000 ? n.toLocaleString(undefined, {maximumFractionDigits: 0})
  : Number(n).toFixed(d).replace(/\.0+$/, '');
const pct = n => n === null || n === undefined ? '—' : (n * 100).toFixed(1) + '%';

const UNITS = {
  discharge: 'ft³/s', gage_height: 'ft', water_temp: '°C', turbidity: 'FNU',
  dissolved_oxygen: 'mg/L', spec_conductance: 'µS/cm', ph: ''
};
const LABEL = {
  discharge: 'River flow', gage_height: 'Water level', water_temp: 'Water temperature',
  turbidity: 'Turbidity (cloudiness)', dissolved_oxygen: 'Dissolved oxygen',
  spec_conductance: 'Conductivity', ph: 'pH', stage: 'Water level'
};
// Plain-language names for each check. The interface never shows the internal
// detector name to an analyst.
const CHECK = {
  spike:        'Sudden jump',
  flatline:     'Sensor stuck on one value',
  sentinel:     'Error code instead of a reading',
  impossible:   'Physically impossible value',
  drift:        'Gauge drifting from its neighbours'
};
const niceVar = v => LABEL[v] || v;
const unit = v => UNITS[v] || '';

/* Units and the running version come from the server, so the same page works
   for every river and both versions. */
function applyStatus(s) {
  if (s.units) Object.assign(UNITS, s.units);
  const v = s.version;
  if (v) {
    const chip = $('#version-chip');
    chip.textContent = v.label;
    chip.classList.toggle('llm', !!v.llm);
  }
}

/* ---------- navigation ---------- */
let current = 'overview';
function show(view) {
  current = view;
  $$('.view').forEach(s => s.classList.toggle('active', s.id === 'view-' + view));
  $$('nav.steps button').forEach(b =>
    b.setAttribute('aria-current', String(b.dataset.view === view)));
  if (view === 'overview') loadOverview();
  if (view === 'review')   loadQueue();
  if (view === 'memory')   loadMemory();
}
$$('nav.steps button').forEach(b => b.onclick = () => show(b.dataset.view));

/* ---------- 1. overview ---------- */
async function loadOverview() {
  const d = await api('/api/overview');
  if (!d.loaded) {
    $('#ov-source').innerHTML =
      `<span class="notice err">${d.error || 'No dataset found.'}</span>`;
    return;
  }
  $('#dataset-chip').textContent = d.river || 'dataset';
  $('#ov-source').textContent =
    `${d.source}${d.river ? ' — ' + d.river : ''}. ` +
    `${d.period[0]} to ${d.period[1]}.` +
    (d.ground_truth ? '' : ' These are real observations, so there is no answer key — your judgement is the reference.');

  const totalMissing = d.variables.reduce((a, v) => a + v.missing * v.n, 0) /
                       Math.max(1, d.variables.reduce((a, v) => a + v.n, 0));
  $('#ov-tiles').innerHTML = [
    tile('Readings', d.n_rows.toLocaleString()),
    tile('Stations', d.gauges.length),
    tile('Measurements', d.variables.length),
    tile('Missing readings', pct(totalMissing), 'gaps in the record')
  ].join('');

  $('#ov-gauges tbody').innerHTML = d.gauges.map(g => `
    <tr><td><strong>${g.name}</strong><div class="small muted">${g.sensor_id}</div></td>
    <td>${g.position || '—'}</td>
    <td class="small">${g.variables.map(niceVar).join(', ')}</td>
    <td class="num">${pct(g.coverage)}</td></tr>`).join('');

  $('#ov-vars tbody').innerHTML = d.variables.map(v => `
    <tr><td>${niceVar(v.variable)} <span class="muted small">${unit(v.variable)}</span></td>
    <td class="num">${v.n.toLocaleString()}</td><td class="num">${pct(v.missing)}</td>
    <td class="num">${fmt(v.min, 2)}</td><td class="num">${fmt(v.max, 2)}</td></tr>`).join('');
}
const tile = (label, value, sub) =>
  `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div>` +
  (sub ? `<div class="sub">${sub}</div>` : '') + `</div>`;

/* ---------- 2. run ---------- */
$('#btn-run').onclick = async () => {
  $('#btn-run').disabled = true;
  $('#run-error').innerHTML = '';
  await post('/api/run', {});
  poll();
};

async function poll() {
  const s = await api('/api/status');
  applyStatus(s);
  $('#run-status').textContent = s.message || s.status;
  $('#dataset-chip').textContent = s.dataset;

  renderStages(s);
  if (s.status === 'error') {
    $('#run-error').innerHTML = `<div class="notice err">${s.error}</div>`;
    $('#btn-run').disabled = false;
    return;
  }
  if (s.status === 'ready') {
    $('#btn-run').disabled = false;
    $('#btn-run').textContent = 'Run the checks again';
    showFindings(s);
    markDone();
    return;
  }
  setTimeout(poll, 700);
}

/* Rendered both while running and on reload, so revisiting the page after a
   completed run still shows what each check actually did. */
function renderStages(s) {
  if (!s.stages?.length) return;
  $('#stage-panel').style.display = '';
  $('#stages').innerHTML = s.stages.map(st => `
    <div class="stage"><div class="mark">\u2713</div>
    <div><div>${st.label}</div>
    <div class="detail">${describeStage(st)}</div></div></div>`).join('');
}

function describeStage(st) {
  const x = st.summary || {};
  const bits = [];
  if (x.timestamps_snapped)        bits.push(`${x.timestamps_snapped.toLocaleString()} timestamps aligned`);
  if (x.duplicate_keys_collapsed)  bits.push(`${x.duplicate_keys_collapsed.toLocaleString()} duplicates merged`);
  if (x.sentinels_found)           bits.push(`${x.sentinels_found.toLocaleString()} error codes found`);
  if (x.out_of_range_found)        bits.push(`${x.out_of_range_found.toLocaleString()} impossible values found`);
  if (x.flatline_points)           bits.push(`${x.flatline_points.toLocaleString()} stuck readings`);
  if (x.series_resolution_scaled)  bits.push(`${x.series_resolution_scaled} sensors auto-calibrated for how finely they report`);
  if (x.spikes_confirmed)          bits.push(`${x.spikes_confirmed.toLocaleString()} sudden jumps`);
  if (x.episode_points_spared)     bits.push(`${x.episode_points_spared.toLocaleString()} kept as real river events`);
  if (x.series_corrected)          bits.push(`${x.series_corrected} gauges adjusted for drift`);
  if (x.series_adjusted_by_memory) bits.push(`${x.series_adjusted_by_memory} using thresholds learned from your team`);
  return bits.join(' · ') || 'no issues found';
}

function showFindings(s) {
  const sum = s.summary || {};
  const byDet = sum.by_detector || {};
  $('#findings-panel').style.display = '';
  $('#find-tiles').innerHTML = [
    tile('Readings to review', (sum.n_points || 0).toLocaleString()),
    tile('Gauge-level checks', s.n_adjustments || 0, 'drift, reviewed once each'),
    tile('Already settled', (sum.n_labeled || 0).toLocaleString(), 'from previous decisions'),
    ...Object.entries(byDet).map(([k, v]) => tile(CHECK[k] || k, v.toLocaleString()))
  ].join('');
  $('#find-note').textContent =
    `Nothing has been changed. Go to step 3 to review the ${s.n_queue} readings ` +
    `where your judgement would help most.`;
}
function markDone() {
  $$('nav.steps button').forEach(b => {
    if (b.dataset.view === 'run') b.classList.add('done');
  });
}

/* ---------- 3. review ---------- */
async function loadQueue() {
  const d = await api('/api/queue?limit=8');
  const st = await api('/api/status');
  const sum = st.summary || {};
  $('#rev-tiles').innerHTML = [
    tile('Waiting for you', d.total_open),
    tile('You have reviewed', sum.n_human_labeled || 0),
    tile('Covered by your stretch answers', sum.n_stretch_applied || 0),
    tile('Settled from earlier sessions',
         Math.max(0, (sum.n_labeled || 0) - (sum.n_human_labeled || 0) - (sum.n_stretch_applied || 0)))
  ].join('');

  if (st.status !== 'ready') {
    $('#review-cards').innerHTML =
      `<div class="panel empty">Run the checks in step 2 first.</div>`;
    return;
  }
  if (!d.points.length) {
    $('#review-cards').innerHTML =
      `<div class="panel empty"><strong>Nothing left to review.</strong>
       <div class="small muted" style="margin-top:6px">
       Every reading the system was unsure about has been decided.</div></div>`;
    return;
  }
  $('#review-cards').innerHTML = d.points.map(card).join('');
  $$('svg.chart[data-chart]').forEach(attachCrosshair);
}

function severity(p) {
  const c = p.confidence ?? 0.5;
  if (c >= 0.85) return ['critical', 'Almost certainly an error'];
  if (c >= 0.6)  return ['warning',  'Probably an error'];
  if (c >= 0.4)  return ['warning',  'Unclear — needs your judgement'];
  return ['good', 'Probably a real reading'];
}

/* Evidence in plain language. Every statement names the number behind it, so a
   reviewer can check the claim rather than trust it. */
function reasons(p) {
  const e = p.evidence || {}, out = [];
  const u = unit(p.variable), name = niceVar(p.variable).toLowerCase();
  const v = p.value, normal = e.local_median, usual = e.usual_variation;
  const n = (x, d = 2) => `${fmt(x, d)} ${u}`.trim();

  if (e.out_of_range)
    out.push(`This value is outside what is physically possible for ${name}.`);

  if (p.detector === 'flatline') {
    // Judged on stillness, against like-for-like baselines over the same
    // number of hours.
    const L = p.run_length, own = e.own_typical_change;
    out.push(`The sensor reported exactly <strong>${n(v)}</strong> for <strong>${L} hours</strong> in a row` +
      (own ? `. Over a typical ${L} hours this gauge changes by about <strong>${n(own)}</strong>.` : '.'));
    if (normal !== null && normal !== undefined)
      out.push(`The value itself is ordinary for this time (normal here is about ${n(normal)}) — ` +
               `what is unusual is that it never changed.`);
    const ch = e.peer_change_during_run, pt = e.peer_typical_change;
    if (!e.peers_informative) {
      out.push(`The other stations are <strong>not a reliable comparison</strong> for ${name} here — they usually ` +
               `don't rise and fall with this one (measured agreement ${fmt(e.peer_agreement, 2)}; 0.4 or more counts as reliable). ` +
               `This call rests on the station's own history.`);
    } else if (ch !== null && ch !== undefined && pt) {
      const cmp = `the other stations changed by <strong>${n(ch)}</strong>; over a typical ${L} hours they change by about ${n(pt)}`;
      out.push(ch >= 0.5 * pt
        ? `During those hours ${cmp}. The river moved about as usual while this sensor did not move at all — that points to a <strong>stuck sensor</strong>.`
        : ch <= 0.25 * pt
          ? `During those hours ${cmp}. The whole river was unusually still, so a <strong>genuinely calm period</strong> is plausible.`
          : `During those hours ${cmp} — quieter than usual but not still, so this is not decisive either way.`);
    }
    return out;
  }

  // Every other check: show the gap and the usual variation, not just their ratio.
  if (normal !== null && normal !== undefined && v !== null && usual) {
    const gap = Math.abs(v - normal), dir = v > normal ? 'above' : 'below';
    out.push(`Normal here is about <strong>${n(normal)}</strong>, and readings usually vary by about ` +
             `±${n(usual, usual < 1 ? 3 : 1)} around that. This reading is <strong>${n(gap)} ${dir}</strong> normal — ` +
             `about <strong>${fmt(gap / usual, 1)} times</strong> the usual variation.`);
  }
  if (e.network_residual_z !== null && e.network_residual_z !== undefined) {
    if (e.peers_informative) {
      out.push(Math.abs(e.network_residual_z) <= 1.5
        ? `The other stations showed the same change at the same time, which suggests a <strong>real river event</strong>, not a fault.`
        : `The other stations did <strong>not</strong> show this change, which points to a problem at this station.`);
    } else {
      out.push(`The other stations are <strong>not a reliable comparison</strong> for ${name} here — they usually ` +
               `don't rise and fall with this one (measured agreement ${fmt(e.peer_agreement, 2)}; 0.4 or more counts as reliable). ` +
               `This call rests on the station's own history.`);
    }
  }
  if (p.run_length > 1)
    out.push(`It is part of a ${p.run_length}-hour run of flagged readings.`);
  return out;
}

function card(p) {
  const [tone, toneLabel] = severity(p);
  const u = unit(p.variable);
  return `
  <div class="panel" id="card-${p.id}">
    <div class="review-head">
      <span class="badge ${tone}">${toneLabel}</span>
      <span class="reading">${fmt(p.value, 2)} <span class="muted small">${u}</span></span>
      <span class="muted small">${niceVar(p.variable)} · ${(p.series && p.series.station_name) || 'station ' + p.sensor_id} · ${p.timestamp.slice(0, 16)}</span>
      <div class="spacer"></div>
      <span class="badge warning">${CHECK[p.detector] || p.detector}</span>
    </div>

    <div class="why">
      <strong>Why this was flagged</strong>
      <ul>${reasons(p).map(r => `<li>${r}</li>`).join('')}</ul>
    </div>

    <figure>
      <figcaption>Three days either side of the reading you are deciding on. Move your pointer over the chart (or click it and use ← →) to read exact values${p.stretch && p.stretch.run_length > 1 ? '; drag across it to mark part of the stretch' : ''}.</figcaption>
      <div class="chartwrap">${chart(p)}<div class="tip" role="status" aria-live="polite"></div></div>
      ${legend(p)}
    </figure>

    ${stretchChoice(p)}
    <textarea id="why-${p.id}" placeholder="Why? For example: 'gauge was serviced that week', 'storm on the 12th', 'sensor fouled by algae'. What you write here is kept and reused."></textarea>
    ${p.stretch && p.stretch.run_length > 1 ? `<div class="mark-result" id="mark-result-${p.id}" style="display:none">
      <p class="small" id="mark-text-${p.id}"></p>
      <button class="action danger" onclick="saveMark('${p.id}')">Save: marked readings are errors, the rest are fine</button>
      <button class="action" onclick="clearMark('${p.id}')">Clear marking</button>
    </div>` : ''}
    <div class="decide">
      <button class="action danger"  onclick="decide('${p.id}','anomaly')">Confirm — this is an error</button>
      <button class="action primary" onclick="decide('${p.id}','normal')">Reject — this reading is fine</button>
      <span class="hint">Confirming marks it for repair. Rejecting keeps the original reading.</span>
    </div>
  </div>`;
}

/* When the reading is one of a run, say so in words and let the analyst decide
   whether their answer covers the run. The question is still about one
   reading; the scope of the answer is explicit, never implied. */
function stretchChoice(p) {
  const st = p.stretch || {};
  if (!(st.run_length > 1)) return '';
  const u = unit(p.variable), n = st.run_length;
  const hours = `${st.run_start.slice(5, 16)} to ${st.run_end.slice(5, 16)}`;
  const what = p.detector === 'flatline' && st.run_distinct_values?.length === 1
    ? `in a row where the sensor reported exactly <strong>${fmt(st.run_distinct_values[0], 2)} ${u}</strong>`
    : `in a row that were all flagged as <strong>${(CHECK[p.detector] || p.detector).toLowerCase()}</strong>`;
  const decided = st.run_n_decided > 0
    ? ` ${st.run_n_decided} of them already have an answer, which will be kept.` : '';
  return `<div class="stretch">
    <p>This reading is <strong>1 of ${n}</strong> ${what} (${hours}, bracketed on the chart).${decided}</p>
    <label class="check"><input type="checkbox" id="stretch-${p.id}" checked>
      Apply my answer to all ${n} readings in this stretch</label>
    <div class="hint">Untick to answer for this one reading only. The other readings then stay undecided.</div>
    <div class="mark-ui">
      <p class="hint"><strong>Only part of the stretch wrong?</strong> Drag across the chart over the
        readings that are errors (or click the chart, press Enter, move with ← →, and press Enter again).</p>
    </div>
  </div>`;
}

/* Every mark on the chart has a legend entry, and the grey line says exactly
   what it is made of -- which stations, combined how -- and whether it counts
   as evidence here. */
function legend(p) {
  const s = p.series || {};
  const nOther = (s.flagged || []).filter(Boolean).length - 1;
  const names = s.peer_names || [];
  const peerText = !names.length ? '' :
    `Median of ${names.length === 1 ? 'the other station' : 'the other ' + names.length + ' stations'}` +
    ` measuring this (${names.join(', ')}), same hour` +
    (s.peers_informative ? ' — usually tracks this station'
                         : ' — <em>for context only; they usually don\'t move with this station</em>');
  return `<div class="legend">
    <span class="key"><span class="swatch" style="background:var(--series-1)"></span>This station${s.station_name ? ' (' + s.station_name + ')' : ''}</span>
    ${peerText ? `<span class="key"><span class="swatch" style="height:0;border-top:2px dashed var(--peers);opacity:${s.peers_informative ? 1 : .6}"></span>${peerText}</span>` : ''}
    <span class="key"><span class="dot" style="background:var(--critical)"></span>The one reading you are deciding on</span>
    ${nOther > 0 ? `<span class="key"><svg width="12" height="12" aria-hidden="true"><line x1="6" y1="2" x2="6" y2="10" stroke="var(--text-secondary)" stroke-width="1.5"/></svg>Ticks under the chart: ${nOther} other readings also flagged — separate findings</span>` : ''}
    ${segmentNote(s)}
  </div>`;
}

/* A shaded band only reads as a band if it has an edge. When the whole window
   lies inside a drift period the shading fills the background uniformly and is
   invisible, so the legend says it in words instead. */
function segmentNote(s) {
  const seg = s.in_segment || [];
  if (!seg.some(Boolean)) return '';
  if (seg.every(Boolean))
    return `<span class="key">This whole window lies inside a period being checked separately for gauge drift (listed in step 2).</span>`;
  return `<span class="key"><span class="swatch" style="width:14px;height:10px;background:var(--text-secondary);opacity:.25"></span>Shaded: a period being checked separately for gauge drift</span>`;
}

/* One series plus a peer reference. Robust y-scale: a single extreme value must
   not flatten the shape the analyst is being asked to judge. */
function chart(p) {
  const s = p.series;
  if (!s || !s.t || !s.t.length) return '<div class="muted small">No surrounding data available.</div>';
  const W = 900, H = 240, P = 48;
  const TOP = 24;             // room for the "this reading" callout
  const AXIS = H - 52;        // plot bottom; below it: ticks, bracket, dates
  const all = [...s.v, ...s.peers].filter(x => x !== null);
  if (!all.length) return '<div class="muted small">No values in this window.</div>';
  const sorted = [...all].sort((a, b) => a - b);
  const q = f => sorted[Math.max(0, Math.min(sorted.length - 1, Math.floor(f * (sorted.length - 1))))];
  let lo = q(0.02), hi = q(0.98);
  if (hi - lo < 1e-9) { lo = Math.min(...all); hi = Math.max(...all); }
  if (hi - lo < 1e-9) hi = lo + 1;
  const pad = (hi - lo) * 0.15; lo -= pad; hi += pad;
  const n = s.t.length;
  const X = i => P + (i / (n - 1 || 1)) * (W - P - 12);
  const Y = v => AXIS - ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (AXIS - TOP);
  const line = arr => { let d = '', pen = false;
    arr.forEach((v, i) => { if (v === null) { pen = false; return; }
      d += (pen ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1) + ' '; pen = true; });
    return d; };
  const fi = s.t.indexOf(s.focus);

  // Drift periods: shaded background, behind everything.
  let bands = '', i0 = 0;
  const seg = s.in_segment || [];
  while (i0 < n) {
    if (seg[i0]) { let j = i0; while (j < n && seg[j]) j++;
      bands += `<rect x="${X(i0).toFixed(1)}" y="${TOP}" width="${Math.max(2, X(j - 1) - X(i0)).toFixed(1)}"
        height="${(AXIS - TOP).toFixed(1)}" fill="var(--text-secondary)" opacity="0.10"/>`;
      i0 = j; } else i0++;
  }

  // Other flagged readings are NOT drawn on the line. On a stuck sensor they
  // share the focus reading's exact value, so dots on the line looked identical
  // to the one being decided. They become small ticks under the axis instead.
  const ticks = s.flagged.map((f, i) => f && i !== fi
    ? `<line x1="${X(i).toFixed(1)}" y1="${AXIS + 4}" x2="${X(i).toFixed(1)}" y2="${AXIS + 10}"
         stroke="var(--text-secondary)" stroke-width="1.5"/>` : '').join('');

  // The stretch this reading belongs to, bracketed -- what "apply to all"
  // would cover, and the only part of the chart that can be marked.
  let bracket = '', ra = null, rb = null;
  const st = p.stretch || {};
  if (st.run_length > 1) {
    const a = s.t.indexOf(st.run_start.slice(0, 16)), b = s.t.indexOf(st.run_end.slice(0, 16));
    ra = a >= 0 ? a : 0; rb = b >= 0 ? b : n - 1;
    const xa = X(ra), xb = X(rb), yb = AXIS + 20;
    bracket = `<path d="M${xa.toFixed(1)} ${yb - 5} V${yb} H${xb.toFixed(1)} V${yb - 5}"
        fill="none" stroke="var(--text-primary)" stroke-width="1.5"/>
      <text x="${((xa + xb) / 2).toFixed(1)}" y="${yb + 14}" font-size="11" text-anchor="middle"
        fill="var(--text-primary)">this stretch · ${st.run_length} readings</text>`;
  }

  // The one reading being decided: the only mark on the line, labelled.
  const focus = fi >= 0 && s.v[fi] !== null
    ? `<line x1="${X(fi).toFixed(1)}" y1="${TOP - 4}" x2="${X(fi).toFixed(1)}" y2="${AXIS}"
         stroke="var(--critical)" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.75"/>
       <circle cx="${X(fi).toFixed(1)}" cy="${Y(s.v[fi]).toFixed(1)}" r="6"
         fill="var(--critical)" stroke="var(--surface)" stroke-width="2"/>
       <text x="${X(fi).toFixed(1)}" y="${TOP - 10}" font-size="11" font-weight="600"
         text-anchor="middle" fill="var(--critical)">this reading · ${s.focus.slice(11)}</text>` : '';

  // Remember this chart's geometry so the crosshair can map a pointer
  // position back to an hour and read the exact values there.
  CHARTS[p.id] = {p, s, W, P, n, TOP, AXIS, X, Y, fi, ra, rb};

  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" tabindex="0" data-chart="${p.id}"
      aria-label="Readings around the reading being decided, with other stations for comparison. Move the pointer, or use the left and right arrow keys, to read exact values.">
    ${bands}
    <rect class="mark" x="0" y="${TOP}" width="0" height="${(AXIS - TOP).toFixed(1)}" style="display:none" pointer-events="none"/>
    <line x1="${P}" y1="${AXIS}" x2="${W - 12}" y2="${AXIS}" stroke="var(--line-strong)"/>
    <path d="${line(s.peers)}" fill="none" stroke="var(--peers)" stroke-width="${s.peers_informative ? 2 : 1.25}" stroke-dasharray="5 4" opacity="${s.peers_informative ? 1 : .55}"/>
    <path d="${line(s.v)}" fill="none" stroke="var(--series-1)" stroke-width="2"/>
    ${ticks}${bracket}${focus}
    <text x="${P - 6}" y="${TOP + 4}" font-size="11" text-anchor="end" fill="var(--text-secondary)">${fmt(hi, 1)}</text>
    <text x="${P - 6}" y="${AXIS}" font-size="11" text-anchor="end" fill="var(--text-secondary)">${fmt(lo, 1)}</text>
    <text x="${P}" y="${H - 4}" font-size="11" fill="var(--text-secondary)">${s.t[0]}</text>
    <text x="${W - 12}" y="${H - 4}" font-size="11" fill="var(--text-secondary)" text-anchor="end">${s.t[n - 1]}</text>
    <g class="xhair" style="display:none" pointer-events="none">
      <line x1="0" y1="${TOP}" x2="0" y2="${AXIS}" stroke="var(--text-primary)" stroke-width="1" opacity=".6"/>
      <circle class="xh-v" r="4.5" fill="var(--series-1)" stroke="var(--surface)" stroke-width="2"/>
      <circle class="xh-p" r="3.5" fill="var(--peers)" stroke="var(--surface)" stroke-width="1.5"/>
    </g>
    <rect class="hit" x="${P}" y="0" width="${W - P - 12}" height="${AXIS + 12}" fill="transparent"/>
  </svg>`;
}

/* ---------- crosshair: move a stick along the chart and read exact values ---------- */
const CHARTS = {};

function attachCrosshair(svg) {
  const g = CHARTS[svg.dataset.chart];
  if (!g) return;
  const wrap = svg.parentElement, tip = wrap.querySelector('.tip');
  const xh = svg.querySelector('.xhair'), line = xh.querySelector('line');
  const dotV = xh.querySelector('.xh-v'), dotP = xh.querySelector('.xh-p');
  const u = unit(g.p.variable);
  let idx = g.fi >= 0 ? g.fi : Math.floor(g.n / 2);

  const show = i => {
    idx = Math.max(0, Math.min(g.n - 1, i));
    const s = g.s, x = g.X(idx), v = s.v[idx], pv = s.peers[idx];
    xh.style.display = '';
    line.setAttribute('x1', x); line.setAttribute('x2', x);
    dotV.style.display = v === null ? 'none' : ''; if (v !== null) { dotV.setAttribute('cx', x); dotV.setAttribute('cy', g.Y(v)); }
    dotP.style.display = pv === null ? 'none' : ''; if (pv !== null) { dotP.setAttribute('cx', x); dotP.setAttribute('cy', g.Y(pv)); }

    const rows = [
      `<div class="tip-time">${s.t[idx]}</div>`,
      `<div><span class="swatch" style="background:var(--series-1)"></span>This station: <strong>${v === null ? 'no reading' : fmt(v, 2) + ' ' + u}</strong></div>`,
      pv === null ? '' : `<div><span class="swatch" style="border-top:2px dashed var(--peers);height:0"></span>Other stations (median): ${fmt(pv, 2)} ${u}</div>`,
      v !== null && pv !== null ? `<div class="tip-muted">Difference: ${v >= pv ? '+' : ''}${fmt(v - pv, 2)} ${u}</div>` : '',
      idx === g.fi ? `<div class="tip-flag">The reading you are deciding on</div>`
        : s.flagged[idx] ? `<div class="tip-flag">Also flagged by the checks</div>` : '',
      s.in_segment?.[idx] ? `<div class="tip-muted">Inside a period checked for gauge drift</div>` : ''
    ];
    tip.innerHTML = rows.join('');
    tip.style.display = 'block';
    // position in CSS pixels; flip to the left of the stick near the right edge
    const r = svg.getBoundingClientRect(), px = x / g.W * r.width;
    const left = px + 14 + tip.offsetWidth > r.width ? px - 14 - tip.offsetWidth : px + 14;
    tip.style.left = Math.max(0, left) + 'px';
  };
  const hide = () => { xh.style.display = 'none'; tip.style.display = 'none'; };
  const toIndex = clientX => {
    const r = svg.getBoundingClientRect();
    const x = (clientX - r.left) / r.width * g.W;
    return Math.round((x - g.P) / (g.W - g.P - 12) * (g.n - 1));
  };

  // Marking part of a stretch: drag across the chart, or press Enter at one
  // end, move with the arrow keys, and press Enter at the other. Only the
  // bracketed stretch can be marked, because only its readings get an answer.
  const canMark = g.ra !== null;
  let dragFrom = null, keyFrom = null;
  const markBetween = (i, j) => {
    const a = Math.max(Math.min(i, j), g.ra), b = Math.min(Math.max(i, j), g.rb);
    if (a > b) return false;
    drawMark(svg.dataset.chart, a, b);
    return true;
  };

  svg.addEventListener('pointermove', e => {
    show(toIndex(e.clientX));
    if (dragFrom !== null && idx !== dragFrom) markBetween(dragFrom, idx);
  });
  svg.addEventListener('pointerdown', e => {                // touch: tap to place
    show(toIndex(e.clientX));
    if (canMark) { dragFrom = idx; svg.setPointerCapture(e.pointerId); }
  });
  svg.addEventListener('pointerup', () => {
    if (dragFrom !== null && idx !== dragFrom && !markBetween(dragFrom, idx))
      flash('Only the bracketed stretch can be marked.');
    dragFrom = null;
  });
  svg.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse' && dragFrom === null) hide(); });
  svg.addEventListener('focus', () => show(idx));
  svg.addEventListener('blur', () => { keyFrom = null; hide(); });
  svg.addEventListener('keydown', e => {
    const step = e.shiftKey ? 6 : 1;                       // Shift = 6 hours
    const move = i => { show(i); if (keyFrom !== null) markBetween(keyFrom, idx); };
    if (e.key === 'ArrowRight') { move(idx + step); e.preventDefault(); }
    else if (e.key === 'ArrowLeft') { move(idx - step); e.preventDefault(); }
    else if (e.key === 'Home') { move(0); e.preventDefault(); }
    else if (e.key === 'End') { move(g.n - 1); e.preventDefault(); }
    else if (e.key === 'Enter' && canMark) {
      e.preventDefault();
      if (keyFrom === null) { keyFrom = idx; markBetween(idx, idx); }
      else { keyFrom = null; }
    }
    else if (e.key === 'Escape') { keyFrom = null; hide(); }
  });
}

/* ---------- marking the faulty part of a stretch ---------- */
const MARKS = {};

function drawMark(id, a, b) {
  const g = CHARTS[id], svg = $(`svg[data-chart="${id}"]`);
  const half = (g.W - g.P - 12) / Math.max(1, g.n - 1) / 2;
  const rect = svg.querySelector('.mark');
  rect.setAttribute('x', (g.X(a) - half).toFixed(1));
  rect.setAttribute('width', (g.X(b) - g.X(a) + 2 * half).toFixed(1));
  rect.style.display = '';
  // Only the part of the stretch on this chart is answered; any of it beyond
  // the chart's six days stays undecided rather than being called fine unseen.
  MARKS[id] = {start: g.s.t[a], end: g.s.t[b], view_start: g.s.t[g.ra], view_end: g.s.t[g.rb]};
  const total = g.rb - g.ra + 1, rest = total - (b - a + 1);
  const unseen = (g.p.stretch.run_length || total) - total;
  $('#mark-text-' + id).innerHTML =
    `Marked <strong>${g.s.t[a].slice(5)} to ${g.s.t[b].slice(5)}</strong>: ` +
    `${b - a + 1} of ${total} readings will be saved as <strong>errors</strong>` +
    (rest ? `, the other ${rest} as <strong>fine</strong>.` : '.') +
    (unseen > 0 ? ` The ${unseen} readings of this stretch beyond the chart stay undecided.` : '');
  $('#mark-result-' + id).style.display = '';
  $(`#card-${id} .decide`).style.display = 'none';
}

window.clearMark = id => {
  delete MARKS[id];
  const rect = $(`svg[data-chart="${id}"] .mark`);
  if (rect) rect.style.display = 'none';
  $('#mark-result-' + id).style.display = 'none';
  $(`#card-${id} .decide`).style.display = '';
};

window.saveMark = async id => {
  const m = MARKS[id];
  if (!m) return;
  const reason = ($('#why-' + id)?.value || '').trim();
  const card = $('#card-' + id);
  if (card) { card.style.opacity = '.45'; card.style.pointerEvents = 'none'; }
  const r = await post('/api/label_range', {id, reason, ...m});
  if (!r.ok) { flash('Not saved: ' + (r.error || 'unknown error')); if (card) { card.style.opacity = ''; card.style.pointerEvents = ''; } return; }
  const parts = [`Saved: ${r.n_errors} reading${r.n_errors === 1 ? '' : 's'} as errors, ${r.n_fine} as fine.`];
  if (r.propagated) parts.push(`${r.propagated.toLocaleString()} similar readings elsewhere were re-scored.`);
  flash(parts.join(' '));
  delete MARKS[id];
  loadQueue();
};

window.decide = async (id, label) => {
  const reason = ($('#why-' + id)?.value || '').trim();
  const scope = $('#stretch-' + id)?.checked ? 'stretch' : 'point';
  const card = $('#card-' + id);
  if (card) { card.style.opacity = '.45'; card.style.pointerEvents = 'none'; }
  const r = await post('/api/label', {id, label, reason, scope});
  if (!r.ok) { flash('Not saved: ' + (r.error || 'unknown error')); if (card) { card.style.opacity = ''; card.style.pointerEvents = ''; } return; }
  const parts = [r.applied_to_stretch
    ? `Saved for this reading and the ${r.applied_to_stretch} others in its stretch.`
    : 'Saved for this reading only.'];
  if (r.propagated) parts.push(`${r.propagated.toLocaleString()} similar readings elsewhere were re-scored.`);
  flash(parts.join(' '));
  loadQueue();
};

function flash(msg) {
  let el = $('#flash');
  if (!el) {
    el = document.createElement('div');
    el.id = 'flash';
    el.style.cssText =
      'position:fixed;bottom:20px;left:50%;transform:translateX(-50%);' +
      'background:var(--panel);border:1px solid var(--line-strong);border-radius:8px;' +
      'padding:10px 16px;font-size:14px;box-shadow:0 2px 12px rgba(0,0,0,.12);z-index:50';
    document.body.appendChild(el);
  }
  el.textContent = msg;
  el.style.display = '';
  clearTimeout(el._t);
  el._t = setTimeout(() => el.style.display = 'none', 3200);
}

/* ---------- 4. memory ---------- */
// How a learned threshold reads to an analyst.
const PARAM = {
  n_sigma:    v => `a jump must sit ${fmt(v)} typical spreads from normal`,
  min_run:    v => `a stuck stretch must last ${fmt(v, 0)} hours`,
  min_offset: v => `a drift must exceed ${fmt(v)} units`,
};
const ACTION = {confirm: 'treat as a fault', suppress: 'dismiss the flag', advisory: 'context only'};
const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];

function where(sensor, variable) {
  const st = sensor === '*' ? 'all stations' : sensor;
  return variable === '*' ? `${st}, all measurements` : `${niceVar(variable)}, ${st}`;
}

function scopeText(sc) {
  const parts = [];
  if (sc.detector) parts.push(CHECK[sc.detector] || sc.detector);
  if (sc.variable) parts.push(niceVar(sc.variable));
  if (sc.sensor_id) parts.push(sc.sensor_id);
  if (sc.months) parts.push(sc.months.map(m => MONTHS[m - 1]).join(', '));
  const u = unit(sc.variable || '');
  if (sc.value_min !== undefined || sc.value_max !== undefined)
    parts.push(`value ${sc.value_min ?? '…'} to ${sc.value_max ?? '…'} ${u}`.trim());
  if (sc.min_run_length) parts.push(`lasting ${sc.min_run_length}+ h`);
  if (sc.max_run_length) parts.push(`lasting up to ${sc.max_run_length} h`);
  return parts.join(' · ');
}

async function loadMemory() {
  const m = await api('/api/memory');
  const st = m.stats || {};
  const v = m.version || {};
  $('#mem-tiles').innerHTML = [
    tile('Decisions recorded', (st.n_decisions || 0).toLocaleString()),
    tile('People contributing', st.n_reviewers || 0),
    tile('Review sessions', st.n_sessions || 0),
    tile('Rules', (m.rules || []).length)
  ].join('');

  $('#mem-version').textContent = v.llm
    ? `This version uses all three ways of learning. Rule-writing calls ${v.name || v.model} through the API.`
    : 'This version learns in ways 1 and 2 only: no LLM, no API cost, nothing leaves this machine.';

  // Broadest and best-evidenced changes first; the rest one click away.
  const ch = (m.policy_changes || []).slice().sort((a, b) => (b.n || 0) - (a.n || 0));
  const change = c => `<li><strong>${CHECK[c.detector] || c.detector}</strong>
        (${where(c.sensor_id, c.variable)}): ${(PARAM[c.param] || (x => c.param + ' ' + x))(c.after)},
        was ${fmt(c.before)}. ${c.source === 'rule'
          ? `Set by the rule “${c.rule}”.`
          : `People turned down ${c.rejected} of ${c.n} such flags.`}</li>`;
  $('#mem-policy').innerHTML = ch.length
    ? '<ul class="small">' + ch.slice(0, 5).map(change).join('') + '</ul>' +
      (ch.length > 5 ? `<details class="small"><summary>Show ${ch.length - 5} more</summary>
        <ul>${ch.slice(5).map(change).join('')}</ul></details>` : '')
    : '<p class="muted small">No changes yet. Run the checks first; after a few answers on the same check, it tunes itself.</p>';

  $('#mem-calib tbody').innerHTML = (m.calibration || []).length
    ? m.calibration.map(c => `<tr>
        <td>${CHECK[c.detector] || c.detector}</td><td>${c.sensor_id}</td>
        <td>${niceVar(c.variable)}</td>
        <td class="num">${c.confirmed}</td><td class="num">${c.rejected}</td>
        <td class="num">${pct(c.reject_rate)}</td></tr>`).join('')
    : '<tr><td colspan="6" class="muted small">No decisions recorded yet.</td></tr>';

  $('#mem-examples').innerHTML = `<div class="big-number">${(m.n_examples || 0).toLocaleString()}</div>
    <div class="muted small">answered flags it compares new flags against</div>`;

  const box = $('#mem-llm-box');
  box.classList.toggle('off', !v.llm);
  if (!v.llm) {
    $('#mem-llm').innerHTML = `<p class="muted small">Off in this version. Start the app with
      <code>--llm sonnet</code> to have Claude write your answers up as rules
      (about $0.05 per batch of answers).</p>`;
  } else {
    const n = m.answers_not_yet_in_rules || 0;
    $('#mem-llm').innerHTML = `<p class="muted small">Claude reads your answers and their reasons,
        and writes the patterns as rules you can read below.</p>
      <button class="action primary" id="btn-rules" ${n && !m.writing_rules ? '' : 'disabled'}>
        ${m.writing_rules ? 'Writing rules…' : `Write rules from ${n} new answer${n === 1 ? '' : 's'}`}</button>
      <p class="small muted" id="rules-status" style="margin-top:8px">
        ${n ? 'Takes about half a minute; uses the API.' : 'Answer some flags in step 3 first.'}</p>`;
    const btn = $('#btn-rules');
    if (btn) btn.onclick = writeRules;
  }

  // Rules that act come first, best supported first; context-only notes last.
  const acting = r => (r.action === 'advisory' ? 1 : 0);
  const rules = (m.rules || []).slice().sort((a, b) =>
    acting(a) - acting(b) || b.n_supporting - a.n_supporting);
  $('#mem-rules').innerHTML = rules.length
    ? rules.map(r => `<div style="padding:10px 0;border-bottom:1px solid var(--line)">
        <div><span class="origin ${r.origin === 'distilled' ? 'model' : ''}">${
          r.origin === 'distilled' ? 'written by Claude' : 'written by a person'}</span>
          <strong>${r.statement}</strong></div>
        <div class="small muted">Covers: ${scopeText(r.scope)} · Action: ${ACTION[r.action] || r.action} ·
        ${r.confidence} confidence · upheld ${r.n_supporting}× · from answers by ${r.author || 'unknown'}</div></div>`).join('')
    : '<p class="muted small">No rules yet.</p>';
}

async function writeRules() {
  const btn = $('#btn-rules');
  btn.disabled = true;
  btn.textContent = 'Writing rules…';
  $('#rules-status').textContent = 'Claude is reading your answers. This takes about half a minute.';
  const r = await post('/api/learn_rules');
  if (!r.ok) {
    $('#rules-status').innerHTML = `<span class="notice err">${r.error || 'Failed.'}</span>`;
    btn.disabled = false;
    return;
  }
  await loadMemory();
  $('#rules-status').textContent =
    `Done: ${r.n_rules} rule${r.n_rules === 1 ? '' : 's'} from ${r.n_answers} answers` +
    (r.rejected.length ? `; ${r.rejected.length} proposed rule(s) refused by the safety checks.` : '.');
}

/* ---------- boot ---------- */
loadOverview();
api('/api/status').then(s => {
  applyStatus(s);
  if (s.status === 'ready') {
    renderStages(s); showFindings(s); markDone();
    $('#btn-run').textContent = 'Run the checks again';
    $('#run-status').textContent = 'Completed. ' + (s.message || '');
  }
  if (s.status === 'running') poll();
});
