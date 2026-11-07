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
// For anything read from an uploaded file.
const esc = s => String(s ?? '').replace(/[&<>"']/g, c =>
  ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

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
  drift:        'Gauge drifting from its neighbours',
  learned:      'Extra check'
};
const niceVar = v => LABEL[v] || v;
const unit = v => UNITS[v] || '';

/* Units and the running version come from the server, so the same page works
   for every river and both versions. */
function applyStatus(s) {
  if (s.units) { Object.keys(UNITS).forEach(k => delete UNITS[k]); Object.assign(UNITS, s.units); }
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
  if (view === 'run')      loadCriteria();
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
    (d.ground_truth ? ' It includes the technician\'s own decisions, which the demo in step 3 can answer with.'
                    : ' These are real observations, so there is no answer key — your judgement is the reference.');

  const totalMissing = d.variables.reduce((a, v) => a + v.missing * v.n, 0) /
                       Math.max(1, d.variables.reduce((a, v) => a + v.n, 0));
  $('#ov-tiles').innerHTML = [
    tile('Readings', d.n_rows.toLocaleString()),
    tile('Stations', d.gauges.length),
    tile('Measurements', d.variables.length),
    tile('Missing readings', pct(totalMissing), 'gaps in the record')
  ].join('');
  loadTimeline();
  loadSplit();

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
/* ---------- training and validation ----------
   Chronological: the holdout comes after what is learned from, as new data will.
   Questions only come from training; the holdout is untouched until validation. */
const day = t => t ? t.slice(0, 10) : '';

function splitBar(start, cut, end) {
  const a = new Date(start), b = new Date(end), c = new Date(cut);
  const share = cut && b > a ? Math.max(5, Math.min(95, (c - a) / (b - a) * 100)) : 100;
  return `<div class="split-bar" role="img" aria-label="Training from ${day(start)}${cut ? `, validation from ${day(cut)}` : ''}">
    <div class="split-train" style="width:${share}%">Training: you label this</div>
    ${cut ? `<div class="split-val" style="width:${100 - share}%">Validation: held out</div>` : ''}
  </div><div class="split-dates small muted"><span>${day(start)}</span>${cut ? `<span>${day(cut)}</span>` : ''}<span>${day(end)}</span></div>`;
}

const noteList = (reasons, warnings) =>
  (reasons || []).map(r => `<p class="small muted">${esc(r)}</p>`).join('') +
  (warnings || []).map(w => `<div class="notice warn">${esc(w)}</div>`).join('');

async function loadSplit() {
  const [s, o] = await Promise.all([api('/api/split'), api('/api/overview')]);
  const v = s.validation;
  const end = o.period?.[1];
  const from = s.train_start || o.period?.[0];
  $('#split').innerHTML = (v && !v.separate ? splitBar(from, v.start, end) : splitBar(from, null, s.train_end || end)) +
    (v?.separate ? `<p class="small muted">Validation data: <code>${esc(v.source)}</code>, kept in its own folder.</p>` : '') +
    noteList(s.reasons, s.warnings) +
    `<div class="row split-form">
      <label class="small">Training from <input type="date" id="split-start" value="${day(from)}"></label>
      <label class="small">up to <input type="date" id="split-end" value="${day(s.train_end)}"></label>
      <button class="action small-btn" id="split-apply">Apply</button>
      <span class="small muted">${v?.separate ? '' : 'Whatever follows training is held out. Leave “up to” empty to hold out nothing. '}Changing this restarts the quarters; answers stay in memory.</span>
    </div>`;
  $('#split-apply').onclick = async () => {
    const r = await post('/api/split', {train_start: $('#split-start').value || null, train_end: $('#split-end').value || null});
    if (!r.ok) { flash('Not changed: ' + (r.error || 'unknown error')); return; }
    location.reload();
  };
}

/* ---------- uploading a new dataset ---------- */
const UP = {};

$('#upload-btn').onclick = () => $('#upload-file').click();
$('#upload-file').onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  $('#upload-flow').innerHTML = `<div class="upload-box muted small">Reading ${esc(file.name)}…</div>`;
  const d = await api('/api/upload?name=' + encodeURIComponent(file.name),
                      {method: 'POST', headers: {'Content-Type': 'text/csv'}, body: file});
  e.target.value = '';
  if (!d.columns?.length) {
    $('#upload-flow').innerHTML = `<div class="notice err">${esc(d.error || 'This file could not be read.')}</div>`;
    return;
  }
  Object.assign(UP, {id: d.id, name: d.name});
  renderUpload(d);
};

function renderUpload(d) {
  UP.mapping = d.mapping;
  const m = d.mapping, s = d.split;
  const pick = (role, label, optional) => `<label class="small">${label}
    <select data-role="${role}"><option value="">${optional}</option>
    ${d.columns.map(c => `<option value="${esc(c)}" ${c === m[role] ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></label>`;
  const wide = !m.value;
  const box = `<div class="upload-box">
    <h3>${esc(UP.name)}: how it reads</h3>
    <div class="row upload-map">
      ${pick('timestamp', 'Date and time', 'Choose…')}
      ${pick('site', 'Station', 'One station')}
      ${pick('value', 'Reading', 'Each numeric column')}
      ${wide ? '' : pick('variable', 'Measurement', 'One measurement')}
      ${wide ? `<label class="small">Those columns are
        <select data-role="columns_are">
          <option value="measurements" ${m.columns_are !== 'stations' ? 'selected' : ''}>Measurements</option>
          <option value="stations" ${m.columns_are === 'stations' ? 'selected' : ''}>Stations</option>
        </select></label>` : ''}
      ${pick('label', 'Answer key', 'None')}
    </div>
    <div class="table-wrap"><table class="upload-preview"><thead><tr>${d.columns.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead>
      <tbody>${(d.preview || []).map(r => `<tr>${r.map(x => `<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
    ${d.error ? `<div class="notice err">${esc(d.error)}</div>` : ''}
    ${s ? `<p class="small">${(d.n_readings || 0).toLocaleString()} readings from ${d.period[0]} to ${d.period[1]}:
        ${d.n_stations} station${d.n_stations === 1 ? '' : 's'} (${d.stations.map(esc).join(', ')}${d.n_stations > 20 ? ', …' : ''}),
        ${d.n_measurements} measurement${d.n_measurements === 1 ? '' : 's'} (${d.measurements.map(esc).join(', ')}${d.n_measurements > 20 ? ', …' : ''}).
        ${d.has_labels ? 'The answer key lets this dataset be scored.' : 'No answer key, so validation can compare flags but cannot score them.'}</p>
      ${noteList(d.notes)}
      ${d.n_stations === 1 ? '<div class="notice warn">With one station, no reading can be compared against its neighbours, so jumps and stuck readings rest on its own history.</div>' : ''}
      <h3>Proposed split</h3>
      ${s.train_start ? splitBar(s.train_start, s.val_start, d.period[1]) : ''}
      ${noteList(s.reasons, s.warnings)}
      <div class="row split-form">
        <label class="small">Training up to <input type="date" id="up-end" value="${day(s.train_end)}"></label>
        <button class="action primary" id="up-use" ${d.ok ? '' : 'disabled'}>Use this data</button>
        <span class="small muted">Starts with an empty memory: rules and checks from other rivers do not carry over.
        There are no physical limits for these measurements, only common logger error codes.
        ${$('#version-chip').classList.contains('llm') ? 'Rule-writing is on, so answered readings and reasons are sent to Claude.' : 'Rule-writing is off, so nothing leaves this machine.'}</span>
      </div>` : ''}
  </div>`;
  $('#upload-flow').innerHTML = box;
  $$('#upload-flow select').forEach(sel => sel.onchange = async () => {
    const mapping = {...UP.mapping, [sel.dataset.role]: sel.value || null};
    renderUpload(await post('/api/dataset/inspect', {id: UP.id, mapping}));
  });
  const use = $('#up-use');
  if (use) use.onclick = async () => {
    use.disabled = true;
    use.textContent = 'Preparing…';
    const r = await post('/api/dataset/use', {id: UP.id, mapping: UP.mapping, train_end: $('#up-end').value || null});
    if (!r.ok) { flash('Not used: ' + (r.error || 'unknown error')); use.disabled = false; use.textContent = 'Use this data'; return; }
    location.reload();
  };
}

/* ---------- the whole record, faulty hours in red ----------
   Every station's full record of one measurement, binned to about one column
   per pixel (each column keeps its lowest and highest reading, so a one-hour
   spike survives). Red: what the technician marked, or what the checks flag. */
const TL = {variable: '', marks: 'record'};

async function loadTimeline() {
  const d = await api(`/api/timeline?variable=${TL.variable}&marks=${TL.marks}`);
  if (!d.ok) { $('#tl-panel').style.display = 'none'; return; }
  $('#tl-panel').style.display = '';
  Object.assign(TL, {variable: d.variable, marks: d.marks, data: d});
  const seg = (items, on, fn) => `<span class="seg-group">${items.map(([k, label, ok, tip]) =>
    `<button class="seg ${k === on ? 'on' : ''}" aria-pressed="${k === on}" ${ok === false ? 'disabled' : ''}
       title="${tip || ''}" onclick="${fn}('${k}')">${label}</button>`).join('')}</span>`;
  $('#tl-controls').innerHTML =
    seg(d.variables.map(x => [x, niceVar(x).replace(' (cloudiness)', '')]), d.variable, 'tlVariable') +
    seg([['record', 'What the technician fixed', d.sources.record, 'The answer key: hours the technician marked as faulty'],
         ['checks', 'What the checks flag', d.sources.checks, d.sources.checks ? 'Hours the checks flagged in the latest run' : 'Run the checks in step 2 first']],
        d.marks, 'tlMarks');
  const marked = d.stations.reduce((a, s) => a + s.n_marked, 0);
  const hours = d.stations.reduce((a, s) => a + s.n_hours, 0);
  $('#tl-note').innerHTML = `${niceVar(d.variable)}, ${d.t0.slice(0, 10)} to ${d.t1.slice(0, 10)}. ` +
    `<span class="key-red">Red</span>: ${marked.toLocaleString()} hours ` +
    (d.marks === 'record' ? 'the technician marked as faulty in their record'
                          : 'the checks flagged in the latest run (how: step 2)') +
    ` — ${pct(marked / Math.max(1, hours))} of readings. Hover to read dates and values.` +
    (d.holdout ? ` The shaded part is held out for validation, so its marks stay hidden.` : '');
  $('#tl-charts').innerHTML = d.stations.map((s, i) => tlChart(s, d, i)).join('') + tlAxis(d);
  $$('svg.tl').forEach(tlHover);
}
window.tlVariable = k => { TL.variable = k; loadTimeline(); };
window.tlMarks = k => { TL.marks = k; loadTimeline(); };

const TLW = 900, TLP = 8, TLTOP = 18, TLAX = 70;
const tlX = (i, n) => TLP + i / (n - 1) * (TLW - TLP * 2);

const tlTime = (t, d) => {
  const t0 = new Date(d.t0.replace(' ', 'T')), t1 = new Date(d.t1.replace(' ', 'T'));
  return TLP + (new Date(t.replace(' ', 'T')) - t0) / (t1 - t0) * (TLW - TLP * 2);
};

function tlChart(s, d, k) {
  const n = d.bins, Y = val => TLAX - (val - s.lo) / ((s.hi - s.lo) || 1) * (TLAX - TLTOP);
  const w = Math.max(1.4, (TLW - TLP * 2) / n + 0.3);
  const cols = (arr, minH) => arr.map(([a, b], i) => {
    if (a === null) return '';
    const y1 = Y(b), y2 = Math.max(Y(a), y1 + minH);
    return `M${tlX(i, n).toFixed(1)} ${y1.toFixed(1)}V${y2.toFixed(1)}`;
  }).join('');
  const rug = s.rug.map((c, i) => c ? `M${tlX(i, n).toFixed(1)} ${TLAX + 3}v5` : '').join('');
  const u = d.unit;
  return `<div class="tl-wrap"><svg class="tl" data-k="${k}" viewBox="0 0 ${TLW} ${TLAX + 10}" role="img"
      aria-label="${s.name}: whole record of ${niceVar(d.variable)}, ${s.n_marked} hours marked in red">
    <text x="${TLP}" y="12" font-size="12" font-weight="600" fill="var(--text-primary)">${s.name}</text>
    <text x="${TLW - TLP}" y="12" font-size="11" text-anchor="end" fill="var(--text-secondary)">${
      s.n_marked.toLocaleString()} hours red (${pct(s.n_marked / Math.max(1, s.n_hours))}) · ${fmt(s.lo, 1)}–${fmt(s.hi, 1)} ${u}</text>
    ${d.holdout ? (x => `<rect x="${x.toFixed(1)}" y="${TLTOP}" width="${(TLW - TLP - x).toFixed(1)}" height="${TLAX - TLTOP}" fill="var(--text-secondary)" opacity=".12"/>`)(tlTime(d.holdout, d)) : ''}
    <line x1="${TLP}" y1="${TLAX}" x2="${TLW - TLP}" y2="${TLAX}" stroke="var(--line-strong)"/>
    <path d="${cols(s.env, 0.8)}" stroke="var(--series-1)" stroke-width="${w.toFixed(2)}" opacity=".8"/>
    <path d="${cols(s.red, 1.5)}" stroke="var(--critical)" stroke-width="${Math.max(2.2, w).toFixed(2)}"/>
    <path d="${rug}" stroke="var(--critical)" stroke-width="1.4"/>
    <line class="tl-x" x1="0" x2="0" y1="${TLTOP}" y2="${TLAX + 8}" stroke="var(--text-primary)" opacity=".5" style="display:none"/>
  </svg><div class="tip"></div></div>`;
}

function tlAxis(d) {
  const t0 = new Date(d.t0.replace(' ', 'T')), t1 = new Date(d.t1.replace(' ', 'T'));
  const span = t1 - t0, ticks = [], years = span > 400 * 864e5;
  const c = new Date(t0.getFullYear(), years ? 0 : t0.getMonth(), 1);
  while (c <= t1) {
    if (c >= t0) ticks.push([(c - t0) / span, years ? c.getFullYear() : MONTHS[c.getMonth()]]);
    years ? c.setFullYear(c.getFullYear() + 1) : c.setMonth(c.getMonth() + 1);
  }
  return `<svg class="tl-axis" viewBox="0 0 ${TLW} 18" aria-hidden="true">${ticks.map(([f, l]) => {
    const x = TLP + f * (TLW - TLP * 2);
    return `<line x1="${x}" y1="0" x2="${x}" y2="5" stroke="var(--text-secondary)"/>
      <text x="${x + 3}" y="15" font-size="11" fill="var(--text-secondary)">${l}</text>`; }).join('')}</svg>`;
}

function tlHover(svg) {
  const d = TL.data, s = d.stations[+svg.dataset.k], n = d.bins;
  const tip = svg.parentElement.querySelector('.tip'), line = svg.querySelector('.tl-x');
  const t0 = new Date(d.t0.replace(' ', 'T')).getTime(), t1 = new Date(d.t1.replace(' ', 'T')).getTime();
  const day = ms => new Date(ms).toISOString().slice(0, 10);
  svg.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * TLW;
    const i = Math.max(0, Math.min(n - 1, Math.round((x - TLP) / (TLW - TLP * 2) * (n - 1))));
    const step = (t1 - t0) / (n - 1), [a, b] = s.env[i];
    line.setAttribute('x1', tlX(i, n)); line.setAttribute('x2', tlX(i, n)); line.style.display = '';
    tip.innerHTML = `<div class="tip-time">${day(t0 + (i - 0.5) * step)} to ${day(t0 + (i + 0.5) * step)}</div>` +
      `<div>${a === null ? 'No readings' : `Readings ${fmt(a, 2)}–${fmt(b, 2)} ${d.unit}`}</div>` +
      (s.rug[i] ? `<div class="tip-flag">${s.rug[i]} hour${s.rug[i] === 1 ? '' : 's'} marked red</div>` : '');
    tip.style.display = 'block';
    const px = tlX(i, n) / TLW * r.width;
    tip.style.left = Math.max(0, px + 14 + tip.offsetWidth > r.width ? px - 14 - tip.offsetWidth : px + 14) + 'px';
  });
  svg.addEventListener('pointerleave', () => { tip.style.display = 'none'; line.style.display = 'none'; });
}

/* ---------- step 2: the criteria a reading is flagged by ---------- */
async function loadCriteria() {
  if ($('#criteria').dataset.done) return;
  const c = await api('/api/criteria');
  const P = c.params, pr = k => `${Math.round((c.priors[k] ?? 0.5) * 100)}%`;
  const ranges = c.ranges.map(r => `${niceVar(r.variable).replace(' (cloudiness)', '')} ${fmt(r.lo, 1)} to ${fmt(r.hi, 1)} ${r.unit}`.trim()).join('; ') ||
    'no limits are known for this dataset, so this check is off';
  const rows = [
    [CHECK.sentinel, `The logger wrote an error code (${c.sentinels.join(', ')}) instead of a reading.`, pr('sentinel')],
    [CHECK.impossible, `The value is outside what is physically possible: ${ranges}.`, pr('impossible')],
    [CHECK.flatline, `Exactly the same value for at least <strong>${P.flatline.min_run} hours</strong> in a row. Real calm periods still change in the last digit.`,
     `${pr('flatline')}; +15 points if the other stations kept changing, −15 if they were also still`],
    [CHECK.spike, `More than <strong>${fmt(P.spike.n_sigma)}×</strong> its usual spread (median absolute deviation) away from its own ${P.spike.window}-hour rolling median. ` +
      `A run of 3+ such hours that most other stations share is kept as a real river event (storm, snowmelt).`,
     `${pr('spike')}; higher for big departures the other stations don't share, lower when they do`],
    [CHECK.drift, `A step or slow trend of at least ${fmt(P.drift.min_offset)} units against the other stations, checked only where stations normally move together.`, pr('drift')],
  ];
  if (c.n_checks) rows.push([CHECK.learned + 's', `${c.n_checks} checks Claude designed from faults the built-in checks missed in past records.`,
    'its own hit rate on past records (30–85%)']);
  $('#criteria').innerHTML = `<div class="table-wrap"><table>
    <thead><tr><th>Check</th><th>Flags a reading when</th><th>Starting confidence it is an error</th></tr></thead>
    <tbody>${rows.map(r => `<tr><td class="nowrap"><strong>${r[0]}</strong></td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('')}</tbody></table></div>
    <p class="small muted" style="margin-top:10px">At ${Math.round(c.auto_confirm * 100)}% or more a flag is treated as an error without asking;
    at ${Math.round(c.auto_dismiss * 100)}% or less it is dismissed; everything in between waits for review in step 3.
    Your answers then make checks stricter where people keep turning them down, and move these confidences.</p>`;
  $('#criteria').dataset.done = '1';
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
    if (current === 'review') loadQueue();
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
  if (x.checks)                    bits.push(`${x.flagged.toLocaleString()} readings flagged by ${x.checks} extra checks`);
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
  const [d, st] = await Promise.all([api('/api/queue?limit=8'), api('/api/status')]);
  const a = st.answers || {};
  $('#rev-tiles').innerHTML = [
    tile('Waiting for you', d.total_open),
    tile('Answered by you', a.you || 0),
    ...(st.demo?.answer_key ? [tile('Answered from the record', a.record || 0, 'the technician\'s decisions')] : []),
    tile('Covered by stretch answers', a.stretch || 0),
    tile('Settled by memory', a.memory || 0, 'earlier answers and rules')
  ].join('');
  renderBatch(st.batch_size || 30);
  renderUpdate(st);
  renderSegments();
  renderDemo(st);

  if (st.status === 'running') {
    $('#review-cards').innerHTML =
      `<div class="panel empty"><strong>${st.message || 'Updating the timeline'}…</strong>
       <div class="small muted" style="margin-top:6px">This can take a minute.</div></div>`;
    clearTimeout(loadQueue._t);
    loadQueue._t = setTimeout(() => { if (current === 'review') loadQueue(); }, 1500);
    return;
  }
  if (st.status !== 'ready') {
    $('#review-cards').innerHTML =
      `<div class="panel empty">Run the checks in step 2 first.</div>`;
    return;
  }
  if (!d.points.length) {
    $('#review-cards').innerHTML =
      `<div class="panel empty"><strong>Nothing left to review.</strong>
       <div class="small muted" style="margin-top:6px">${st.update?.walk
         ? 'Every period has had its batch. Validate on the held-out part above to see how well it carries over.'
         : 'Every reading the system was unsure about has been decided.'}</div></div>`;
    return;
  }
  $('#review-cards').innerHTML = d.points.map(card).join('');
  $$('svg.chart[data-chart]').forEach(attachCrosshair);
}

/* How many readings a batch asks about. The queue refills as it runs low, so
   this is the size of a sitting, not a cap on what can be reviewed. */
function renderBatch(n) {
  $('#batch').innerHTML = '<span class="small muted">Questions per batch</span> ' +
    `<span class="seg-group" role="group" aria-label="Questions per batch">` +
    [10, 30, 50, 100].map(k => `<button class="seg ${k === n ? 'on' : ''}" aria-pressed="${k === n}"
      onclick="setBatch(${k})">${k}</button>`).join('') + '</span>';
}
window.setBatch = async n => { await post('/api/settings', {batch_size: n}); loadQueue(); };

/* ---------- updating the timeline after each batch ----------
   A finished batch applies itself to the rest of the timeline. This says how
   close the next update is, and what the last one changed, with examples to
   spot-check and a way to turn off any rule that went too far. */
function renderUpdate(st) {
  const u = st.update || {}, n = u.answers_since || 0, size = st.batch_size || 30;
  const busy = st.status !== 'ready';
  const WALK = [['', 'Whole timeline'], ['Q', 'By quarter'], ['M', 'By month']];
  $('#update-bar').innerHTML = st.status === 'idle' ? '' : `
    <span class="small muted">${n} of ${size} answers until the timeline updates</span>
    <button class="action small-btn" id="btn-update" ${busy || !n ? 'disabled' : ''}>Update now</button>
    <div class="spacer"></div>
    <span class="small muted">${u.walk && u.period ? `Reviewing ${u.period}` : 'Ask about'}</span>
    <span class="seg-group">${WALK.map(([k, label]) =>
      `<button class="seg ${k === (u.walk || '') ? 'on' : ''}" aria-pressed="${k === (u.walk || '')}"
        onclick="setWalk('${k}')">${label}</button>`).join('')}</span>`;
  const b = $('#btn-update');
  if (b) b.onclick = async () => { await post('/api/update'); loadQueue(); };
  $('#update-summary').innerHTML = u.last ? updateSummary(u.last, st) : '';
}
window.setWalk = async k => { await post('/api/settings', {walk: k}); loadQueue(); };

/* ---------- reviewing period by period, then validating ----------
   Each period is measured the moment it comes up, before anyone has answered
   about it: all it knows came from earlier periods, so this is a fair measure. */
const arrow = (a, b, f) => `${f(a)} → <strong>${f(b)}</strong>`;

async function renderSegments() {
  const d = await api('/api/segments');
  const count = n => (n ?? 0).toLocaleString();
  const STATUS = {reviewed: 'reviewed, stays as it is', current: 'under review', upcoming: 'updates after each batch'};
  const strip = d.segments.length ? `<div class="seg-strip" role="list" aria-label="Periods">${d.segments.map(s =>
    `<div class="seg-cell ${s.status}" role="listitem" title="${s.period}: ${STATUS[s.status]}. ${count(s.needs_review)} open flags, ${count(s.answers)} answered">${s.period.replace(/^20/, "'")}</div>`).join('')}</div>` : '';
  const rows = d.segments.filter(s => s.measured).map(s => {
    const a = s.measured.without_memory, b = s.measured.with_memory;
    const scored = !!b.score;
    return `<tr><td class="nowrap">${s.period}${s.measured.clean ? '' : ' *'}</td>
      <td class="num">${count(s.measured.answers)}</td>
      <td class="num">${arrow(a.needs_review, b.needs_review, count)}</td>
      ${scored ? `<td class="num">${arrow(a.score.fp, b.score.fp, count)}</td>
        <td class="num">${arrow(a.score.precision, b.score.precision, pct)}</td>
        <td class="num">${arrow(a.score.recall, b.score.recall, pct)}</td>` : ''}</tr>`;
  });
  const scored = d.segments.some(s => s.measured?.with_memory.score);
  const tainted = d.segments.some(s => s.measured && !s.measured.clean);
  const table = rows.length ? `<details ${d.frozen_until ? 'open' : ''}><summary>What each period looked like before anyone answered about it</summary>
    <div class="table-wrap"><table>
      <thead><tr><th>Period</th><th class="num">Answers so far</th><th class="num">Left for review, no memory → memory</th>
        ${scored ? `<th class="num">False alarms</th><th class="num">Precision</th><th class="num">Recall</th>` : ''}</tr></thead>
      <tbody>${rows.join('')}</tbody></table></div>
    <p class="small muted">Everything a period knows came from earlier periods, so this is a fair test of learning.
      ${tainted ? '* Memory already held answers from this period or later, so this row is not a fair test.' : ''}</p></details>` : '';
  $('#segments').innerHTML = strip + table + validationBlock(d);
  const b = $('#btn-validate');
  if (b) b.onclick = async () => { await post('/api/validate'); loadQueue(); };
}

function validationBlock(d) {
  const held = d.split.validation;
  if (!held) return `<p class="small muted seg-note">Nothing is held out for validation. Set a split in step 1 to have some.</p>`;
  const v = d.validation;
  const line = (name, f) => `<tr><td>${name}</td><td class="num">${f(v.without_memory)}</td><td class="num">${f(v.with_memory)}</td></tr>`;
  const count = n => (n ?? 0).toLocaleString();
  const table = v ? `<div class="table-wrap"><table>
      <thead><tr><th>${v.period[0]} to ${v.period[1]}</th><th class="num">Checks alone</th><th class="num">With ${count(v.answers)} answers</th></tr></thead>
      <tbody>
        ${line('Flagged', x => count(x.flagged))}
        ${line('Settled as errors', x => count(x.settled_error))}
        ${line('Dismissed', x => count(x.settled_fine))}
        ${line('Left for review', x => count(x.needs_review))}
        ${v.scored ? line('Precision', x => pct(x.score.precision)) + line('Recall', x => pct(x.score.recall)) +
          line('F1', x => pct(x.score.f1)) + line('False alarms', x => count(x.score.fp)) : ''}
      </tbody></table></div>
    ${v.scored ? '' : '<p class="small muted">No answer key, so this shows how the workload changed, not whether the decisions are right.</p>'}
    ${v.n_answers_inside ? `<div class="notice warn">${count(v.n_answers_inside)} answers in memory come from inside this period, so the result is flattering.</div>` : ''}
    ${v.looks > 1 ? `<p class="small muted">Run ${v.looks} times. Keep changing things until this looks good and it stops being a fair test.</p>` : ''}` : '';
  return `<div class="validate-box">
    <div class="row-between"><h3>Validation</h3>
      <button class="action ${d.finished ? 'primary' : ''}" id="btn-validate">${v ? 'Validate again' : 'Validate on the held-out part'}</button></div>
    <p class="small muted">Applies what was learned to data it has never asked about, read-only: nothing here goes into memory.
      Best run once, after the last period.</p>${table}</div>`;
}

function updateSummary(x, st) {
  const num = n => (n || 0).toLocaleString();
  const rule = (r, verb) => `<li>${r.statement}
    <span class="muted">(${verb}${r.n_settled ? `; decided ${num(r.n_settled)} readings` : ''})</span>
    <button class="action small-btn" onclick="ruleOff('${r.id}')">Turn off</button></li>`;
  const rules = [...x.rules_written.map(r => rule(r, 'new')), ...x.rules_used.map(r => rule(r, 'existing'))];
  const stricter = Object.entries(x.no_longer_flagged_by_check)
    .map(([k, v]) => `${CHECK[k] || k}: ${num(v)}`).join(' · ');
  return `<div class="update-summary">
    <h3>${x.n_answers ? `Your last ${x.n_answers} answers updated the timeline` : 'The timeline was updated'}</h3>
    ${st.update?.walk ? '<p class="small muted">Only later periods changed; periods already reviewed stay as they were.</p>' : ''}
    <div class="tiles">
      ${tile('Settled, no need to ask', num(x.settled_error + x.settled_fine), `${num(x.settled_error)} errors, ${num(x.settled_fine)} fine`)}
      ${tile('Now lean fine', num(x.leans_fine), 'were leaning error')}
      ${tile('Now lean error', num(x.leans_error), 'were leaning fine')}
      ${tile('No longer flagged', num(x.no_longer_flagged), stricter || 'no check got stricter')}
      ${tile('Re-scored, same lean', num(x.rescored))}
    </div>
    ${x.later || x.new_flags ? `<p class="small muted" style="margin-top:8px">${x.later ? `${num(x.later)} of these readings come later in the timeline than anything you answered. ` : ''}
      ${x.new_flags ? `${num(x.new_flags)} new flags appeared.` : ''}</p>` : ''}
    ${x.rules_error ? `<div class="notice warn">Rules were not written this time (${x.rules_error}); your answers are kept for the next batch.</div>` : ''}
    ${rules.length ? `<details open><summary>Rules behind this update</summary><ul class="small rule-list">${rules.join('')}</ul>
      ${x.rules_refused ? `<p class="small muted">${x.rules_refused} proposed rule(s) refused by the safety checks.</p>` : ''}</details>` : ''}
    ${x.examples.length ? `<details><summary>Spot-check what changed for you</summary><div class="table-wrap"><table>
      <thead><tr><th>Reading</th><th>Now</th><th>Because</th><th></th></tr></thead>
      <tbody>${x.examples.map(e => `<tr id="spot-${e.id}">
        <td>${niceVar(e.variable)} · ${e.station} · ${e.timestamp} · ${fmt(e.value, 2)} ${unit(e.variable)}</td>
        <td class="nowrap">${e.outcome === 'error' ? `<span class="badge critical">${e.settled ? 'Error' : 'Leans error'}</span>` : `<span class="badge good">${e.settled ? 'Fine' : 'Leans fine'}</span>`}</td>
        <td>${e.cause}</td>
        <td><button class="action small-btn" onclick="spotWrong('${e.id}','${e.outcome}')">That's wrong</button></td></tr>`).join('')}
      </tbody></table></div></details>` : ''}
  </div>`;
}
window.ruleOff = async id => {
  const r = await post('/api/rule_disabled', {id, disabled: true});
  flash(r.ok ? 'Rule turned off. Updating the timeline without it.' : 'Not changed: ' + (r.error || 'unknown error'));
  loadQueue();
};
window.spotWrong = async (id, outcome) => {
  const r = await post('/api/label', {id, label: outcome === 'error' ? 'normal' : 'anomaly',
    reason: 'Spot check: corrected what the system had decided.', scope: 'point'});
  if (!r.ok) { flash('Not saved: ' + (r.error || 'unknown error')); return; }
  $('#spot-' + id)?.remove();
  flash('Corrected. It counts as an answer.');
  if (r.updating) loadQueue();
};

/* ---------- demo: answers from the technician's record ----------
   A dataset that ships the technician's answer key can answer the questions
   itself -- the same simulated analyst the experiments use -- and every run
   and batch is scored against the key, so learning can be watched. */
function renderDemo(st) {
  const d = st.demo || {}, box = $('#demo');
  if (!d.answer_key) { box.style.display = 'none'; return; }
  box.style.display = '';
  $('#demo h3').textContent = d.autofill ? 'Demo: answer from the technician\'s record'
                                         : 'Demo: scored against the technician\'s record';
  const busy = st.status !== 'ready';
  $('#demo-controls').innerHTML = d.autofill
    ? `<button class="action primary" id="btn-autofill" ${busy ? 'disabled' : ''}>Answer this batch from the record</button>
       <span class="small muted">Then the timeline updates by itself${st.version?.llm ? ', with Claude writing rules from the answers (about $0.05 per batch)' : ''}.</span>`
    : `<span class="small muted">Answering from the record is off on test data, so its answers never reach memory.</span>`;
  if (d.autofill) $('#btn-autofill').onclick = autofill;
  $('#demo-progress').innerHTML = progressTable(st.progress || []);
}

function progressTable(rows) {
  if (!rows.length) return '';
  // Where it started, then the latest steps.
  const shown = rows.length > 7 ? [rows[0], null, ...rows.slice(-5)] : rows;
  const body = shown.map(x => x === null
    ? `<tr><td colspan="6" class="muted">… ${rows.length - 6} more steps</td></tr>`
    : `<tr><td>${x.event}</td>
      <td class="num">${x.answers.toLocaleString()}</td>
      <td class="num">${pct(x.precision)}</td><td class="num">${pct(x.recall)}</td>
      <td class="num">${x.fp.toLocaleString()}</td><td class="num">${x.needs_review.toLocaleString()}</td></tr>`).join('');
  return `<div class="table-wrap"><table>
    <thead><tr><th>After</th><th class="num">Answers in memory</th>
      <th class="num" title="Of the readings it treats as errors, the share the technician also marked">Precision</th>
      <th class="num" title="Of the readings the technician marked, the share it treats as errors">Recall</th>
      <th class="num" title="Readings it treats as errors that the technician accepted">False alarms</th>
      <th class="num">Left for review</th></tr></thead><tbody>${body}</tbody></table></div>
    <p class="small muted">Scored hour by hour against the technician's record of this same data.</p>`;
}

async function autofill() {
  $('#btn-autofill').disabled = true;
  $('#btn-autofill').textContent = 'Answering…';
  const r = await post('/api/autofill');
  if (!r.ok) { flash('Not answered: ' + (r.error || 'unknown error')); loadQueue(); return; }
  const head = `The record answered ${r.answered}: ${r.n_errors} error${r.n_errors === 1 ? '' : 's'}, ` +
    `${r.answered - r.n_errors} fine` + (r.skipped ? `; ${r.skipped} skipped, the record can't settle them` : '');
  $('#demo-result').innerHTML = `<details><summary>${head}. Show the answers</summary>
    <div class="table-wrap"><table>
      <thead><tr><th>Reading</th><th>Check</th><th>Answer</th><th>What the technician did</th></tr></thead>
      <tbody>${r.answers.map(a => `<tr>
        <td>${niceVar(a.variable)} · ${a.station} · ${a.timestamp}</td><td class="nowrap">${CHECK[a.detector] || a.detector}</td>
        <td class="nowrap">${a.label === 'anomaly' ? '<span class="badge critical">Error</span>' : '<span class="badge good">Fine</span>'}</td>
        <td>${a.reason}</td></tr>`).join('')}</tbody></table></div></details>`;
  flash(head + (r.propagated ? `. ${r.propagated.toLocaleString()} similar readings re-scored.` : '.'));
  loadQueue();
}


function severity(p) {
  const c = p.confidence ?? 0.5;
  if (c >= 0.85) return ['critical', 'Almost certainly an error'];
  if (c >= 0.6)  return ['warning',  'Probably an error'];
  if (c >= 0.4)  return ['warning',  'Unclear — needs your judgement'];
  return ['good', 'Probably a real reading'];
}

/* The evidence in one line: the number that raised the flag, and whether the
   other stations back it up. The full reasoning sits behind "Details". */
function summary(p) {
  const e = p.evidence || {}, u = unit(p.variable), name = niceVar(p.variable).toLowerCase();
  const n = (x, d = 2) => `${fmt(x, d)} ${u}`.trim();
  const parts = [];
  if (p.detector === 'learned')
    return `Extra check “${e.check_name}” flags readings when ${e.check_description}. ` +
      `On the years it was designed on, <strong>${pct(e.check_precision)}</strong> of its flags were real faults.`;
  if (p.detector === 'sentinel')
    parts.push(`The logger wrote an error code (<strong>${fmt(p.value, 0)}</strong>) instead of a reading.`);
  else if (e.out_of_range)
    parts.push(`<strong>${n(p.value)}</strong> is outside what is physically possible for ${name}.`);
  else if (p.detector === 'flatline') {
    const L = p.run_length, own = e.own_typical_change, bh = e.baseline_hours || L;
    const when = e.baseline_scope === 'season' ? 'at this time of year it' : 'it';
    parts.push(`Stuck at <strong>${n(p.value)}</strong> for <strong>${L} hours</strong>` +
      (own != null ? `; ${when} normally changes about ${n(own)} in ${bh} hours.` : '.'));
  } else if (e.local_median != null && p.value != null && e.usual_variation) {
    const gap = Math.abs(p.value - e.local_median), dir = p.value > e.local_median ? 'above' : 'below';
    parts.push(`<strong>${n(gap)} ${dir}</strong> normal (${n(e.local_median)}), ` +
      `<strong>${fmt(gap / e.usual_variation, 1)}×</strong> its usual ±${n(e.usual_variation, e.usual_variation < 1 ? 3 : 1)}.`);
  }
  parts.push(peerSummary(p));
  return parts.filter(Boolean).join(' ');
}

function peerSummary(p) {
  const e = p.evidence || {};
  if (p.detector === 'sentinel' || e.out_of_range) return '';
  if (!e.peers_informative) return 'Other stations aren\'t a reliable comparison here.';
  if (p.detector === 'flatline') {
    const ch = e.peer_change_during_run, pt = e.peer_typical_change;
    if (ch == null || !pt) return '';
    return ch >= 0.5 * pt ? 'The other stations kept changing as usual, which points to a stuck sensor.'
         : ch <= 0.25 * pt ? 'The whole river was unusually still, so a calm period is plausible.' : '';
  }
  const z = e.network_residual_z;
  if (z == null) return '';
  return Math.abs(z) <= 1.5 ? 'The other stations changed too, so this may be a real river event.'
                            : 'The other stations did not change, which points to this station.';
}

/* Evidence in plain language. Every statement names the number behind it, so a
   reviewer can check the claim rather than trust it. */
function reasons(p) {
  const e = p.evidence || {}, out = [];
  const u = unit(p.variable), name = niceVar(p.variable).toLowerCase();
  const v = p.value, normal = e.local_median, usual = e.usual_variation;
  const n = (x, d = 2) => `${fmt(x, d)} ${u}`.trim();

  if (p.detector === 'learned') {
    out.push(`Raised by an extra check designed from faults the built-in checks missed in past records: ${e.check_description}.`);
    if (e.check_rationale) out.push(`Why it was designed: ${e.check_rationale}`);
    out.push(`Designed by ${e.check_author}. On the years it was designed on, ${pct(e.check_precision)} of its flags were real faults.`);
    return out;
  }
  if (e.out_of_range)
    out.push(`This value is outside what is physically possible for ${name}.`);

  if (p.detector === 'flatline') {
    // Judged on stillness, against like-for-like baselines over the same
    // number of hours.
    const L = p.run_length, own = e.own_typical_change, bh = e.baseline_hours || L;
    const season = e.baseline_scope === 'season'
      ? 'Within a month either side (the stretch itself left out)' : 'Across the whole record';
    out.push(`The sensor reported exactly <strong>${n(v)}</strong> for <strong>${L} hours</strong> in a row` +
      (own != null ? `. ${season}, this gauge typically changes by about <strong>${n(own)}</strong> over ${bh} hours.` : '.'));
    if (normal !== null && normal !== undefined)
      out.push(`The value itself is ordinary for this time (normal here is about ${n(normal)}) — ` +
               `what is unusual is that it never changed.`);
    const ch = e.peer_change_during_run, pt = e.peer_typical_change;
    if (!e.peers_informative) {
      out.push(`The other stations are <strong>not a reliable comparison</strong> for ${name} here — they usually ` +
               `don't rise and fall with this one (measured agreement ${fmt(e.peer_agreement, 2)}; 0.4 or more counts as reliable). ` +
               `This call rests on the station's own history.`);
    } else if (ch !== null && ch !== undefined && pt) {
      const cmp = `the other stations changed by <strong>${n(ch)}</strong>; over ${e.peer_baseline_hours || bh} hours they typically change by about ${n(pt)} (whole record)`;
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
  const u = unit(p.variable), s = p.series || {};
  const stretch = p.stretch && p.stretch.run_length > 1;
  const v = viewOf(p.id);
  return `
  <div class="panel" id="card-${p.id}">
    <div class="review-head">
      <span class="reading">${fmt(p.value, 2)} <span class="muted small">${u}</span></span>
      <span class="small">${niceVar(p.variable)} · ${s.station_name || p.sensor_id} · ${p.timestamp.slice(0, 16)}</span>
      <div class="spacer"></div>
      <span class="badge warning">${CHECK[p.detector] || p.detector}</span>
      <span class="badge ${tone}">${toneLabel}</span>
    </div>
    <p class="why-line">${summary(p)}</p>
    <details class="why-more"><summary>Details</summary>
      <ul>${reasons(p).map(r => `<li>${r}</li>`).join('')}</ul></details>

    <div class="chart-bar">
      <span class="seg-group" role="group" aria-label="Zoom">${VIEWS.map(([k, label]) =>
        `<button class="seg ${k === v ? 'on' : ''}" data-view="${k}" aria-pressed="${k === v}"
          onclick="zoom('${p.id}','${k}')">${label}</button>`).join('')}</span>
      ${legend(p)}
    </div>
    <div class="chartwrap">${chart(p)}<div class="tip" role="status" aria-live="polite"></div></div>
    <div class="hint">Hover to read values${stretch ? ' · drag across the bracketed stretch to mark only its bad part' : ''}.</div>

    ${stretchChoice(p)}
    <input class="reason" id="why-${p.id}" type="text"
      placeholder="Reason, kept and reused: e.g. 'storm on the 12th', 'sensor cleaned that day'">
    ${stretch ? `<div class="mark-result" id="mark-result-${p.id}" style="display:none">
      <span class="small" id="mark-text-${p.id}"></span>
      <button class="action danger" onclick="saveMark('${p.id}')">Save marking</button>
      <button class="action" onclick="clearMark('${p.id}')">Clear</button>
    </div>` : ''}
    <div class="decide">
      <button class="action danger" title="Marks it for repair" onclick="decide('${p.id}','anomaly')">It's an error</button>
      <button class="action primary" title="Keeps the original reading" onclick="decide('${p.id}','normal')">It's fine</button>
    </div>
  </div>`;
}

/* When the reading is one of a run, the answer can cover the run. The scope is
   explicit, never implied; unticking answers for this one reading only. */
function stretchChoice(p) {
  const st = p.stretch || {};
  if (!(st.run_length > 1)) return '';
  const u = unit(p.variable);
  const what = p.detector === 'flatline' && st.run_distinct_values?.length === 1
    ? `stuck at ${fmt(st.run_distinct_values[0], 2)} ${u}`
    : `flagged as ${(CHECK[p.detector] || p.detector).toLowerCase()}`;
  const decided = st.run_n_decided > 0 ? `; ${st.run_n_decided} already answered, kept` : '';
  return `<label class="check stretch-line" title="Untick to answer for this one reading only">
    <input type="checkbox" id="stretch-${p.id}" checked>
    <span>Apply my answer to all <strong>${st.run_length}</strong> readings ${what}
    (${st.run_start.slice(5, 16)} to ${st.run_end.slice(5, 16)}${decided})</span></label>`;
}

function legend(p) {
  const s = p.series || {};
  const nOther = (s.flagged || []).filter(Boolean).length - 1;
  const names = (s.peer_names || []).join(', ');
  return `<div class="legend">
    <span class="key"><span class="swatch" style="background:var(--series-1)"></span>${s.station_name || 'This station'}</span>
    ${names ? `<span class="key" title="Median of: ${names}"><span class="swatch" style="height:0;border-top:2px dashed var(--peers)"></span>Other stations${s.peers_informative ? '' : ' (context only)'}</span>` : ''}
    <span class="key"><span class="dot" style="background:var(--critical)"></span>This reading</span>
    ${nOther > 0 ? `<span class="key" title="${nOther} other readings in view are also flagged; each is a separate finding"><svg width="10" height="12" aria-hidden="true"><line x1="5" y1="2" x2="5" y2="10" stroke="var(--text-secondary)" stroke-width="1.5"/></svg>Other flags</span>` : ''}
    ${(s.in_segment || []).some(Boolean) ? `<span class="key" title="A period being checked separately for gauge drift (listed in step 2)"><span class="swatch" style="width:12px;height:10px;background:var(--text-secondary);opacity:.25"></span>Drift check</span>` : ''}
  </div>`;
}

/* ---------- zoom ---------- */
const VIEWS = [['close', 'Close-up'], ['1d', '1 day'], ['6d', '6 days'], ['3w', '3 weeks']];
const VIEW = {};                                   // card id -> chosen view
const viewOf = id => VIEW[id] || '6d';

/* The hours on screen for a card: a window around the reading, or, in
   close-up, the stretch with some margin either side. */
function windowOf(p) {
  const s = p.series, n = s.t.length, st = p.stretch || {};
  let fi = s.t.indexOf(s.focus);
  if (fi < 0) fi = Math.floor(n / 2);
  const v = viewOf(p.id);
  let i0, i1;
  if (v === 'close') {
    let a = fi, b = fi;
    if (st.run_length > 1) {
      const ra = s.t.indexOf(st.run_start.slice(0, 16)), rb = s.t.indexOf(st.run_end.slice(0, 16));
      a = ra >= 0 ? ra : 0; b = rb >= 0 ? rb : n - 1;
    }
    const pad = Math.max(4, Math.round((b - a + 1) * 0.6));
    i0 = a - pad; i1 = b + pad;
  } else {
    const half = {'1d': 12, '6d': 72, '3w': 252}[v];
    i0 = fi - half; i1 = fi + half;
  }
  return [Math.max(0, i0), Math.min(n - 1, i1)];
}

window.zoom = (id, v) => {
  VIEW[id] = v;
  const g = CHARTS[id], card = $('#card-' + id);
  if (!g || !card) return;
  card.querySelector('.chartwrap').innerHTML =
    chart(g.p) + '<div class="tip" role="status" aria-live="polite"></div>';
  attachCrosshair(card.querySelector('svg.chart'));
  card.querySelectorAll('.chart-bar .seg').forEach(b => {
    const on = b.dataset.view === v;
    b.classList.toggle('on', on); b.setAttribute('aria-pressed', on);
  });
  const m = MARKS[id];
  if (m) drawMark(id, g.p.series.t.indexOf(m.start), g.p.series.t.indexOf(m.end));
};

/* One series plus a peer reference, over the hours in view. Robust y-scale,
   refitted to what is visible: a single extreme value must not flatten the
   shape the analyst is being asked to judge. */
function chart(p) {
  const s = p.series;
  if (!s || !s.t || !s.t.length) return '<div class="muted small">No surrounding data available.</div>';
  const W = 900, H = 240, P = 48;
  const TOP = 24;             // room for the "this reading" callout
  const AXIS = H - 52;        // plot bottom; below it: ticks, bracket, dates
  const [i0, i1] = windowOf(p), span = Math.max(1, i1 - i0);
  const n = s.t.length;
  const all = [...s.v.slice(i0, i1 + 1), ...s.peers.slice(i0, i1 + 1)].filter(x => x !== null);
  if (!all.length) return '<div class="muted small">No values in this window.</div>';
  const sorted = [...all].sort((a, b) => a - b);
  const q = f => sorted[Math.max(0, Math.min(sorted.length - 1, Math.floor(f * (sorted.length - 1))))];
  let lo = q(0.02), hi = q(0.98);
  if (hi - lo < 1e-9) { lo = Math.min(...all); hi = Math.max(...all); }
  if (hi - lo < 1e-9) hi = lo + 1;
  const pad = (hi - lo) * 0.15; lo -= pad; hi += pad;
  const X = i => P + ((i - i0) / span) * (W - P - 12);
  const Y = v => AXIS - ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (AXIS - TOP);
  const range = f => { const out = []; for (let i = i0; i <= i1; i++) out.push(f(i)); return out; };
  const line = arr => { let d = '', pen = false;
    for (let i = i0; i <= i1; i++) { const v = arr[i];
      if (v === null) { pen = false; continue; }
      d += (pen ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1) + ' '; pen = true; }
    return d; };
  const fi = s.t.indexOf(s.focus);

  // Drift periods: shaded background, behind everything.
  let bands = '', k = i0;
  const seg = s.in_segment || [];
  while (k <= i1) {
    if (seg[k]) { let j = k; while (j <= i1 && seg[j]) j++;
      bands += `<rect x="${X(k).toFixed(1)}" y="${TOP}" width="${Math.max(2, X(j - 1) - X(k)).toFixed(1)}"
        height="${(AXIS - TOP).toFixed(1)}" fill="var(--text-secondary)" opacity="0.10"/>`;
      k = j; } else k++;
  }

  // Other flagged readings are ticks under the axis, not dots on the line: on
  // a stuck sensor they share the focus reading's value and would look alike.
  const ticks = range(i => s.flagged[i] && i !== fi
    ? `<line x1="${X(i).toFixed(1)}" y1="${AXIS + 4}" x2="${X(i).toFixed(1)}" y2="${AXIS + 10}"
         stroke="var(--text-secondary)" stroke-width="1.5"/>` : '').join('');

  // Zoomed in far enough to tell hours apart: show each reading.
  const dots = span <= 60 ? range(i => s.v[i] === null || i === fi ? '' :
    `<circle cx="${X(i).toFixed(1)}" cy="${Y(s.v[i]).toFixed(1)}" r="2.2" fill="var(--series-1)"/>`).join('') : '';

  // The stretch, bracketed: what "apply to all" covers and what can be marked.
  let bracket = '', ra = null, rb = null;
  const st = p.stretch || {};
  if (st.run_length > 1) {
    const a = s.t.indexOf(st.run_start.slice(0, 16)), b = s.t.indexOf(st.run_end.slice(0, 16));
    ra = a >= 0 ? a : 0; rb = b >= 0 ? b : n - 1;
    const va = Math.max(ra, i0), vb = Math.min(rb, i1);
    if (va <= vb) {
      const xa = X(va), xb = X(vb), yb = AXIS + 20;
      bracket = `<path d="M${xa.toFixed(1)} ${yb - 5} V${yb} H${xb.toFixed(1)} V${yb - 5}"
          fill="none" stroke="var(--text-primary)" stroke-width="1.5"/>
        <text x="${((xa + xb) / 2).toFixed(1)}" y="${yb + 14}" font-size="11" text-anchor="middle"
          fill="var(--text-primary)">stretch · ${st.run_length} readings</text>`;
    }
  }

  // The one reading being decided: the only large mark on the line.
  const focus = fi >= i0 && fi <= i1 && s.v[fi] !== null
    ? `<line x1="${X(fi).toFixed(1)}" y1="${TOP - 4}" x2="${X(fi).toFixed(1)}" y2="${AXIS}"
         stroke="var(--critical)" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.75"/>
       <circle cx="${X(fi).toFixed(1)}" cy="${Y(s.v[fi]).toFixed(1)}" r="6"
         fill="var(--critical)" stroke="var(--surface)" stroke-width="2"/>
       <text x="${X(fi).toFixed(1)}" y="${TOP - 10}" font-size="11" font-weight="600"
         text-anchor="middle" fill="var(--critical)">${s.focus.slice(11)}</text>` : '';

  // Geometry for the crosshair and marking, in whole-series hour indices.
  CHARTS[p.id] = {p, s, W, P, n, TOP, AXIS, X, Y, fi, ra, rb, i0, i1};

  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" tabindex="0" data-chart="${p.id}"
      aria-label="Readings around the reading being decided, with other stations for comparison. Use the left and right arrow keys to read exact values.">
    ${bands}
    <rect class="mark" x="0" y="${TOP}" width="0" height="${(AXIS - TOP).toFixed(1)}" style="display:none" pointer-events="none"/>
    <line x1="${P}" y1="${AXIS}" x2="${W - 12}" y2="${AXIS}" stroke="var(--line-strong)"/>
    <path d="${line(s.peers)}" fill="none" stroke="var(--peers)" stroke-width="${s.peers_informative ? 2 : 1.25}" stroke-dasharray="5 4" opacity="${s.peers_informative ? 1 : .55}"/>
    <path d="${line(s.v)}" fill="none" stroke="var(--series-1)" stroke-width="2"/>
    ${dots}${ticks}${bracket}${focus}
    <text x="${P - 6}" y="${TOP + 4}" font-size="11" text-anchor="end" fill="var(--text-secondary)">${fmt(hi, 1)}</text>
    <text x="${P - 6}" y="${AXIS}" font-size="11" text-anchor="end" fill="var(--text-secondary)">${fmt(lo, 1)}</text>
    <text x="${P}" y="${H - 4}" font-size="11" fill="var(--text-secondary)">${s.t[i0]}</text>
    <text x="${W - 12}" y="${H - 4}" font-size="11" fill="var(--text-secondary)" text-anchor="end">${s.t[i1]}</text>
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
  let idx = g.fi >= g.i0 && g.fi <= g.i1 ? g.fi : Math.floor((g.i0 + g.i1) / 2);

  const show = i => {
    idx = Math.max(g.i0, Math.min(g.i1, i));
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
    return Math.round(g.i0 + (x - g.P) / (g.W - g.P - 12) * (g.i1 - g.i0));
  };

  // Marking part of a stretch: drag across the chart, or press Enter at one
  // end, move with the arrow keys, and press Enter at the other. Only the
  // bracketed stretch can be marked, because only its readings get an answer.
  const canMark = g.ra !== null;
  let dragFrom = null, keyFrom = null;
  const markBetween = (i, j) => {
    const a = Math.max(Math.min(i, j), g.ra, g.i0), b = Math.min(Math.max(i, j), g.rb, g.i1);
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
      flash('Only the bracketed stretch, where it is in view, can be marked.');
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
    else if (e.key === 'Home') { move(g.i0); e.preventDefault(); }
    else if (e.key === 'End') { move(g.i1); e.preventDefault(); }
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
  // Only what is on screen counts: the in-view part of the stretch is answered,
  // anything of it outside the view stays undecided rather than called fine.
  const va = Math.max(g.ra, g.i0), vb = Math.min(g.rb, g.i1);
  a = Math.max(a, va); b = Math.min(b, vb);
  if (a < 0 || b < 0 || a > b) { clearMark(id); return; }
  const half = (g.W - g.P - 12) / Math.max(1, g.i1 - g.i0) / 2;
  const rect = svg.querySelector('.mark');
  rect.setAttribute('x', (g.X(a) - half).toFixed(1));
  rect.setAttribute('width', (g.X(b) - g.X(a) + 2 * half).toFixed(1));
  rect.style.display = '';
  MARKS[id] = {start: g.s.t[a], end: g.s.t[b], view_start: g.s.t[va], view_end: g.s.t[vb]};
  const total = vb - va + 1, rest = total - (b - a + 1);
  const unseen = (g.p.stretch.run_length || total) - total;
  $('#mark-text-' + id).innerHTML =
    `Marked <strong>${g.s.t[a].slice(5)} to ${g.s.t[b].slice(5)}</strong>: ` +
    `${b - a + 1} reading${b > a ? 's' : ''} saved as <strong>errors</strong>` +
    (rest ? `, ${rest} as <strong>fine</strong>` : '') +
    (unseen > 0 ? `; ${unseen} out of view stay undecided.` : '.');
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
  flash(parts.join(' ') + (r.updating ? ' Batch done: updating the timeline.' : ''));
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
  flash(parts.join(' ') + (r.updating ? ' Batch done: updating the timeline.' : ''));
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

  const ck = m.checks || [];
  $('#mem-checks').innerHTML = ck.length
    ? ck.map(c => `<div style="padding:8px 0;border-bottom:1px solid var(--line)">
        <div><strong>${c.name}</strong>: flags ${c.description}</div>
        <div class="small muted">${c.rationale ? c.rationale + ' · ' : ''}designed by ${c.author} ·
          on past records ${pct(c.track_record.precision)} of its flags were real faults
          (${(c.track_record.catches || 0).toLocaleString()} faults caught)</div></div>`).join('')
    : '<p class="muted small">None loaded. Start the app with <code>--checks</code> and a folder of checks.</p>';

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
        ${r.disabled ? '<strong>turned off</strong>' : `${r.confidence} confidence`} · upheld ${r.n_supporting}× · from answers by ${r.author || 'unknown'}
        <button class="action small-btn" onclick="ruleToggle('${r.id}', ${!r.disabled})">${r.disabled ? 'Turn on' : 'Turn off'}</button></div></div>`).join('')
    : '<p class="muted small">No rules yet.</p>';
}

window.ruleToggle = async (id, off) => {
  const r = await post('/api/rule_disabled', {id, disabled: off});
  flash(r.ok ? `Rule turned ${off ? 'off' : 'on'}.${r.updating ? ' Updating the timeline.' : ''}` : 'Not changed: ' + (r.error || 'unknown error'));
  loadMemory();
};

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
