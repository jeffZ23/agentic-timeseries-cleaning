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
  $('#review-menu')?.removeAttribute('open');
  window.scrollTo(0, 0);
  if (view === 'overview') loadOverview();
  if (view === 'run')      loadCriteria();
  if (view === 'review')   loadQueue();
  if (view === 'validate') loadValidate();
  if (view === 'memory')   loadMemory();
  refreshNav();
}
window.show = show;
$$('nav.steps button').forEach(b => b.onclick = () => show(b.dataset.view));

/* The rail says where everything stands, so the next step is never a guess. */
async function refreshNav(s) {
  s = s || await api('/api/status');
  applyStatus(s);
  const u = s.update || {}, sum = s.summary || {}, a = s.answers || {};
  const answered = (a.you || 0) + (a.record || 0) + (a.memory || 0);
  $('#nav-run').textContent = s.status === 'running' ? (s.message || 'Working…')
    : sum.n_points ? `${sum.n_points.toLocaleString()} flags` : 'Not run yet';
  $('#nav-review').textContent = !sum.n_points ? ''
    : u.walk ? (u.period ? `${u.period} · ${u.answers_since} of ${s.batch_size}` : 'All periods done')
             : `${u.answers_since} of ${s.batch_size}`;
  $('#nav-memory').textContent = answered ? `${answered.toLocaleString()} answer${answered === 1 ? '' : 's'}` : '';
  $('[data-view=run]').classList.toggle('done', !!sum.n_points);
  $('[data-view=review]').classList.toggle('done', !!sum.n_points && !!u.walk && !u.period);
  $('#busy-bar').hidden = s.status !== 'running';
  return s;
}

function setTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('theme', t); } catch (e) {}
}
try { const t = localStorage.getItem('theme'); if (t) document.documentElement.dataset.theme = t; } catch (e) {}
$('#theme-toggle').onclick = () => {
  const dark = getComputedStyle(document.documentElement).colorScheme.includes('dark');
  setTheme(dark ? 'light' : 'dark');
  if (current === 'validate') loadValidate();
};

/* ---------- 1. data ---------- */
async function loadOverview() {
  const d = await api('/api/overview');
  if (!d.loaded) {
    $('#ov-source').innerHTML = `<span class="notice err">${esc(d.error || 'No dataset found.')}</span>`;
    return;
  }
  const name = d.river || 'Your data';
  $('#ov-title').textContent = name;
  $('#dataset-chip').textContent = name;
  $('#ov-source').textContent = `${d.source}. ${d.ground_truth ? 'Includes an answer key.' : 'No answer key: your judgement is the reference.'}`;

  const totalMissing = d.variables.reduce((a, v) => a + v.missing * v.n, 0) /
                       Math.max(1, d.variables.reduce((a, v) => a + v.n, 0));
  $('#ov-tiles').innerHTML = [
    tile('Readings', d.n_rows.toLocaleString()),
    tile('Stations', d.gauges.length),
    tile('Measurements', d.variables.length),
    tile('Missing', pct(totalMissing)),
  ].join('');
  $('#nav-overview').textContent = `${d.period[0].slice(0, 4)}–${d.period[1].slice(0, 4)}`;
  loadTimeline();
  loadSplit(d);

  $('#ov-gauges tbody').innerHTML = d.gauges.map(g => `
    <tr><td><strong>${esc(g.name)}</strong></td>
    <td>${esc(g.position) || '—'}</td>
    <td class="small">${g.variables.map(niceVar).map(esc).join(', ')}</td>
    <td class="num">${pct(g.coverage)}</td></tr>`).join('');

  $('#ov-vars tbody').innerHTML = d.variables.map(v => `
    <tr><td>${esc(niceVar(v.variable))} <span class="muted small">${unit(v.variable)}</span></td>
    <td class="num">${v.n.toLocaleString()}</td><td class="num">${pct(v.missing)}</td>
    <td class="num">${fmt(v.min, 2)}</td><td class="num">${fmt(v.max, 2)}</td></tr>`).join('');
}

/* ---------- training and validation ----------
   Chronological: the holdout comes after what is learned from, as new data will.
   The boundary is dragged along whole quarters. Questions only come from
   training; the holdout is untouched until validation. */
const day = t => t ? t.slice(0, 10) : '';
const iso = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
const asDate = t => { const [y, m, dd] = day(t).split('-').map(Number); return new Date(y, m - 1, dd); };

function quarterStarts(start, end) {
  const a = asDate(start), b = asDate(end), out = [];
  const c = new Date(a.getFullYear(), a.getMonth() - a.getMonth() % 3 + 3, 1);
  while (c < b) { out.push(iso(c)); c.setMonth(c.getMonth() + 3); }
  return out;
}

const countQuarters = (a, b) => Math.max(1, Math.round((asDate(b) - asDate(a)) / (91.31 * 864e5)));

/* Draws the bar in `box` and calls onChange(cut) with the date training stops,
   or null when nothing is held out. */
function splitSlider(box, {start, end, cut, separate, onChange}) {
  const stops = quarterStarts(start, end);
  if (cut && !stops.includes(day(cut))) { stops.push(day(cut)); stops.sort(); }
  const last = stops.length;             // the far end: hold out nothing
  let i = cut ? stops.indexOf(day(cut)) : last;
  const span = asDate(end) - asDate(start);
  const at = k => k >= last || span <= 0 ? 100 : (asDate(stops[k]) - asDate(start)) / span * 100;
  const fixed = separate || !stops.length;
  const label = () => {
    const c = i < last ? stops[i] : null;
    const train = c ? countQuarters(start, c) : countQuarters(start, end);
    return {c, train, val: c ? countQuarters(c, end) : 0};
  };
  box.innerHTML = `<div class="split-bar ${fixed ? '' : 'can-drag'}">
      <div class="split-part split-train"></div><div class="split-part split-val"></div>
      ${fixed ? '' : '<div class="split-handle" role="slider" tabindex="0" aria-label="Where training ends"></div>'}
    </div><div class="split-dates"><span>${day(start)}</span><span class="split-cut"></span><span>${day(end)}</span></div>`;
  const bar = box.querySelector('.split-bar'), train = box.querySelector('.split-train');
  const val = box.querySelector('.split-val'), handle = box.querySelector('.split-handle');
  const draw = () => {
    const {c, train: t, val: v} = label(), x = at(i);
    train.style.width = x + '%';
    train.innerHTML = `<b>Training</b><span>${t} quarter${t === 1 ? '' : 's'}, you label these</span>`;
    val.style.display = c ? '' : 'none';
    val.innerHTML = c ? `<b>Validation</b><span>${v} quarter${v === 1 ? '' : 's'}, held out</span>` : '';
    box.querySelector('.split-cut').textContent = c || '';
    if (handle) {
      handle.style.left = x + '%';
      handle.setAttribute('aria-valuetext', c ? `Training ends ${c}, ${v} quarters held out` : 'Nothing held out');
      handle.setAttribute('aria-valuenow', i); handle.setAttribute('aria-valuemin', 1); handle.setAttribute('aria-valuemax', last);
    }
  };
  draw();
  if (fixed) return;
  const move = k => {
    k = Math.max(0, Math.min(last, k));
    if (k === i) return;
    i = k; draw(); onChange(label().c);
  };
  const nearest = clientX => {
    const r = bar.getBoundingClientRect(), x = (clientX - r.left) / r.width * 100;
    let best = 0, gap = Infinity;
    for (let k = 0; k <= last; k++) { const g = Math.abs(at(k) - x); if (g < gap) { gap = g; best = k; } }
    return best;
  };
  bar.addEventListener('pointerdown', e => { bar.setPointerCapture(e.pointerId); bar._drag = true; move(nearest(e.clientX)); });
  bar.addEventListener('pointermove', e => { if (bar._drag) move(nearest(e.clientX)); });
  bar.addEventListener('pointerup', () => { bar._drag = false; });
  handle.addEventListener('keydown', e => {
    if (e.key === 'ArrowLeft') { move(i - 1); e.preventDefault(); }
    if (e.key === 'ArrowRight') { move(i + 1); e.preventDefault(); }
  });
}

const noteList = (reasons, warnings) =>
  (reasons || []).map(r => `<p class="small muted">${esc(r)}</p>`).join('') +
  (warnings || []).map(w => `<div class="notice warn">${esc(w)}</div>`).join('');

async function loadSplit(o) {
  const s = await api('/api/split'), v = s.validation;
  const from = s.train_start || o.period[0], end = v?.separate ? (s.train_end || o.period[1]) : o.period[1];
  const original = v && !v.separate ? v.start : (s.train_end || null);
  $('#split').innerHTML = `<div id="split-slider"></div>
    <div class="split-notes">${v?.separate ? `<p class="small muted">Validation lives in its own folder: <code>${esc(v.source)}</code></p>` : ''}
    ${noteList(s.reasons, s.warnings)}</div>
    <div class="split-apply" id="split-apply" hidden>
      <button class="action primary small-btn" id="split-go">Apply</button>
      <span>Restarts the quarters. Answers stay in memory.</span></div>`;
  $('#split-panel .panel-head span').style.display = v?.separate ? 'none' : '';
  let chosen = original;
  splitSlider($('#split-slider'), {start: from, end, cut: original, separate: v?.separate, onChange: c => {
    chosen = c;
    $('#split-apply').hidden = day(c) === day(original);
  }});
  $('#split-go').onclick = async () => {
    const r = await post('/api/split', {train_start: from, train_end: chosen});
    if (!r.ok) { flash('Not changed: ' + (r.error || 'unknown error')); return; }
    location.reload();
  };
}

/* ---------- uploading a new dataset ---------- */
const UP = {};

$('#upload-btn').onclick = () => $('#upload-file').click();
$('#upload-file').onchange = e => { if (e.target.files[0]) sendUpload(e.target.files[0]); e.target.value = ''; };

let dragDepth = 0;
const hasFile = e => [...(e.dataTransfer?.types || [])].includes('Files');
addEventListener('dragenter', e => { if (hasFile(e)) { dragDepth++; $('#drop-veil').hidden = false; e.preventDefault(); } });
addEventListener('dragover', e => { if (hasFile(e)) e.preventDefault(); });
addEventListener('dragleave', e => { if (hasFile(e) && --dragDepth <= 0) { dragDepth = 0; $('#drop-veil').hidden = true; } });
addEventListener('drop', e => {
  if (!hasFile(e)) return;
  e.preventDefault(); dragDepth = 0; $('#drop-veil').hidden = true;
  if (e.dataTransfer.files[0]) sendUpload(e.dataTransfer.files[0]);
});

async function sendUpload(file) {
  const dlg = $('#upload-dialog');
  $('#upload-flow').innerHTML = `<div class="empty"><div class="spinner"></div>Reading ${esc(file.name)}…</div>`;
  if (!dlg.open) dlg.showModal();
  const d = await api('/api/upload?name=' + encodeURIComponent(file.name),
                      {method: 'POST', headers: {'Content-Type': 'text/csv'}, body: file});
  if (!d.columns?.length) {
    $('#upload-flow').innerHTML = `<div class="upload-box"><h2>${esc(file.name)}</h2><div class="notice err">${esc(d.error || 'This file could not be read.')}</div></div>`;
    return;
  }
  Object.assign(UP, {id: d.id, name: d.name});
  renderUpload(d);
}

function renderUpload(d) {
  UP.mapping = d.mapping;
  const m = d.mapping, s = d.split;
  UP.cut = s?.train_end || null;
  const pick = (role, label, optional) => `<label>${label}
    <select data-role="${role}"><option value="">${optional}</option>
    ${d.columns.map(c => `<option value="${esc(c)}" ${c === m[role] ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></label>`;
  const wide = !m.value;
  const llm = $('#version-chip').classList.contains('llm');
  $('#upload-flow').innerHTML = `<div class="upload-box">
    <h2>${esc(UP.name)}</h2>
    <div class="upload-map">
      ${pick('timestamp', 'Date and time', 'Choose…')}
      ${pick('site', 'Station', 'One station')}
      ${pick('value', 'Reading', 'Each numeric column')}
      ${wide ? '' : pick('variable', 'Measurement', 'One measurement')}
      ${wide ? `<label>Those columns are
        <select data-role="columns_are">
          <option value="measurements" ${m.columns_are !== 'stations' ? 'selected' : ''}>Measurements</option>
          <option value="stations" ${m.columns_are === 'stations' ? 'selected' : ''}>Stations</option>
        </select></label>` : ''}
      ${pick('label', 'Answer key', 'None')}
    </div>
    <div class="table-wrap"><table class="upload-preview"><thead><tr>${d.columns.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead>
      <tbody>${(d.preview || []).map(r => `<tr>${r.map(x => `<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
    ${d.error ? `<div class="notice err">${esc(d.error)}</div>` : ''}
    ${s ? `<div class="tiles flat">
        ${tile('Readings', (d.n_readings || 0).toLocaleString(), `${d.period[0]} to ${d.period[1]}`)}
        ${tile('Stations', d.n_stations, d.stations.slice(0, 4).map(esc).join(', ') + (d.n_stations > 4 ? ', …' : ''))}
        ${tile('Measurements', d.n_measurements, d.measurements.slice(0, 4).map(esc).join(', ') + (d.n_measurements > 4 ? ', …' : ''))}
        ${tile('Answer key', d.has_labels ? 'Yes' : 'No', d.has_labels ? 'can be scored' : 'validation compares flags only')}
      </div>
      ${noteList(d.notes)}
      ${d.n_stations === 1 ? '<div class="notice warn">One station means no neighbours to compare with, so flags rest on its own history.</div>' : ''}
      <h3>Proposed split <span class="muted">(drag to change)</span></h3>
      <div id="up-slider"></div>
      <div class="split-notes">${noteList(s.reasons, s.warnings)}</div>
      <div class="upload-foot">
        <p>Starts with an empty memory. No physical limits are assumed, only common logger error codes.
          ${llm ? 'Rule-writing is on, so answered readings and reasons go to Claude.' : 'Nothing leaves this machine.'}</p>
        <button class="action primary" id="up-use" ${d.ok ? '' : 'disabled'}>Use this data <span aria-hidden="true">→</span></button>
      </div>` : ''}
  </div>`;
  if (s?.train_start) splitSlider($('#up-slider'), {start: s.train_start, end: d.period[1], cut: s.val_start, onChange: c => { UP.cut = c; }});
  $$('#upload-flow select').forEach(sel => sel.onchange = async () => {
    const mapping = {...UP.mapping, [sel.dataset.role]: sel.value || null};
    renderUpload(await post('/api/dataset/inspect', {id: UP.id, mapping}));
  });
  const use = $('#up-use');
  if (use) use.onclick = async () => {
    use.disabled = true;
    use.textContent = 'Preparing…';
    const r = await post('/api/dataset/use', {id: UP.id, mapping: UP.mapping, train_end: UP.cut ? day(UP.cut) : null});
    if (!r.ok) { flash('Not used: ' + (r.error || 'unknown error')); use.disabled = false; use.textContent = 'Use this data'; return; }
    location.reload();
  };
}

/* ---------- the whole record, faulty hours in red ----------
   Every station's full record of one measurement, binned to about one column
   per pixel (each column keeps its lowest and highest reading, so a one-hour
   spike survives). Red: what the technician marked, or what the checks flag. */
const TL = {variable: '', marks: 'record', start: '', end: ''};
const tms = t => new Date(t.replace(' ', 'T')).getTime();
const stamp = ms => { const d = new Date(ms); return `${iso(d)} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`; };
const HOUR = 36e5, MIN_SPAN = 12 * HOUR;

async function loadTimeline() {
  const q = new URLSearchParams({variable: TL.variable, marks: TL.marks, start: TL.start, end: TL.end});
  const d = await api('/api/timeline?' + q);
  if (!d.ok) { $('#tl-panel').style.display = 'none'; return; }
  $('#tl-panel').style.display = '';
  Object.assign(TL, {variable: d.variable, marks: d.marks, data: d});
  const seg = (items, on, fn) => `<span class="seg-group">${items.map(([k, label, ok, tip]) =>
    `<button class="seg ${k === on ? 'on' : ''}" aria-pressed="${k === on}" ${ok === false ? 'disabled' : ''}
       title="${tip || ''}" onclick="${fn}('${k}')">${label}</button>`).join('')}</span>`;
  $('#tl-controls').innerHTML =
    seg(d.variables.map(x => [x, esc(niceVar(x).replace(' (cloudiness)', ''))]), d.variable, 'tlVariable') +
    seg([['record', 'Answer key', d.sources.record, 'Hours the technician marked as faulty'],
         ['checks', 'Checks', d.sources.checks, d.sources.checks ? 'Hours the checks flagged in the latest scan' : 'Run the scan in step 2 first']],
        d.marks, 'tlMarks');
  const marked = d.stations.reduce((a, s) => a + s.n_marked, 0);
  $('#tl-note').innerHTML = `<span class="key-red">Red</span>: ${marked.toLocaleString()} hours ` +
    (d.marks === 'record' ? 'the technician marked as faulty' : 'the checks flagged') +
    (d.holdout ? '. Shaded: held out for validation, marks hidden' : '') +
    `. <span class="muted">Drag across a chart to zoom, click a reading for detail.</span>`;
  tlNav(d);
  $('#tl-charts').innerHTML = d.stations.map((s, i) => tlChart(s, d, i)).join('') + tlAxis(d);
  $$('svg.tl').forEach(tlHover);
}
window.tlVariable = k => { TL.variable = k; $('#tl-detail').innerHTML = ''; loadTimeline(); };
window.tlMarks = k => { TL.marks = k; loadTimeline(); };

/* Where the view sits in the whole record, with ways back out and along. */
function tlNav(d) {
  const a = tms(d.first), b = tms(d.last), s = tms(d.t0), e = tms(d.t1);
  const zoomed = e - s < b - a - HOUR;
  const left = (s - a) / (b - a) * 100, width = Math.max(1.2, (e - s) / (b - a) * 100);
  const days = (e - s) / 864e5;
  $('#tl-nav').innerHTML = `
    <div class="tl-mini" id="tl-mini" title="The whole record; click to jump there">
      <div class="tl-window" style="left:${left}%;width:${width}%"></div></div>
    <div class="tl-nav-row">
      <span class="tl-range">${zoomed ? `${stamp(s)} to ${stamp(e)} · ${days >= 2 ? Math.round(days) + ' days' : Math.round(days * 24) + ' hours'}${d.hourly ? ' · every hour shown' : ''}` : `Whole record, ${day(d.first)} to ${day(d.last)}`}</span>
      <span class="spacer"></span>
      <span class="seg-group">
        <button class="seg" onclick="tlPan(-1)" ${s <= a ? 'disabled' : ''} aria-label="Earlier">← Earlier</button>
        <button class="seg" onclick="tlZoom(0.5)" ${e - s <= MIN_SPAN ? 'disabled' : ''}>Zoom in</button>
        <button class="seg" onclick="tlZoom(2)" ${zoomed ? '' : 'disabled'}>Zoom out</button>
        <button class="seg" onclick="tlPan(1)" ${e >= b ? 'disabled' : ''} aria-label="Later">Later →</button>
      </span>
      <button class="action small-btn" onclick="tlReset()" ${zoomed ? '' : 'disabled'}>Whole record</button>
    </div>`;
  $('#tl-mini').onclick = ev => {
    const r = ev.currentTarget.getBoundingClientRect(), mid = a + (ev.clientX - r.left) / r.width * (b - a);
    tlShow(mid - (e - s) / 2, mid + (e - s) / 2);
  };
}

/* Every move keeps the view inside the record and at least half a day wide. */
function tlShow(s, e) {
  const d = TL.data, a = tms(d.first), b = tms(d.last);
  let span = Math.min(b - a, Math.max(MIN_SPAN, e - s));
  s = Math.max(a, Math.min(s, b - span));
  e = s + span;
  if (span >= b - a - HOUR) { TL.start = TL.end = ''; }
  else { TL.start = stamp(Math.floor(s / HOUR) * HOUR); TL.end = stamp(Math.ceil(e / HOUR) * HOUR); }
  loadTimeline();
}
window.tlShow = tlShow;
window.tlReset = () => { TL.start = TL.end = ''; loadTimeline(); };
window.tlPan = dir => { const d = TL.data, s = tms(d.t0), e = tms(d.t1), step = (e - s) * 0.5 * dir; tlShow(s + step, e + step); };
window.tlZoom = f => { const d = TL.data, s = tms(d.t0), e = tms(d.t1), mid = (s + e) / 2, h = (e - s) * f / 2; tlShow(mid - h, mid + h); };

const TLW = 900, TLP = 8, TLTOP = 18, TLAX = 70;
const tlX = (i, n) => TLP + (n < 2 ? 0 : i / (n - 1)) * (TLW - TLP * 2);

const tlTime = (t, d) => TLP + (tms(t) - tms(d.t0)) / Math.max(1, tms(d.t1) - tms(d.t0)) * (TLW - TLP * 2);

function tlChart(s, d, k) {
  const n = d.bins, Y = val => TLAX - (val - s.lo) / ((s.hi - s.lo) || 1) * (TLAX - TLTOP);
  const w = Math.max(1.4, (TLW - TLP * 2) / n + 0.3);
  const cols = (arr, minH) => arr.map(([a, b], i) => {
    if (a === null) return '';
    const y1 = Math.max(TLTOP, Y(b)), y2 = Math.min(TLAX, Math.max(Y(a), y1 + minH));
    return `M${tlX(i, n).toFixed(1)} ${y1.toFixed(1)}V${y2.toFixed(1)}`;
  }).join('');
  // Zoomed to single hours, the readings join up as a line.
  const line = d.hourly ? s.env.map(([a], i) => a === null ? null : `${tlX(i, n).toFixed(1)} ${Math.max(TLTOP, Math.min(TLAX, Y(a))).toFixed(1)}`)
    .reduce((acc, pt, i, arr) => pt === null ? acc : acc + (i && arr[i - 1] !== null ? 'L' : 'M') + pt, '') : '';
  const rug = s.rug.map((c, i) => c ? `M${tlX(i, n).toFixed(1)} ${TLAX + 3}v5` : '').join('');
  const hx = d.holdout && tms(d.holdout) < tms(d.t1) ? Math.max(TLP, tlTime(d.holdout, d)) : null;
  return `<div class="tl-wrap"><svg class="tl" data-k="${k}" viewBox="0 0 ${TLW} ${TLAX + 10}" role="img"
      aria-label="${esc(s.name)}: ${niceVar(d.variable)}, ${s.n_marked} hours marked in red">
    <text x="${TLP}" y="12" font-size="12" font-weight="600" fill="var(--text-primary)">${esc(s.name)}</text>
    <text x="${TLW - TLP}" y="12" font-size="11" text-anchor="end" fill="var(--text-secondary)">${
      s.n_marked.toLocaleString()} hours red · ${fmt(s.lo, 1)}–${fmt(s.hi, 1)} ${d.unit}</text>
    ${hx !== null ? `<rect x="${hx.toFixed(1)}" y="${TLTOP}" width="${(TLW - TLP - hx).toFixed(1)}" height="${TLAX - TLTOP}" fill="var(--text-secondary)" opacity=".12"/>` : ''}
    <line x1="${TLP}" y1="${TLAX}" x2="${TLW - TLP}" y2="${TLAX}" stroke="var(--line-strong)"/>
    ${line ? `<path d="${line}" fill="none" stroke="var(--series-1)" stroke-width="1.6" stroke-linejoin="round"/>`
           : `<path d="${cols(s.env, 0.8)}" stroke="var(--series-1)" stroke-width="${w.toFixed(2)}" opacity=".8"/>`}
    <path d="${cols(s.red, 1.5)}" stroke="var(--critical)" stroke-width="${Math.max(2.2, Math.min(w, 6)).toFixed(2)}" stroke-linecap="round"/>
    <path d="${rug}" stroke="var(--critical)" stroke-width="1.4"/>
    <rect class="tl-sel" y="${TLTOP}" height="${TLAX - TLTOP}" width="0" style="display:none"/>
    <line class="tl-x" x1="0" x2="0" y1="${TLTOP}" y2="${TLAX + 8}" stroke="var(--text-primary)" opacity=".5" style="display:none"/>
  </svg><div class="tip"></div></div>`;
}

/* Ticks to suit the span on screen: years, months, days or hours. */
function tlAxis(d) {
  const t0 = tms(d.t0), t1 = tms(d.t1), span = t1 - t0, ticks = [];
  const c = new Date(t0);
  let next, label;
  if (span > 800 * 864e5) { c.setMonth(0, 1); c.setHours(0, 0, 0, 0); next = () => c.setFullYear(c.getFullYear() + 1); label = () => c.getFullYear(); }
  else if (span > 75 * 864e5) { c.setDate(1); c.setHours(0, 0, 0, 0); next = () => c.setMonth(c.getMonth() + 1);
    label = () => c.getMonth() ? MONTHS[c.getMonth()] : `${MONTHS[0]} ${c.getFullYear()}`; }
  else if (span > 3 * 864e5) { const every = span > 30 * 864e5 ? 7 : span > 10 * 864e5 ? 2 : 1;
    c.setHours(0, 0, 0, 0); next = () => c.setDate(c.getDate() + every); label = () => `${MONTHS[c.getMonth()]} ${c.getDate()}`; }
  else { const every = span > 36 * HOUR ? 6 : 3; c.setMinutes(0, 0, 0); c.setHours(c.getHours() - c.getHours() % every);
    next = () => c.setHours(c.getHours() + every);
    label = () => c.getHours() ? `${String(c.getHours()).padStart(2, '0')}:00` : `${MONTHS[c.getMonth()]} ${c.getDate()}`; }
  for (let guard = 0; c.getTime() <= t1 && guard < 400; guard++) {
    const f = (c.getTime() - t0) / span;
    if (c.getTime() >= t0 && f < 0.96) ticks.push([f, label()]);      // a label at the very end would be cut off
    next();
  }
  return `<svg class="tl-axis" viewBox="0 0 ${TLW} 18" aria-hidden="true">${ticks.map(([f, l]) => {
    const x = TLP + f * (TLW - TLP * 2);
    return `<line x1="${x}" y1="0" x2="${x}" y2="5" stroke="var(--text-secondary)"/>
      <text x="${x + 3}" y="15" font-size="11" fill="var(--text-secondary)">${l}</text>`; }).join('')}</svg>`;
}

/* Hover reads a column; drag across the chart zooms to that stretch on every
   station; a click opens the readings around that moment. */
function tlHover(svg) {
  const d = TL.data, s = d.stations[+svg.dataset.k], n = d.bins;
  const tip = svg.parentElement.querySelector('.tip'), line = svg.querySelector('.tl-x'), sel = svg.querySelector('.tl-sel');
  const t0 = tms(d.t0), t1 = tms(d.t1), step = n > 1 ? (t1 - t0) / (n - 1) : 0;
  const toX = e => { const r = svg.getBoundingClientRect(); return Math.max(TLP, Math.min(TLW - TLP, (e.clientX - r.left) / r.width * TLW)); };
  const toI = x => Math.max(0, Math.min(n - 1, Math.round((x - TLP) / (TLW - TLP * 2) * (n - 1))));
  const toT = x => t0 + (x - TLP) / (TLW - TLP * 2) * (t1 - t0);
  let from = null;
  svg.addEventListener('pointermove', e => {
    const x = toX(e), i = toI(x), [a, b] = s.env[i];
    if (from !== null) {
      sel.setAttribute('x', Math.min(from, x)); sel.setAttribute('width', Math.abs(x - from)); sel.style.display = '';
    }
    line.setAttribute('x1', tlX(i, n)); line.setAttribute('x2', tlX(i, n)); line.style.display = '';
    const when = d.hourly ? stamp(t0 + i * step) : `${stamp(t0 + (i - 0.5) * step).slice(0, 10)} to ${stamp(t0 + (i + 0.5) * step).slice(0, 10)}`;
    tip.innerHTML = `<div class="tip-time">${when}</div>` +
      `<div>${a === null ? 'No reading' : d.hourly ? `${fmt(a, 2)} ${d.unit}` : `${fmt(a, 2)}–${fmt(b, 2)} ${d.unit}`}</div>` +
      (s.rug[i] ? `<div class="tip-flag">${d.hourly ? 'Marked red' : `${s.rug[i]} hour${s.rug[i] === 1 ? '' : 's'} marked red`}</div>` : '') +
      `<div class="tip-muted">${from !== null ? 'Release to zoom here' : 'Click for detail, drag to zoom'}</div>`;
    tip.style.display = 'block';
    const r = svg.getBoundingClientRect(), px = tlX(i, n) / TLW * r.width;
    tip.style.left = Math.max(0, px + 14 + tip.offsetWidth > r.width ? px - 14 - tip.offsetWidth : px + 14) + 'px';
  });
  svg.addEventListener('pointerdown', e => { from = toX(e); svg.setPointerCapture(e.pointerId); });
  svg.addEventListener('pointerup', e => {
    if (from === null) return;
    const x = toX(e), a = from;
    from = null; sel.style.display = 'none';
    if (Math.abs(x - a) > 6) tlShow(toT(Math.min(a, x)), toT(Math.max(a, x)));
    else tlDetail(s, toT(x));
  });
  svg.addEventListener('pointerleave', () => { if (from === null) { tip.style.display = 'none'; line.style.display = 'none'; } });
}

/* ---------- one station, hour by hour, around a moment ---------- */
const CHK = Object.assign({}, CHECK);
async function tlDetail(s, at) {
  const d = TL.data, span = Math.min(3 * 864e5, Math.max(36 * HOUR, (tms(d.t1) - tms(d.t0)) / 12));
  const start = stamp(Math.floor((at - span / 2) / HOUR) * HOUR), end = stamp(Math.ceil((at + span / 2) / HOUR) * HOUR);
  const box = $('#tl-detail');
  box.innerHTML = `<div class="tl-detail"><div class="empty small"><div class="spinner"></div>Loading readings…</div></div>`;
  const r = await api('/api/readings?' + new URLSearchParams({sensor: s.sensor_id, variable: d.variable, start, end}));
  if (!r.ok) { box.innerHTML = `<div class="notice err">${esc(r.error)}</div>`; return; }
  const STATUS = f => f.decided === 'anomaly' ? `<span class="badge critical">Error · ${f.by === 'you' ? 'you answered' : f.by === 'memory' ? 'from memory' : 'clear-cut'}</span>`
    : f.decided === 'normal' ? `<span class="badge good">Fine · ${f.by === 'you' ? 'you answered' : f.by === 'memory' ? 'from memory' : 'dismissed'}</span>`
    : f.confidence != null ? `<span class="badge warning">Open · ${Math.round(f.confidence * 100)}% likely an error</span>`
    : r.scanned ? '<span class="badge">Missed by the checks</span>' : '<span class="badge">Scan not run yet</span>';
  const shown = r.flags.slice(0, 60);
  box.innerHTML = `<div class="tl-detail">
    <div class="panel-head"><div><h3 style="margin:0">${esc(r.station)} · ${esc(niceVar(r.variable))}</h3>
      <span class="small muted">${r.start.slice(0, 16)} to ${r.end.slice(0, 16)}, every hour</span></div>
      <div class="row" style="gap:8px"><button class="action small-btn" onclick="tlShow(${tms(r.start)}, ${tms(r.end)})">Zoom all stations here</button>
      <button class="ghost" onclick="$('#tl-detail').innerHTML=''">Close</button></div></div>
    <div class="chartwrap">${detailChart(r)}<div class="tip"></div></div>
    ${r.flags.length ? `<div class="table-wrap"><table>
      <thead><tr><th>Hour</th><th class="num">Reading</th><th>Flagged by</th><th>Answer key</th><th>Review</th></tr></thead>
      <tbody>${shown.map(f => `<tr><td class="nowrap">${f.t}</td><td class="num">${fmt(f.value, 2)} ${r.unit}</td>
        <td>${f.checks.map(c => CHK[c] || c).join(', ') || '—'}</td>
        <td>${f.record ? '<span class="key-red">Marked faulty</span>' : '—'}</td><td>${STATUS(f)}</td></tr>`).join('')}</tbody></table></div>
      ${r.flags.length > shown.length ? `<p class="small muted">First ${shown.length} of ${r.flags.length} flagged hours.</p>` : ''}`
      : '<p class="small muted" style="margin-top:8px">No flagged hours here.</p>'}
    ${r.holdout && r.end >= r.holdout ? '<p class="small muted">Hours in the validation period show readings only.</p>' : ''}
  </div>`;
  detailHover(box.querySelector('svg'), r);
  box.scrollIntoView({behavior: 'smooth', block: 'nearest'});
}

function detailChart(r) {
  const W = 900, H = 200, L = 46, R = 12, T = 12, B = 26;
  const vals = r.v.filter(x => x !== null);
  if (!vals.length) return '<div class="empty small">No readings here.</div>';
  const sorted = [...vals].sort((a, b) => a - b);
  let lo = sorted[Math.floor(sorted.length * .01)], hi = sorted[Math.ceil(sorted.length * .99) - 1];
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * .12; lo -= pad; hi += pad;
  const n = r.t.length, X = i => L + (n < 2 ? 0 : i / (n - 1)) * (W - L - R);
  const Y = v => T + (1 - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (H - T - B);
  let path = '';
  r.v.forEach((v, i) => { if (v !== null) path += (i && r.v[i - 1] !== null ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1); });
  const dots = r.v.map((v, i) => v !== null && r.red[i] ? `<circle cx="${X(i).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="3.5" fill="var(--critical)" stroke="var(--panel)" stroke-width="1.5"/>` : '').join('');
  const every = Math.max(1, Math.ceil(n / 8));
  const hx = r.holdout ? r.t.findIndex(t => t >= r.holdout.slice(0, 16)) : -1;
  DETAIL.geo = {W, L, R, X, Y, n};
  return `<svg class="chart detail" viewBox="0 0 ${W} ${H}" role="img" aria-label="Hourly readings at ${esc(r.station)}, flagged hours in red">
    ${hx >= 0 ? `<rect x="${X(hx)}" y="${T}" width="${W - R - X(hx)}" height="${H - T - B}" fill="var(--text-secondary)" opacity=".12"/>` : ''}
    <line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" stroke="var(--line-strong)"/>
    <text x="${L - 6}" y="${T + 8}" font-size="11" text-anchor="end" fill="var(--text-muted)">${fmt(hi, 1)}</text>
    <text x="${L - 6}" y="${H - B}" font-size="11" text-anchor="end" fill="var(--text-muted)">${fmt(lo, 1)}</text>
    ${r.t.map((t, i) => i % every ? '' : `<text x="${X(i)}" y="${H - 8}" font-size="11" text-anchor="middle" fill="var(--text-muted)">${t.slice(5)}</text>`).join('')}
    <path d="${path}" fill="none" stroke="var(--series-1)" stroke-width="2" stroke-linejoin="round"/>
    ${dots}
    <line class="dx" y1="${T}" y2="${H - B}" stroke="var(--text-primary)" opacity=".4" style="display:none"/>
  </svg>`;
}
const DETAIL = {};

function detailHover(svg, r) {
  if (!svg) return;
  const g = DETAIL.geo, tip = svg.parentElement.querySelector('.tip'), line = svg.querySelector('.dx');
  const byHour = Object.fromEntries(r.flags.map(f => [f.t, f]));
  svg.addEventListener('pointermove', e => {
    const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * g.W;
    const i = Math.max(0, Math.min(g.n - 1, Math.round((x - g.L) / (g.W - g.L - g.R) * (g.n - 1))));
    const f = byHour[r.t[i]];
    line.setAttribute('x1', g.X(i)); line.setAttribute('x2', g.X(i)); line.style.display = '';
    tip.innerHTML = `<div class="tip-time">${r.t[i]}</div><div>${r.v[i] === null ? 'No reading' : `${fmt(r.v[i], 2)} ${r.unit}`}</div>` +
      (f ? `<div class="tip-flag">${[...f.checks.map(c => CHK[c] || c), f.record ? 'marked in the answer key' : ''].filter(Boolean).join(' · ')}</div>` : '');
    tip.style.display = 'block';
    const px = g.X(i) / g.W * b.width;
    tip.style.left = Math.max(0, px + 14 + tip.offsetWidth > b.width ? px - 14 - tip.offsetWidth : px + 14) + 'px';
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
    <p class="small muted" style="margin-top:10px">${Math.round(c.auto_confirm * 100)}% or more: treated as an error without asking.
    ${Math.round(c.auto_dismiss * 100)}% or less: dismissed. In between: waits for your review.</p>`;
  $('#criteria').dataset.done = '1';
}

const tile = (label, value, sub) =>
  `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div>` +
  (sub ? `<div class="sub">${sub}</div>` : '') + `</div>`;

/* ---------- 2. scan ---------- */
$('#btn-run').onclick = async () => {
  $('#btn-run').disabled = true;
  $('#run-error').innerHTML = '';
  await post('/api/run', {});
  poll();
};

async function poll() {
  const s = await refreshNav();
  $('#run-status').textContent = s.status === 'running' ? (s.message || 'Working…') + '…' : s.status === 'ready' ? `Done. ${s.n_queue} questions ready.` : 'Not started.';
  renderStages(s);
  if (s.status === 'error') {
    $('#run-error').innerHTML = `<div class="notice err">${esc(s.error)}</div>`;
    $('#btn-run').disabled = false;
    return;
  }
  if (s.status === 'ready') {
    showFindings(s);
    if (current === 'review') loadQueue();
    return;
  }
  setTimeout(poll, 700);
}

function renderStages(s) {
  if (!s.stages?.length) return;
  $('#stage-panel').style.display = '';
  $('#stages').innerHTML = s.stages.map(st => `
    <div class="stage"><div class="mark">✓</div>
    <div><div>${st.label}</div>
    <div class="detail">${describeStage(st)}</div></div></div>`).join('');
}

function describeStage(st) {
  const x = st.summary || {};
  const bits = [];
  if (x.timestamps_snapped)        bits.push(`${x.timestamps_snapped.toLocaleString()} timestamps aligned`);
  if (x.duplicate_keys_collapsed)  bits.push(`${x.duplicate_keys_collapsed.toLocaleString()} duplicates merged`);
  if (x.sentinels_found)           bits.push(`${x.sentinels_found.toLocaleString()} error codes`);
  if (x.out_of_range_found)        bits.push(`${x.out_of_range_found.toLocaleString()} impossible values`);
  if (x.flatline_points)           bits.push(`${x.flatline_points.toLocaleString()} stuck readings`);
  if (x.series_resolution_scaled)  bits.push(`${x.series_resolution_scaled} sensors auto-calibrated`);
  if (x.spikes_confirmed)          bits.push(`${x.spikes_confirmed.toLocaleString()} sudden jumps`);
  if (x.episode_points_spared)     bits.push(`${x.episode_points_spared.toLocaleString()} kept as real river events`);
  if (x.series_corrected)          bits.push(`${x.series_corrected} gauges adjusted for drift`);
  if (x.series_adjusted_by_memory) bits.push(`${x.series_adjusted_by_memory} using learned thresholds`);
  if (x.checks)                    bits.push(`${x.flagged.toLocaleString()} readings from ${x.checks} extra checks`);
  return bits.join(' · ') || 'no issues found';
}

function showFindings(s) {
  const sum = s.summary || {}, by = sum.by_verdict || {};
  const rows = Object.entries(sum.by_detector || {}).sort((a, b) => b[1] - a[1]);
  const top = Math.max(1, ...rows.map(r => r[1]));
  $('#findings-panel').style.display = '';
  $('#btn-run').textContent = 'Scan again';
  $('#btn-run').className = 'action';
  $('#btn-run').disabled = false;
  $('#btn-to-review').style.display = '';
  $('#find-tiles').innerHTML = [
    tile('Flags', (sum.n_points || 0).toLocaleString()),
    tile('Need review', (by.dubious || 0).toLocaleString(), 'the system is unsure'),
    tile('Clear errors', (by.definite || 0).toLocaleString(), 'not asked about'),
    tile('Already answered', (sum.n_labeled || 0).toLocaleString(), 'from memory'),
  ].join('');
  $('#find-bars').innerHTML = `<div class="bars">${rows.map(([k, v]) => `<div class="hbar">
      <span>${CHECK[k] || k}</span>
      <div class="track"><div class="fill" style="width:${(v / top * 100).toFixed(1)}%"></div></div>
      <span class="n">${v.toLocaleString()}</span></div>`).join('')}</div>`;
}

/* ---------- 3. review ----------
   One question at a time. The next card shows at once and answers save behind
   it, so a run of decisions never waits on the server. */
const REV = {points: [], shown: null, pending: new Set(), seq: 0, status: null};

async function loadQueue() {
  const seq = ++REV.seq;
  const [d, st] = await Promise.all([api('/api/queue?limit=8'), refreshNav()]);
  if (seq !== REV.seq) return;
  REV.status = st;
  renderReviewBar(st);
  renderUpdate(st);
  const cards = $('#review-cards');
  $('#review-keys').hidden = true;

  if (st.status === 'running') {
    REV.shown = null;
    cards.innerHTML = `<div class="panel empty"><div class="spinner"></div><strong>${esc(st.message || 'Updating')}…</strong>This can take a minute.</div>`;
    clearTimeout(loadQueue._t);
    loadQueue._t = setTimeout(() => { if (current === 'review') loadQueue(); }, 1500);
    return;
  }
  if (st.status !== 'ready') {
    REV.shown = null;
    cards.innerHTML = `<div class="panel empty"><strong>Nothing to review yet</strong>Run the scan first.
      <div><button class="action primary" onclick="show('run')">Go to scan</button></div></div>`;
    return;
  }
  REV.points = d.points.filter(p => !REV.pending.has(p.id));
  if (!REV.points.length) {
    REV.shown = null;
    cards.innerHTML = st.update?.walk
      ? `<div class="panel empty"><strong>Every period has had its batch</strong>See how well it carries over to data it never asked about.
         <div><button class="action primary" onclick="show('validate')">Go to validation</button></div></div>`
      : `<div class="panel empty"><strong>Nothing left to review</strong>Every reading the system was unsure about is decided.</div>`;
    return;
  }
  if (!REV.points.some(p => p.id === REV.shown)) showQuestion();
  else $('#review-keys').hidden = false;
}

function showQuestion() {
  const p = REV.points[0];
  if (!p) { loadQueue(); return; }
  REV.shown = p.id;
  $('#review-cards').innerHTML = card(p);
  attachCrosshair($('#review-cards svg.chart'));
  $('#review-keys').hidden = false;
}

async function submitAnswer(id, url, body, message) {
  REV.pending.add(id);
  REV.points = REV.points.filter(p => p.id !== id);
  const answered = REV.status?.update?.answers_since ?? 0;
  if (REV.status?.update) REV.status.update.answers_since = answered + 1;
  renderReviewBar(REV.status);
  const el = $('#card-' + id);
  if (el) el.classList.add('q-exit');
  await new Promise(r => setTimeout(r, 120));
  if (REV.points.length) showQuestion();
  else $('#review-cards').innerHTML = '<div class="panel empty"><div class="spinner"></div>Saving…</div>';
  const r = await post(url, body);
  REV.pending.delete(id);
  flash(r.ok ? message(r) : 'Not saved: ' + (r.error || 'unknown error'));
  loadQueue();
}

window.decide = (id, label) => {
  const reason = ($('#why-' + id)?.value || '').trim();
  const scope = $('#stretch-' + id)?.checked ? 'stretch' : 'point';
  return submitAnswer(id, '/api/label', {id, label, reason, scope}, r => {
    const parts = [label === 'anomaly' ? 'Saved as an error' : 'Saved as fine'];
    if (r.applied_to_stretch) parts[0] += `, with ${r.applied_to_stretch} others in its stretch`;
    if (r.propagated) parts.push(`${r.propagated.toLocaleString()} similar readings re-scored`);
    if (r.updating) parts.push('batch done, updating later periods');
    return parts.join(' · ');
  });
};

window.skipQuestion = () => {
  if (REV.points.length < 2) { flash('This is the only question loaded.'); return; }
  REV.points.push(REV.points.shift());
  showQuestion();
};

/* Keys act on the question on screen, unless typing in a field. */
addEventListener('keydown', e => {
  if (current !== 'review' || !REV.shown || e.metaKey || e.ctrlKey || e.altKey) return;
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && e.target.type !== 'checkbox';
  if (typing) { if (e.key === 'Escape') e.target.blur(); return; }
  if ($('#upload-dialog').open) return;
  const id = REV.shown, k = e.key.toLowerCase();
  if (k === 'f') decide(id, 'normal');
  else if (k === 'e') decide(id, 'anomaly');
  else if (k === 's') skipQuestion();
  else if (k === 'r') { $('#why-' + id)?.focus(); e.preventDefault(); }
  else if (k === 'a') { const c = $('#stretch-' + id); if (c) c.checked = !c.checked; }
  else if ('1234'.includes(k)) zoom(id, VIEWS[+k - 1][0]);
});

function renderReviewBar(st) {
  if (!st) return;
  const u = st.update || {}, n = u.answers_since || 0, size = st.batch_size || 30;
  $('#batch-progress').innerHTML = st.status === 'idle' ? '' :
    `${u.period ? `<b>${u.period}</b>` : ''}<span class="meter" role="progressbar" aria-valuenow="${n}" aria-valuemax="${size}"
       aria-label="Answers in this batch"><i style="width:${Math.min(100, n / size * 100)}%"></i></span>
     <span>${n} of ${size} answers</span>`;
  renderBatch(size);
  const WALK = [['Q', 'Quarters'], ['M', 'Months'], ['', 'All at once']];
  $('#walk').innerHTML = `<span class="seg-group">${WALK.map(([k, label]) =>
    `<button class="seg ${k === (u.walk || '') ? 'on' : ''}" aria-pressed="${k === (u.walk || '')}" onclick="setWalk('${k}')">${label}</button>`).join('')}</span>`;
  const busy = st.status !== 'ready';
  $('#update-note').textContent = n ? `Apply ${n} answer${n === 1 ? '' : 's'} now` : 'Updates after each batch';
  const b = $('#btn-update');
  b.disabled = busy || !n;
  b.onclick = async () => { $('#review-menu').removeAttribute('open'); await post('/api/update'); loadQueue(); };
  const d = st.demo || {};
  $('#demo-controls').innerHTML = d.autofill
    ? `<button class="action" id="btn-autofill" ${busy ? 'disabled' : ''} title="The technician's record answers this batch${st.version?.llm ? '; Claude writes rules from it, about $0.05' : ''}"><span class="tag">DEMO</span> Answer from the record</button>` : '';
  if (d.autofill) $('#btn-autofill').onclick = autofill;
  renderStrip();
}

function renderBatch(n) {
  $('#batch').innerHTML = `<span class="seg-group" role="group" aria-label="Questions per batch">` +
    [10, 30, 50, 100].map(k => `<button class="seg ${k === n ? 'on' : ''}" aria-pressed="${k === n}"
      onclick="setBatch(${k})">${k}</button>`).join('') + '</span>';
}
window.setBatch = async n => { await post('/api/settings', {batch_size: n}); loadQueue(); };
window.setWalk = async k => { await post('/api/settings', {walk: k}); REV.shown = null; loadQueue(); };

/* Where the review is along the timeline: green reviewed, blue now, grey to come. */
async function renderStrip() {
  const d = await api('/api/segments');
  const years = {};
  d.segments.forEach(s => (years[s.period.slice(0, 4)] = years[s.period.slice(0, 4)] || []).push(s));
  const STATUS = {reviewed: 'reviewed, stays as it is', current: 'under review', upcoming: 'updates after each batch'};
  const quarters = d.walk === 'Q';
  $('#strip').innerHTML = d.segments.length ? `<div class="strip" role="list" aria-label="Periods">${Object.entries(years).map(([y, rows]) =>
    `<div class="strip-year" style="--n:${rows.length}"><span>${y}</span><div class="strip-cells">${rows.map(s =>
      `<div class="seg-cell ${s.status}" role="listitem" title="${s.period}: ${STATUS[s.status]}. ${s.needs_review.toLocaleString()} open, ${s.answers} answered">${quarters ? s.period.slice(4) : ''}</div>`).join('')}</div></div>`).join('')}</div>` : '';
}

/* ---------- what the last update changed ---------- */
let dismissedUpdate = null;
function renderUpdate(st) {
  const x = st.update?.last, key = x && JSON.stringify([x.n_answers, x.settled_error, x.settled_fine, x.no_longer_flagged, st.progress?.length]);
  $('#update-summary').innerHTML = x && key !== dismissedUpdate ? updateSummary(x, st) : '';
  const c = $('#update-summary .ghost');
  if (c) c.onclick = () => { dismissedUpdate = key; $('#update-summary').innerHTML = ''; };
}

function updateSummary(x, st) {
  const num = n => (n || 0).toLocaleString();
  const rule = (r, verb) => `<li>${esc(r.statement)}
    <span class="muted">(${verb}${r.n_settled ? `; decided ${num(r.n_settled)}` : ''})</span>
    <button class="action small-btn" onclick="ruleOff('${r.id}')">Turn off</button></li>`;
  const rules = [...x.rules_written.map(r => rule(r, 'new')), ...x.rules_used.map(r => rule(r, 'existing'))];
  const stricter = Object.entries(x.no_longer_flagged_by_check)
    .map(([k, v]) => `${CHECK[k] || k}: ${num(v)}`).join(' · ');
  return `<div class="update-summary">
    <h3>${x.n_answers ? `Your ${x.n_answers} answers updated the later periods` : 'Later periods updated'}</h3>
    <button class="ghost">Dismiss</button>
    <p class="sub-line">${st.update?.walk ? 'Reviewed periods stay as they were.' : ''} ${x.new_flags ? `${num(x.new_flags)} new flags.` : ''}</p>
    <div class="tiles">
      ${tile('Settled', num(x.settled_error + x.settled_fine), `${num(x.settled_error)} errors, ${num(x.settled_fine)} fine`)}
      ${tile('No longer flagged', num(x.no_longer_flagged), stricter || 'no check got stricter')}
      ${tile('Now lean fine', num(x.leans_fine))}
      ${tile('Now lean error', num(x.leans_error))}
      ${tile('Re-scored', num(x.rescored))}
    </div>
    ${x.rules_error ? `<div class="notice warn">Rules not written (${esc(x.rules_error)}). Your answers are kept for the next batch.</div>` : ''}
    ${rules.length ? `<details><summary>Rules behind this (${rules.length})</summary><ul class="small rule-list">${rules.join('')}</ul>
      ${x.rules_refused ? `<p class="small muted">${x.rules_refused} proposed rules refused by the safety checks.</p>` : ''}</details>` : ''}
    ${x.examples.length ? `<details><summary>Spot-check ${x.examples.length} changes</summary><div class="table-wrap"><table>
      <thead><tr><th>Reading</th><th>Now</th><th>Because</th><th></th></tr></thead>
      <tbody>${x.examples.map(e => `<tr id="spot-${e.id}">
        <td>${esc(niceVar(e.variable))} · ${esc(e.station)} · ${e.timestamp} · ${fmt(e.value, 2)} ${unit(e.variable)}</td>
        <td class="nowrap">${e.outcome === 'error' ? `<span class="badge critical">${e.settled ? 'Error' : 'Leans error'}</span>` : `<span class="badge good">${e.settled ? 'Fine' : 'Leans fine'}</span>`}</td>
        <td>${esc(e.cause)}</td>
        <td><button class="action small-btn" onclick="spotWrong('${e.id}','${e.outcome}')">Wrong</button></td></tr>`).join('')}
      </tbody></table></div></details>` : ''}
  </div>`;
}
window.ruleOff = async id => {
  const r = await post('/api/rule_disabled', {id, disabled: true});
  flash(r.ok ? 'Rule off. Updating without it.' : 'Not changed: ' + (r.error || 'unknown error'));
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

/* ---------- demo: answers from the technician's record ---------- */
async function autofill() {
  const b = $('#btn-autofill');
  b.disabled = true;
  b.textContent = 'Answering…';
  const r = await post('/api/autofill');
  if (!r.ok) { flash('Not answered: ' + (r.error || 'unknown error')); loadQueue(); return; }
  const head = `The record answered ${r.answered}: ${r.n_errors} error${r.n_errors === 1 ? '' : 's'}, ` +
    `${r.answered - r.n_errors} fine` + (r.skipped ? `, ${r.skipped} skipped` : '');
  $('#demo-result').innerHTML = `<details><summary>${head}</summary>
    <div class="table-wrap"><table>
      <thead><tr><th>Reading</th><th>Check</th><th>Answer</th><th>What the technician did</th></tr></thead>
      <tbody>${r.answers.map(a => `<tr>
        <td>${esc(niceVar(a.variable))} · ${esc(a.station)} · ${a.timestamp}</td><td class="nowrap">${CHECK[a.detector] || a.detector}</td>
        <td class="nowrap">${a.label === 'anomaly' ? '<span class="badge critical">Error</span>' : '<span class="badge good">Fine</span>'}</td>
        <td>${esc(a.reason)}</td></tr>`).join('')}</tbody></table></div></details>`;
  loadQueue();
}

/* ---------- 4. validate ---------- */
$('#btn-validate').onclick = async () => {
  $('#btn-validate').disabled = true;
  await post('/api/validate');
  loadValidate();
};

const CURVE = {metric: 'fp'};
const METRICS = {
  fp: ['False alarms', m => m.score?.fp, 'count'],
  needs_review: ['Left for review', m => m.needs_review, 'count'],
  precision: ['Precision', m => m.score?.precision, 'share'],
  recall: ['Recall', m => m.score?.recall, 'share'],
};

async function loadValidate() {
  const [d, st] = await Promise.all([api('/api/segments'), refreshNav()]);
  const held = d.split.validation, v = d.validation, btn = $('#btn-validate');
  const running = st.status === 'running';
  btn.disabled = running || !held;
  btn.textContent = running ? 'Working…' : v ? 'Validate again' : 'Validate on held-out data';
  btn.className = 'action ' + (v && !d.finished ? '' : 'primary');
  $('#val-lede').textContent = !held ? 'Nothing is held out. Set a split in Data to have something to test on.'
    : 'Applies what was learned to data it never asked about. Read-only, and best run once, after the last period.';
  $('#val-error').innerHTML = st.error ? `<div class="notice err">${esc(st.error)}</div>` : '';
  $('#val-result').innerHTML = running ? `<div class="panel empty"><div class="spinner"></div><strong>${esc(st.message || 'Validating')}…</strong></div>` : v ? validationResult(v) : '';
  if (v) $('#nav-validate').textContent = v.scored ? `Precision ${pct(v.with_memory.score.precision)}` : 'Done';
  renderCurve(d.segments.filter(s => s.measured));
  $('#train-score').style.display = (st.progress || []).length ? '' : 'none';
  $('#demo-progress').innerHTML = progressTable(st.progress || []);
  if (running) { clearTimeout(loadValidate._t); loadValidate._t = setTimeout(() => { if (current === 'validate') loadValidate(); }, 1200); }
}

/* Before, after, and which way that is good: recall falling is a cost, and says so. */
function validationResult(v) {
  const a = v.without_memory, b = v.with_memory;
  const num = n => (n ?? 0).toLocaleString();
  const change = (x, y, goodWhenDown, f) => {
    if (!x) return '';
    // Rates change in points; counts in percent. "+15%" of a precision would misread.
    const c = f === pct ? y - x : (y - x) / x, good = goodWhenDown ? c <= 0 : c >= 0;
    const size = f === pct ? `${(Math.abs(c) * 100).toFixed(1)} pts` : `${Math.round(Math.abs(c) * 100)}%`;
    return Math.abs(c) < .005 ? '<span class="change">no change</span>'
      : `<span class="change ${good ? 'better' : 'worse'}">${c > 0 ? '+' : '−'}${size}</span>`;
  };
  const card = (name, x, y, f, down) => `<div class="score"><div class="label">${name}</div>
    <div class="value">${f(y)}</div><div class="from">from ${f(x)} · ${change(x, y, down, f)}</div></div>`;
  const cards = v.scored ? [
    card('Precision', a.score.precision, b.score.precision, pct, false),
    card('False alarms', a.score.fp, b.score.fp, num, true),
    card('Left for review', a.needs_review, b.needs_review, num, true),
    card('Recall', a.score.recall, b.score.recall, pct, false),
    card('F1', a.score.f1, b.score.f1, pct, false),
  ] : [
    card('Flagged', a.flagged, b.flagged, num, true),
    card('Left for review', a.needs_review, b.needs_review, num, true),
    card('Settled as errors', a.settled_error, b.settled_error, num, false),
  ];
  return `<p class="val-meta">${v.period[0]} to ${v.period[1]}: checks alone vs. with ${num(v.answers)} answers.</p>
    <div class="score-grid">${cards.join('')}</div>
    ${v.scored ? '' : '<div class="notice warn">No answer key: this shows how the workload changed, not whether the decisions are right.</div>'}
    ${v.n_answers_inside ? `<div class="notice warn">${num(v.n_answers_inside)} answers in memory come from inside this period, so this result is flattering.</div>` : ''}
    ${v.looks > 1 ? `<div class="notice warn">Run ${v.looks} times. The more it guides changes, the less fair this test becomes.</div>` : ''}`;
}

function renderCurve(rows) {
  const box = $('#curve');
  if (!rows.length) {
    $('#curve-metric').innerHTML = '';
    box.innerHTML = '<div class="empty small">Appears once a scan has run.</div>';
    return;
  }
  const scored = rows.some(r => r.measured.with_memory.score);
  if (!scored) CURVE.metric = 'needs_review';
  const keys = scored ? Object.keys(METRICS) : ['needs_review'];
  $('#curve-metric').innerHTML = `<span class="seg-group">${keys.map(k =>
    `<button class="seg ${k === CURVE.metric ? 'on' : ''}" aria-pressed="${k === CURVE.metric}" onclick="curveMetric('${k}')">${METRICS[k][0]}</button>`).join('')}</span>`;
  const [name, get, kind] = METRICS[CURVE.metric];
  const show = kind === 'share' ? pct : n => (n ?? 0).toLocaleString();
  const A = rows.map(r => get(r.measured.without_memory) ?? 0), B = rows.map(r => get(r.measured.with_memory) ?? 0);
  const W = 900, H = 280, L = 52, R = 108, T = 14, Bm = 28;
  const top = kind === 'share' ? 1 : Math.max(1, ...A, ...B) * 1.08;
  const X = i => L + (rows.length < 2 ? 0 : i / (rows.length - 1)) * (W - L - R);
  const Y = v => H - Bm - v / top * (H - T - Bm);
  const path = arr => arr.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join('');
  const ticks = [0, .25, .5, .75, 1].map(f => f * top);
  const every = Math.max(1, Math.ceil(rows.length / 10));
  const taint = rows.some(r => !r.measured.clean);
  box.innerHTML = `<div class="curve-wrap"><svg class="curve" viewBox="0 0 ${W} ${H}" role="img" aria-label="${name} per period, checks alone and with memory">
      ${ticks.map(v => `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/>
        <text x="${L - 8}" y="${Y(v) + 4}" font-size="11" text-anchor="end" fill="var(--text-muted)">${kind === 'share' ? Math.round(v * 100) + '%' : Math.round(v).toLocaleString()}</text>`).join('')}
      ${rows.map((r, i) => i % every ? '' : `<text x="${X(i)}" y="${H - 8}" font-size="11" text-anchor="middle" fill="var(--text-muted)">${r.period}</text>`).join('')}
      <path d="${path(A)}" fill="none" stroke="var(--peers)" stroke-width="2" stroke-dasharray="5 4"/>
      <path d="${path(B)}" fill="none" stroke="var(--series-1)" stroke-width="2.5" stroke-linejoin="round"/>
      <text x="${X(rows.length - 1) + 8}" y="${Y(A[A.length - 1]) + 4}" font-size="12" fill="var(--text-secondary)">Checks alone</text>
      <text x="${X(rows.length - 1) + 8}" y="${Y(B[B.length - 1]) + 4}" font-size="12" font-weight="600" fill="var(--text-primary)">With memory</text>
      <g class="xh" style="display:none">
        <line y1="${T}" y2="${H - Bm}" stroke="var(--text-primary)" opacity=".35"/>
        <circle class="a" r="4" fill="var(--peers)" stroke="var(--panel)" stroke-width="2"/>
        <circle class="b" r="5" fill="var(--series-1)" stroke="var(--panel)" stroke-width="2"/>
      </g>
    </svg><div class="tip"></div></div>
    <div class="legend" style="margin-top:6px">
      <span class="key"><span class="swatch" style="height:0;border-top:2px dashed var(--peers)"></span>Checks alone</span>
      <span class="key"><span class="swatch" style="background:var(--series-1)"></span>With memory</span>
    </div>
    ${taint ? '<p class="small muted" style="margin:6px 0 0">Some periods are marked in the table: memory already held answers from them or later, so they are not a fair test.</p>' : ''}
    <details class="small" style="margin-top:8px"><summary>Show as a table</summary><div class="table-wrap"><table>
      <thead><tr><th>Period</th><th class="num">Answers so far</th><th class="num">Checks alone</th><th class="num">With memory</th></tr></thead>
      <tbody>${rows.map((r, i) => `<tr><td>${r.period}${r.measured.clean ? '' : ' (not a fair test)'}</td><td class="num">${r.measured.answers.toLocaleString()}</td>
        <td class="num">${show(A[i])}</td><td class="num">${show(B[i])}</td></tr>`).join('')}</tbody></table></div></details>`;
  const svg = box.querySelector('svg'), tip = box.querySelector('.tip'), xh = svg.querySelector('.xh');
  svg.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * W;
    const i = Math.max(0, Math.min(rows.length - 1, Math.round((x - L) / (W - L - R) * (rows.length - 1))));
    xh.style.display = '';
    xh.querySelector('line').setAttribute('x1', X(i)); xh.querySelector('line').setAttribute('x2', X(i));
    const a = xh.querySelector('.a'), b = xh.querySelector('.b');
    a.setAttribute('cx', X(i)); a.setAttribute('cy', Y(A[i])); b.setAttribute('cx', X(i)); b.setAttribute('cy', Y(B[i]));
    tip.innerHTML = `<div class="tip-time">${rows[i].period}</div>
      <div>Checks alone: ${show(A[i])}</div><div><strong>With memory: ${show(B[i])}</strong></div>
      <div class="tip-muted">after ${rows[i].measured.answers.toLocaleString()} answers</div>`;
    tip.style.display = 'block';
    const px = X(i) / W * r.width;
    tip.style.left = (px + 14 + tip.offsetWidth > r.width ? px - 14 - tip.offsetWidth : px + 14) + 'px';
  });
  svg.addEventListener('pointerleave', () => { xh.style.display = 'none'; tip.style.display = 'none'; });
}
window.curveMetric = k => { CURVE.metric = k; loadValidate(); };

function progressTable(rows) {
  if (!rows.length) return '';
  const shown = rows.length > 7 ? [rows[0], null, ...rows.slice(-5)] : rows;
  const body = shown.map(x => x === null
    ? `<tr><td colspan="6" class="muted">… ${rows.length - 6} more</td></tr>`
    : `<tr><td>${esc(x.event)}</td>
      <td class="num">${x.answers.toLocaleString()}</td>
      <td class="num">${pct(x.precision)}</td><td class="num">${pct(x.recall)}</td>
      <td class="num">${x.fp.toLocaleString()}</td><td class="num">${x.needs_review.toLocaleString()}</td></tr>`).join('');
  return `<div class="table-wrap"><table>
    <thead><tr><th>After</th><th class="num">Answers</th><th class="num">Precision</th><th class="num">Recall</th>
      <th class="num">False alarms</th><th class="num">Left for review</th></tr></thead><tbody>${body}</tbody></table></div>`;
}

function severity(p) {
  const c = p.confidence ?? 0.5;
  if (c >= 0.85) return ['critical', 'Almost certainly an error'];
  if (c >= 0.6)  return ['warning',  'Probably an error'];
  if (c >= 0.4)  return ['warning',  'Unclear'];
  return ['good', 'Probably real'];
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
  const v = viewOf(p.id), conf = Math.round((p.confidence ?? .5) * 100);
  return `
  <article class="q-card" id="card-${p.id}">
    <div class="review-head">
      <div>
        <div class="reading">${fmt(p.value, 2)} <span class="muted small">${u}</span></div>
        <div class="where">${esc(niceVar(p.variable))} · ${esc(s.station_name || p.sensor_id)} · ${p.timestamp.slice(0, 16)}</div>
      </div>
      <div class="verdict">
        <div class="row" style="gap:6px"><span class="badge">${CHECK[p.detector] || p.detector}</span><span class="badge ${tone}">${toneLabel}</span></div>
        <div class="conf" title="How sure the system is that this is an error"><span class="meter"><i style="width:${conf}%"></i></span>${conf}% likely an error</div>
      </div>
    </div>
    <p class="why-line">${summary(p)}</p>
    <details class="why-more"><summary>Why it was flagged</summary>
      <ul>${reasons(p).map(r => `<li>${r}</li>`).join('')}</ul></details>

    <div class="chart-bar">
      <span class="seg-group" role="group" aria-label="Zoom">${VIEWS.map(([k, label]) =>
        `<button class="seg ${k === v ? 'on' : ''}" data-view="${k}" aria-pressed="${k === v}"
          onclick="zoom('${p.id}','${k}')">${label}</button>`).join('')}</span>
      ${legend(p)}
    </div>
    <div class="chartwrap">${chart(p)}<div class="tip" role="status" aria-live="polite"></div></div>
    ${stretch ? '<div class="hint">Drag across the bracketed stretch to mark only its bad part.</div>' : ''}

    ${stretchChoice(p)}
    <input class="reason" id="why-${p.id}" type="text" aria-label="Reason"
      placeholder="Why? Optional, and reused: “storm on the 12th”, “sensor cleaned that day”">
    ${stretch ? `<div class="mark-result" id="mark-result-${p.id}" style="display:none">
      <span class="small" id="mark-text-${p.id}"></span>
      <button class="action danger" onclick="saveMark('${p.id}')">Save marking</button>
      <button class="action" onclick="clearMark('${p.id}')">Clear</button>
    </div>` : ''}
    <div class="decide">
      <button class="action fine" title="Keeps the original reading" onclick="decide('${p.id}','normal')">It's fine <kbd>F</kbd></button>
      <button class="action danger" title="Marks it for repair" onclick="decide('${p.id}','anomaly')">It's an error <kbd>E</kbd></button>
      <button class="action skip" onclick="skipQuestion()">Skip <kbd>S</kbd></button>
    </div>
  </article>`;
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

window.saveMark = id => {
  const m = MARKS[id];
  if (!m) return;
  const reason = ($('#why-' + id)?.value || '').trim();
  delete MARKS[id];
  return submitAnswer(id, '/api/label_range', {id, reason, ...m}, r => {
    const parts = [`Saved: ${r.n_errors} errors, ${r.n_fine} fine`];
    if (r.propagated) parts.push(`${r.propagated.toLocaleString()} similar readings re-scored`);
    if (r.updating) parts.push('batch done, updating later periods');
    return parts.join(' · ');
  });
};

function flash(msg) {
  const el = $('#flash');
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.hidden = true; }, 3200);
}

/* ---------- 5. memory ---------- */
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
    tile('Decisions', (st.n_decisions || 0).toLocaleString()),
    tile('People', st.n_reviewers || 0),
    tile('Sessions', st.n_sessions || 0),
    tile('Rules', (m.rules || []).length)
  ].join('');

  $('#mem-version').textContent = v.llm
    ? `Three ways of learning. Rule-writing calls ${v.name || v.model} through the API.`
    : 'Two ways of learning, with no AI model: nothing leaves this machine.';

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
    : '<p class="muted small">No changes yet. A check tunes itself after a few answers.</p>';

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
    <div class="muted small">answers to compare with</div>`;

  const box = $('#mem-llm-box');
  box.classList.toggle('off', !v.llm);
  if (!v.llm) {
    $('#mem-llm').innerHTML = `<p class="muted small">Off. Start with <code>--llm sonnet</code> to turn answers into rules (about $0.05 a batch).</p>`;
  } else {
    const n = m.answers_not_yet_in_rules || 0;
    $('#mem-llm').innerHTML = `<p class="muted small">Writes patterns in your answers and reasons as rules.</p>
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
    ? rules.map(r => `<div class="rule ${r.disabled ? 'off' : ''}"><div>
        <div><span class="origin ${r.origin === 'distilled' ? 'model' : ''}">${
          r.origin === 'distilled' ? 'Claude' : 'person'}</span>
          <strong>${esc(r.statement)}</strong></div>
        <div class="small muted">${esc(scopeText(r.scope))} · ${ACTION[r.action] || r.action} ·
        ${r.confidence} confidence · upheld ${r.n_supporting}× · from ${esc(r.author || 'unknown')}</div></div>
        <button class="switch" role="switch" aria-checked="${!r.disabled}" aria-label="Use this rule" onclick="ruleToggle('${r.id}', ${!r.disabled})"></button></div>`).join('')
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
refreshNav().then(s => {
  if (s.status === 'ready') {
    renderStages(s); showFindings(s);
    $('#run-status').textContent = `Done. ${s.n_queue} questions ready.`;
  }
  if (s.status === 'running') poll();
  api('/api/segments').then(d => {
    const v = d.validation;
    if (v) $('#nav-validate').textContent = v.scored ? `Precision ${pct(v.with_memory.score.precision)}` : 'Done';
  });
});
