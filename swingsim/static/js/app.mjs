// SwingSim ground station: link to the simulator (WebSocket /ws), controls, readouts, charts.
import { FlightView } from './scene.mjs';
import { StripChart } from './charts.mjs';

const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ link
let ws = null;
let nextId = 1;
const pending = new Map();
let hello = null;
let tel = null;
let telCount = 0;

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => setLink(true);
  ws.onclose = () => {
    setLink(false);
    for (const [, p] of pending) p.resolve({ ok: false, error: 'link lost' });
    pending.clear();
    setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === 'telemetry') onTelemetry(m);
    else if (m.type === 'hello') onHello(m);
    else if (m.type === 'reply') {
      const p = pending.get(m.id);
      if (p) { pending.delete(m.id); p.resolve(m); }
    }
  };
}

function send(cmd, args = {}) {
  return new Promise((resolve) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) { resolve({ ok: false, error: 'not connected' }); return; }
    const id = nextId++;
    pending.set(id, { resolve });
    ws.send(JSON.stringify({ cmd, id, ...args }));
  });
}

async function command(cmd, args = {}, okText = null) {
  const r = await send(cmd, args);
  if (!r.ok) toast(r.error || `${cmd} failed`, 'warning');
  else if (okText) toast(typeof okText === 'function' ? okText(r.result) : okText, 'good');
  return r;
}

function setLink(up) {
  $('link').dataset.up = String(up);
  $('link-text').textContent = up ? 'linked' : 'offline';
  if (!up) setPhase('NO LINK', 'crit');
}

function toast(text, level = 'info') {
  const el = document.createElement('div');
  el.className = 'toast';
  el.dataset.level = level;
  el.textContent = text;
  $('toasts').appendChild(el);
  setTimeout(() => el.remove(), level === 'critical' ? 9000 : 5000);
  while ($('toasts').children.length > 4) $('toasts').firstChild.remove();
}

// ------------------------------------------------------------------ views
const view = new FlightView($('scene'), (x, y, z) => {
  if (x !== null) $('go-x').value = x.toFixed(2);
  if (y !== null) $('go-y').value = y.toFixed(2);
  if (z !== null) $('go-z').value = Math.max(0.1, z).toFixed(2);
  showTarget();
});

const charts = {
  z: new StripChart($('chart-z'), { title: 'Altitude z', unit: 'm', digits: 3, minSpan: 0.2,
    series: [{ key: 'sp', label: 'setpoint', color: '--ink-2', dash: true }, { key: 'z', label: 'z', color: '--s1' }] }),
  xy: new StripChart($('chart-xy'), { title: 'Horizontal position', unit: 'm', digits: 3, minSpan: 0.2,
    series: [{ key: 'xsp', label: 'x sp', color: '--s1', dash: true }, { key: 'x', label: 'x', color: '--s1' },
      { key: 'ysp', label: 'y sp', color: '--s2', dash: true }, { key: 'y', label: 'y', color: '--s2' }] }),
  // truth dashed (the hidden reference, sim only); the live twin's estimate solid with its ±2σ band
  swing: new StripChart($('chart-swing'), { title: 'Swing', unit: 'deg', digits: 2, minSpan: 4,
    series: [{ key: 'tx', label: 'θx true', color: '--s1', dash: true }, { key: 'ex', label: 'θ̂x twin', color: '--s1' },
      { key: 'ty', label: 'θy true', color: '--s2', dash: true }, { key: 'ey', label: 'θ̂y twin', color: '--s2' }],
    bands: [{ lo: 'exlo', hi: 'exhi', color: '--s1' }, { lo: 'eylo', hi: 'eyhi', color: '--s2' }] }),
  rpm: new StripChart($('chart-rpm'), { title: 'Rotor speed', unit: 'rpm', digits: 0, minSpan: 2000,
    series: [1, 2, 3, 4].map((i) => ({ key: `m${i}`, label: `M${i}`, color: `--s${i}` })) }),
};

function showTarget() {
  view.setTarget(+$('go-x').value, +$('go-y').value, +$('go-z').value);
}
for (const id of ['go-x', 'go-y', 'go-z']) $(id).addEventListener('input', showTarget);

// ------------------------------------------------------------------ telemetry readouts
const TEL_ROWS = [
  ['sec', 'Position (truth)'], ['row', 'pos', 'm', 3, (t) => t.state.pos],
  ['row', 'vel', 'm/s', 3, (t) => t.state.vel],
  ['sec', 'Estimate (stateEstimate)'], ['row', 'pos', 'm', 3, (t) => t.estimate.pos],
  ['row', 'r p y', '°', 2, (t) => t.estimate.rpy_deg],
  ['sec', 'Setpoint (HL commander)'], ['row', 'pos', 'm', 3, (t) => (t.setpoint.active ? t.setpoint.pos : [null, null, null])],
  ['sec', 'Motors'], ['row', 'M1 M2', 'rpm', 0, (t) => [t.motors.rpm[0], t.motors.rpm[1], null]],
  ['row', 'M3 M4', 'rpm', 0, (t) => [t.motors.rpm[2], t.motors.rpm[3], null]],
  ['row', 'ratio', 'max', 0, (t) => [Math.max(...t.motors.ratio), t.motors.running ? 1 : 0, null], ['max ratio', 'running']],
  ['row', 'thrust', 'N', 4, (t) => [t.motors.thrust_n.reduce((a, b) => a + b, 0), null, null]],
  ['row', 'battery', 'V', 3, (t) => [t.battery.vbat, null, null]],
  ['sec', 'Payload (truth)'], ['row', 'θx θy', '°', 2, (t) => (t.swing.present ? [...t.swing.theta_deg, null] : [null, null, null])],
  ['row', 'tension', 'N', 4, (t) => [t.swing.present ? t.swing.tension_n : null, null, null]],
  ['row', 'string', '', 0, (t) => [null, null, null], null, (t) => (!t.swing.present ? 'no payload' : t.swing.taut ? 'taut' : (t.swing.bead_on_floor ? 'slack, bead on floor' : 'slack'))],
  ['sec', 'Contact'], ['row', 'legs', 'N', 4, (t) => [t.contact.leg_normal_n, null, null]],
];

const telCells = [];
function buildReadouts() {
  const grid = $('tel');
  grid.innerHTML = '';
  for (const r of TEL_ROWS) {
    if (r[0] === 'sec') {
      const s = document.createElement('div'); s.className = 'sec'; s.textContent = r[1]; grid.appendChild(s);
      continue;
    }
    const lbl = document.createElement('div');
    lbl.className = 'lbl';
    lbl.innerHTML = `${r[1]} <span class="u">${r[2]}</span>`;
    grid.appendChild(lbl);
    const cells = [];
    for (let i = 0; i < 3; i++) {
      const c = document.createElement('div'); c.className = 'num'; grid.appendChild(c); cells.push(c);
    }
    if (r[6]) { cells[0].style.gridColumn = '2 / 5'; cells[0].style.textAlign = 'right'; cells[1].remove(); cells[2].remove(); }
    telCells.push({ r, cells });
  }
}

function updateReadouts(t) {
  for (const { r, cells } of telCells) {
    if (r[6]) { cells[0].textContent = r[6](t); continue; }
    const vals = r[4](t);
    for (let i = 0; i < 3; i++) {
      const v = vals[i];
      cells[i].textContent = v === null || v === undefined ? '' : (+v).toFixed(r[3]);
    }
  }
}

// ------------------------------------------------------------------ status line
const LEVEL = { DISARMED: 'neutral', ARMING: 'warn', ARMED: 'warn', FLYING: 'good', LANDING: 'good',
  'MOTORS IDLE': 'warn', LANDED: 'warn', 'LEVEL OUT': 'serious', LOCKED: 'crit', CRASHED: 'crit' };

function setPhase(text, level) {
  $('phase-text').textContent = text;
  $('phase').dataset.level = level;
}

function onHello(h) {
  hello = h;
  if (!view.drone) view.setup(h);
  // recent history from the server, so the charts are filled at once (also after a reconnect)
  for (const c of Object.values(charts)) c.clear();
  const col = Object.fromEntries(h.history.columns.map((name, i) => [name, i]));
  for (const r of h.history.rows) {
    const v = (name) => r[col[name]];
    charts.z.push(v('t'), { z: v('z'), sp: v('sp_z') });
    charts.xy.push(v('t'), { x: v('x'), y: v('y'), xsp: v('sp_x'), ysp: v('sp_y') });
    const ex = v('twin_theta_x_deg'), ey = v('twin_theta_y_deg'), sx = v('twin_sigma_x_deg'), sy = v('twin_sigma_y_deg');
    const est = ex === null || ex === undefined ? {}
      : { ex, ey, exlo: ex - 2 * sx, exhi: ex + 2 * sx, eylo: ey - 2 * sy, eyhi: ey + 2 * sy };
    charts.swing.push(v('t'), { tx: v('theta_x_deg'), ty: v('theta_y_deg'), ...est });
    charts.rpm.push(v('t'), { m1: v('rpm1'), m2: v('rpm2'), m3: v('rpm3'), m4: v('rpm4') });
  }
  const sel = $('noise');
  sel.innerHTML = h.noise_presets.map((p) => `<option value="${p}">${p.replace('_', ' ')}</option>`).join('');
  showTarget();
}

// The digital-twin panels (identification, live swing estimate, swing guard) need a twin attached to
// the server (SwingTwin). Without one, the server never sends `twin` / `twin_live`: hide those parts.
let capsApplied = false;
function applyCapabilities(t) {
  capsApplied = true;
  const hasTwin = 'twin' in t, hasLive = 'twin_live' in t;
  $('twin-panel').hidden = !hasTwin;
  for (const el of document.querySelectorAll('#live-panel .live-head, #live-panel .live-table, #live-panel .kv, #live-panel .guard')) el.hidden = !hasLive;
  if (!hasLive) {
    $('h-live').innerHTML = 'Recording <span class="h-note">flights in the drone\'s log format</span>';
    charts.swing.hideSeries(['ex', 'ey']);
  }
}

let lastPhase = null;
function onTelemetry(t) {
  tel = t;
  telCount++;
  if (!capsApplied) applyCapabilities(t);
  view.update(t);
  const sp = t.setpoint.active ? t.setpoint.pos : [null, null, null];
  charts.z.push(t.t, { z: t.state.pos[2], sp: sp[2] });
  charts.xy.push(t.t, { x: t.state.pos[0], y: t.state.pos[1], xsp: sp[0], ysp: sp[1] });
  charts.swing.push(t.t, { ...(t.swing.present ? { tx: t.swing.theta_deg[0], ty: t.swing.theta_deg[1] } : {}),
    ...liveSeries(t.twin_live) });
  if (t.twin_live) {
    const g = t.twin_live.guard;
    charts.swing.setLevels(g.enabled ? [{ v: g.limit_deg, color: '--crit' }, { v: -g.limit_deg, color: '--crit' }] : []);
  }
  charts.rpm.push(t.t, { m1: t.motors.rpm[0], m2: t.motors.rpm[1], m3: t.motors.rpm[2], m4: t.motors.rpm[3] });

  if (t.phase !== lastPhase) { setPhase(t.phase, LEVEL[t.phase] || 'neutral'); lastPhase = t.phase; }
  for (const n of t.notices) toast(n.text, n.level === 'critical' ? 'critical' : n.level === 'warning' ? 'warning' : 'info');
  if (telCount % 5 === 0) slowUpdate(t);
}

function slowUpdate(t) { // 10 Hz: numbers people read
  $('simtime').textContent = t.t.toFixed(3);
  $('rtf').textContent = t.sim.paused ? 'paused' : t.sim.realtime_factor.toFixed(2);
  $('rtf').parentElement.classList.toggle('lagging', t.sim.lagging);
  $('fwstate').textContent = `supervisor: ${t.supervisor.name} · planner: ${t.planner.name.toLowerCase()}` +
    `${t.supervisor.armed ? ' · armed' : ''}`;
  updateReadouts(t);
  // controls follow the firmware state
  const s = t.supervisor.state, pl = t.planner.state;
  const flying = t.supervisor.can_fly && pl !== 0;
  $('btn-arm').disabled = s !== 2;                       // pre-flight checks passed
  $('btn-disarm').disabled = !t.supervisor.armed;
  $('btn-takeoff').disabled = !(t.supervisor.can_fly && pl === 0);
  $('btn-goto').disabled = !flying;
  $('btn-hold').disabled = !flying;
  $('btn-land').disabled = !flying;
  $('btn-estop').disabled = t.supervisor.locked;
  const editable = t.contact.payload_editable;
  for (const id of ['btn-payload', 'btn-nopayload', 'pl-mass', 'pl-len']) $(id).disabled = !editable;
  $('payload-note').textContent = editable ? 'editable: on the ground, disarmed' : 'locked: land and disarm first';
  $('pl-current').textContent = t.swing.present
    ? `${(t.swing.mass_kg * 1000).toFixed(1)} g on ${t.swing.length_m.toFixed(3)} m` : 'none';
  if (document.activeElement !== $('noise')) $('noise').value = t.sim.noise;
  for (const b of document.querySelectorAll('#speed .seg-btn')) b.setAttribute('aria-pressed', String(+b.dataset.speed === t.sim.speed));
  $('btn-pause').textContent = t.sim.paused ? 'Resume' : 'Pause';
  const rec = t.recording;
  $('recbadge').hidden = !rec.active;
  $('btn-rec').classList.toggle('active', rec.active);
  $('rec-label').textContent = rec.active ? 'Stop and save' : 'Record';
  $('rec-path').textContent = rec.active ? `recording → ${rec.path}` : (rec.last ? `last flight: ${rec.last}` : 'not recording');
  if (t.twin) updateTwin(t.twin);
  if (t.twin_live) updateLive(t.twin_live, t);
}

// ------------------------------------------------------------------ M4: live twin panel + swing guard
function liveSeries(lv) {
  if (!lv || !lv.theta_deg || lv.status === 'inactive' || lv.status === 'no_identification') return {};
  const [x, y] = lv.theta_deg, [sx, sy] = lv.sigma_deg;
  return { ex: x, ey: y, exlo: x - 2 * sx, exhi: x + 2 * sx, eylo: y - 2 * sy, eyhi: y + 2 * sy };
}

const LIVE_LEVEL = { tracking: 'good', coasting: 'warn', stalled: 'serious', inactive: 'neutral', no_identification: 'warn' };

function updateLive(lv, t) {
  const f = (v, d) => (v === null || v === undefined ? '—' : (+v).toFixed(d));
  const nisBad = lv.nis.consistent === false;
  const level = lv.status === 'tracking' && nisBad ? 'warn' : (LIVE_LEVEL[lv.status] || 'neutral');
  $('live-pill').dataset.level = level;
  $('live-state').textContent = lv.status.replace('_', ' ').toUpperCase();
  const L = lv.params ? lv.params.length_m : null;
  const notes = {
    tracking: `tracking for ${f(lv.tracking_s, 1)} s`,
    coasting: 'predicting through missing rows',
    stalled: `no new estimate for ${f(lv.age_s, 2)} s`,
    inactive: L !== null ? `starts above ${f(L + 0.10, 2)} m (string taut): now ${f(lv.height_m, 2)} m` : 'inactive',
    no_identification: 'identify a payload flight first (Twin panel)',
  };
  $('live-note').textContent = (notes[lv.status] || '') + (lv.pending_params ? ' · new model from the next flight' : '');
  const has = !!lv.theta_deg && (lv.status === 'tracking' || lv.status === 'coasting' || lv.status === 'stalled');
  $('lv-tx').textContent = has ? `${f(lv.theta_deg[0], 2)}°` : '—';
  $('lv-ty').textContent = has ? `${f(lv.theta_deg[1], 2)}°` : '—';
  $('lv-sx').textContent = has ? f(2 * lv.sigma_deg[0], 2) : '—';
  $('lv-sy').textContent = has ? f(2 * lv.sigma_deg[1], 2) : '—';
  const tr = t.swing.present && t.swing.theta_deg[0] !== null ? t.swing.theta_deg : null;
  $('lv-trx').textContent = tr ? `${f(tr[0], 2)}°` : '—';
  $('lv-try').textContent = tr ? `${f(tr[1], 2)}°` : '—';
  const n = lv.nis;
  $('lv-nis').textContent = n.mean === null ? '—'
    : `${f(n.mean, 2)} in [${f(n.lo, 2)}, ${f(n.hi, 2)}] ${n.consistent === null ? '(filling)' : n.consistent ? 'consistent' : 'INCONSISTENT'}`;
  $('lv-nis').classList.toggle('bad', nisBad);
  const lat = lv.latency_ms;
  $('lv-lat').textContent = lat.mean_ms === null ? '—' : `${f(lat.mean_ms, 1)} · ${f(lat.p95_ms, 1)} ms`;
  const p = lv.params;
  $('lv-model').textContent = p ? `L ${f(p.length_m, 3)}±${f(p.length_std_m, 3)} m · μ ${f(p.mass_ratio, 3)} · ${f(p.frequency_hz, 2)} Hz` : 'no identification';
  $('lv-model').title = p && p.flight ? `identified on ${p.flight}` : '';
  // swing guard
  const g = lv.guard;
  if (document.activeElement !== $('guard-on')) $('guard-on').checked = g.enabled;
  if (document.activeElement !== $('guard-limit')) $('guard-limit').value = g.limit_deg;
  const metric = g.metric_deg === null ? '' : ` · |θ̂|+2σ ${f(g.metric_deg, 1)}°`;
  const ambient = g.ambient_deg === null || g.ambient_deg === undefined ? '' : ` · hover ${f(g.ambient_deg, 1)}°`;
  const nAct = g.actions ?? g.holds;
  const last = g.last ? ` · last ${g.last.action || 'hold'} t ${f(g.last.t, 1)} s` : '';
  $('guard-state').textContent = `${g.armed ? 'armed' : g.why}${metric}${ambient} · ${nAct} action${nAct === 1 ? '' : 's'}${last}`;
  $('guard-alert').hidden = !g.alert;
  if (g.alert) {
    const a = g.last;
    const what = a.action === 'slow' ? `SLOW-DOWN (${f(a.slow_duration_s, 1)} s)` : 'HOLD';
    $('guard-alert').textContent = `${what} sent by the twin at t ${f(a.t, 2)} s: |θ̂${a.axis}| + 2σ = ${f(a.metric_deg, 1)}° > ${f(a.limit_deg, 0)}°`;
  }
}

// ------------------------------------------------------------------ part C (twin) panel
function updateTwin(tw) {
  $('twin-status').textContent = tw.status;
  const r = tw.result;
  const f = (v, d) => (v === null || v === undefined ? '—' : (+v).toFixed(d));
  $('id-mass').textContent = r ? `${f(r.mass_g, 2)} g` : '—';
  $('id-mass-sd').textContent = r ? f(r.mass_std_g, 2) : '—';
  $('id-mass-true').textContent = r && r.true_mass_g !== null ? `${f(r.true_mass_g, 2)} g` : '—';
  $('id-len').textContent = r ? `${f(r.length_m, 4)} m` : '—';
  $('id-len-sd').textContent = r ? f(r.length_std_m, 4) : '—';
  $('id-len-true').textContent = r && r.true_length_m !== null ? `${f(r.true_length_m, 4)} m` : '—';
  $('btn-ident').disabled = !!tw.busy;
  $('btn-cal').disabled = !!tw.busy;
}

// ------------------------------------------------------------------ controls
function bind() {
  $('btn-arm').onclick = () => command('arm');
  $('btn-disarm').onclick = () => command('disarm');
  $('btn-takeoff').onclick = () => command('takeoff', { height: +$('to-h').value, duration: +$('to-t').value });
  $('btn-goto').onclick = () => {
    showTarget();
    command('go_to', { x: +$('go-x').value, y: +$('go-y').value, z: +$('go-z').value,
      yaw_deg: +$('go-yaw').value, duration: +$('go-t').value });
  };
  $('btn-hold').onclick = () => command('hold');
  $('btn-land').onclick = () => command('land', { height: 0.0 });
  const estop = () => command('emergency_stop');
  $('btn-estop').onclick = estop;
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); estop(); } });
  $('btn-payload').onclick = () => command('set_payload', { mass_g: +$('pl-mass').value, length_m: +$('pl-len').value },
    (r) => `bead set: ${(r.payload.mass * 1000).toFixed(1)} g on ${r.payload.cable_length.toFixed(3)} m`);
  $('btn-nopayload').onclick = () => command('set_payload', { none: true }, 'payload removed');
  $('noise').onchange = (e) => command('set_noise', { preset: e.target.value });
  for (const b of document.querySelectorAll('#speed .seg-btn')) b.onclick = () => command('set_speed', { speed: +b.dataset.speed });
  $('btn-pause').onclick = () => command('pause');
  $('btn-reset').onclick = () => command('reset', {}, (r) => (r.saved ? `rebooted; flight saved to ${r.saved}` : 'rebooted on the floor'));
  $('btn-rec').onclick = () => command(tel && tel.recording.active ? 'record_stop' : 'record_start', {},
    (r) => (tel && tel.recording.active ? `flight saved: ${r.path}` : `recording to ${r.path}`));
  $('btn-cal').onclick = () => command('calibration_hover', {}, 'calibration hover started');
  $('btn-ident').onclick = () => command('identify', {}, 'identification started');
  $('guard-on').onchange = (e) => command('set_guard', { enabled: e.target.checked },
    e.target.checked ? 'swing guard on' : 'swing guard off');
  $('guard-limit').onchange = (e) => command('set_guard', { limit_deg: +e.target.value },
    (r) => `swing guard limit ${r.guard.limit_deg}°`);
  for (const b of document.querySelectorAll('.view-tools .seg-btn')) {
    b.onclick = () => {
      view.setMode(b.dataset.cam);
      for (const o of document.querySelectorAll('.view-tools .seg-btn')) o.setAttribute('aria-pressed', String(o === b));
    };
  }
  $('follow').onchange = (e) => view.setFollow(e.target.checked);
}

let frameErrors = 0;
let lastFrame = 0;
function drawFrame() {
  lastFrame = performance.now();
  try { view.frame(); } catch (e) { if (frameErrors++ < 3) { console.error(e); toast(`3-D view: ${e.message}`, 'warning'); } }
  for (const c of Object.values(charts)) { try { c.draw(); } catch (e) { console.error(e); } }
}
function loop() {
  drawFrame();
  requestAnimationFrame(loop);
}
// watchdog: if requestAnimationFrame stalls (throttled or headless capture), keep drawing at 4 Hz
setInterval(() => { if (performance.now() - lastFrame > 250) drawFrame(); }, 250);
window.addEventListener('error', (e) => toast(`front-end error: ${e.message}`, 'warning'));

buildReadouts();
bind();
setPhase('CONNECTING', 'neutral');
connect();
requestAnimationFrame(loop);
