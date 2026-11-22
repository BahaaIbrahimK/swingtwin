// Scrolling strip charts on a plain 2-D canvas (no chart library: the lab is offline).
// One y-axis per chart, 2 px lines, dashed reference lines (setpoints, truth), recessive grid,
// legend with live values, hover crosshair + tooltip. Series colours come from CSS custom
// properties (--s1..--s4). Optional uncertainty bands (lo/hi keys filled in the series colour)
// and horizontal reference levels (e.g. the swing guard's limit), drawn only when in view.

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function niceStep(span, target) {
  const raw = span / Math.max(1, target);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / mag;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag;
}

function fmt(v, digits) {
  return v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(digits);
}

export class StripChart {
  /**
   * @param {HTMLElement} el  the <figure> to fill
   * @param {{title:string, unit:string, digits:number, window?:number, minSpan:number,
   *          series:{key:string,label:string,color:string,dash?:boolean}[],
   *          bands?:{lo:string,hi:string,color:string}[]}} opt
   */
  constructor(el, opt) {
    this.el = el;
    this.opt = { window: 20, bands: [], ...opt };
    this.t = [];
    this.levels = []; // [{v, color}] horizontal reference levels
    const keys = [...opt.series.map((s) => s.key), ...(opt.bands || []).flatMap((b) => [b.lo, b.hi])];
    this.data = Object.fromEntries(keys.map((k) => [k, []]));
    this.dirty = true;
    this.hoverX = null;

    const head = document.createElement('figcaption');
    head.className = 'chart-head';
    head.innerHTML = `<span class="chart-title">${opt.title} <span class="unit">(${opt.unit})</span></span>`;
    const legend = document.createElement('span');
    legend.className = 'chart-legend';
    this.valueEls = {};
    for (const s of opt.series) {
      const item = document.createElement('span');
      item.innerHTML = `<i class="sw${s.dash ? ' dash' : ''}"></i>${s.label}<span class="val">—</span>`;
      item.querySelector('.sw').style.borderColor = css(s.color) || s.color;
      this.valueEls[s.key] = item.querySelector('.val');
      legend.appendChild(item);
    }
    head.appendChild(legend);
    this.legendItems = Object.fromEntries(Object.entries(this.valueEls).map(([k, v]) => [k, v.parentElement]));
    this.canvas = document.createElement('canvas');
    this.tip = document.createElement('div');
    this.tip.className = 'chart-tip';
    this.tip.hidden = true;
    el.append(head, this.canvas, this.tip);
    this.ctx = this.canvas.getContext('2d');

    new ResizeObserver(() => { this.resize(); }).observe(this.canvas);
    this.canvas.addEventListener('mousemove', (e) => {
      const r = this.canvas.getBoundingClientRect();
      this.hoverX = e.clientX - r.left;
      this.dirty = true;
    });
    this.canvas.addEventListener('mouseleave', () => { this.hoverX = null; this.tip.hidden = true; this.dirty = true; });
    this.colors = {};
    this.resize();
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = w; this.h = h;
    this.dirty = true;
  }

  clear() {
    this.t.length = 0;
    for (const k in this.data) this.data[k].length = 0;
    this.dirty = true;
  }

  /** Hide the legend entries of series the server never sends (e.g. no twin attached). */
  hideSeries(keys) {
    for (const k of keys) if (this.legendItems[k]) this.legendItems[k].hidden = true;
  }

  setLevels(levels) {
    const same = levels.length === this.levels.length && levels.every((l, i) => l.v === this.levels[i].v);
    if (!same) { this.levels = levels; this.dirty = true; }
  }

  push(t, values) {
    if (this.t.length && t < this.t[this.t.length - 1]) this.clear(); // the simulator was reset
    this.t.push(t);
    for (const k in this.data) {
      const v = values[k];
      this.data[k].push(v === undefined || v === null || !Number.isFinite(v) ? null : v);
    }
    const t0 = t - this.opt.window - 1;
    let drop = 0;
    while (drop < this.t.length && this.t[drop] < t0) drop++;
    if (drop > 0) {
      this.t.splice(0, drop);
      for (const k in this.data) this.data[k].splice(0, drop);
    }
    for (const s of this.opt.series) {
      const v = values[s.key];
      this.valueEls[s.key].textContent = fmt(v, this.opt.digits);
    }
    this.dirty = true;
  }

  draw() {
    if (!this.dirty || !this.w) return;
    this.dirty = false;
    const { ctx, w, h, opt } = this;
    const L = 46, R = 8, T = 6, B = 18;
    const pw = w - L - R, ph = h - T - B;
    ctx.clearRect(0, 0, w, h);
    const grid = css('--line'), axis = css('--line-strong'), muted = css('--muted');
    for (const s of opt.series) this.colors[s.key] = css(s.color) || s.color;

    const n = this.t.length;
    const tEnd = n ? this.t[n - 1] : opt.window;
    const tStart = tEnd - opt.window;
    // y range over the visible window
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) {
      if (this.t[i] < tStart) continue;
      for (const k in this.data) {
        const v = this.data[k][i];
        if (v !== null) { if (v < lo) lo = v; if (v > hi) hi = v; }
      }
    }
    if (!Number.isFinite(lo)) { lo = -opt.minSpan / 2; hi = opt.minSpan / 2; }
    if (hi - lo < opt.minSpan) { const c = (hi + lo) / 2; lo = c - opt.minSpan / 2; hi = c + opt.minSpan / 2; }
    const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
    const step = niceStep(hi - lo, 4);
    const X = (t) => L + ((t - tStart) / opt.window) * pw;
    const Y = (v) => T + (1 - (v - lo) / (hi - lo)) * ph;

    // grid + y labels
    ctx.font = '10px ' + css('--mono');
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    ctx.lineWidth = 1;
    const yDigits = Math.max(0, -Math.floor(Math.log10(step)));
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.strokeStyle = Math.abs(v) < step * 1e-6 ? axis : grid;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke();
      ctx.fillStyle = muted;
      ctx.fillText((Math.abs(v) < step * 1e-6 ? 0 : v).toFixed(yDigits), L - 6, y);
    }
    // x labels: absolute sim time every 5 s
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let t = Math.ceil(tStart / 5) * 5; t <= tEnd; t += 5) {
      const x = Math.round(X(t)) + 0.5;
      ctx.strokeStyle = grid;
      ctx.beginPath(); ctx.moveTo(x, T + ph); ctx.lineTo(x, T + ph + 3); ctx.stroke();
      ctx.fillStyle = muted;
      ctx.fillText(`${t.toFixed(0)} s`, x, T + ph + 5);
    }
    ctx.strokeStyle = axis;
    ctx.beginPath(); ctx.moveTo(L + 0.5, T); ctx.lineTo(L + 0.5, T + ph); ctx.lineTo(L + pw, T + ph + 0.5); ctx.stroke();

    // bands, then reference levels, then series (dashed references first, so the main lines sit on top)
    ctx.save();
    ctx.beginPath(); ctx.rect(L, T, pw, ph); ctx.clip();
    for (const b of opt.bands) {
      ctx.fillStyle = css(b.color) || b.color;
      ctx.globalAlpha = 0.2;
      const lo_ = this.data[b.lo], hi_ = this.data[b.hi];
      let i = 0;
      while (i < n) { // one polygon per run of defined samples
        while (i < n && (lo_[i] === null || hi_[i] === null || this.t[i] < tStart - 0.1)) i++;
        const i0 = i;
        while (i < n && lo_[i] !== null && hi_[i] !== null) i++;
        if (i - i0 < 2) continue;
        ctx.beginPath();
        for (let k = i0; k < i; k++) ctx.lineTo(X(this.t[k]), Y(hi_[k]));
        for (let k = i - 1; k >= i0; k--) ctx.lineTo(X(this.t[k]), Y(lo_[k]));
        ctx.closePath(); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    for (const l of this.levels) {
      if (l.v < lo || l.v > hi) continue;
      const y = Math.round(Y(l.v)) + 0.5;
      ctx.strokeStyle = css(l.color) || l.color;
      ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke();
    }
    const order = [...opt.series].sort((a, b) => (b.dash ? 1 : 0) - (a.dash ? 1 : 0));
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    for (const s of order) {
      ctx.strokeStyle = this.colors[s.key];
      ctx.lineWidth = s.dash ? 1.5 : 2;
      ctx.setLineDash(s.dash ? [5, 4] : []);
      ctx.beginPath();
      let pen = false;
      const d = this.data[s.key];
      for (let i = 0; i < n; i++) {
        const v = d[i];
        if (v === null || this.t[i] < tStart - 0.1) { pen = false; continue; }
        const x = X(this.t[i]), y = Y(v);
        if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
      }
      ctx.stroke();
    }
    ctx.restore();
    ctx.setLineDash([]);

    // hover crosshair + tooltip
    if (this.hoverX !== null && n && this.hoverX >= L && this.hoverX <= L + pw) {
      const th = tStart + ((this.hoverX - L) / pw) * opt.window;
      let i = 0, best = Infinity;
      for (let k = 0; k < n; k++) { const dd = Math.abs(this.t[k] - th); if (dd < best) { best = dd; i = k; } }
      const x = Math.round(X(this.t[i])) + 0.5;
      ctx.strokeStyle = css('--ink-2');
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, T + ph); ctx.stroke();
      let rows = `<div class="r"><span>t</span><span>${this.t[i].toFixed(2)} s</span></div>`;
      for (const s of opt.series) {
        const v = this.data[s.key][i];
        if (v !== null) {
          ctx.fillStyle = this.colors[s.key];
          ctx.strokeStyle = css('--surface');
          ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(x, Y(v), 4, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        }
        rows += `<div class="r"><span>${s.label}</span><span>${fmt(v, opt.digits)}</span></div>`;
      }
      this.tip.innerHTML = rows;
      this.tip.hidden = false;
      const left = x + 12 + 140 > w ? x - 12 - this.tip.offsetWidth : x + 12;
      this.tip.style.left = `${left}px`;
      this.tip.style.top = `${30}px`;
    }
  }
}
