(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const COLORS = { good: '#10b981', warn: '#f59e0b', bad: '#ef4444' };
  const statusOf = (v) => (v < 4.4 ? 'good' : v <= 9.4 ? 'warn' : 'bad');
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  // ---------- Palet & medan warna (fungsi murni, bisa diuji terpisah) ----------
  const STOPS = [[0, [16, 185, 129]], [4.4, [245, 158, 11]], [9.4, [239, 68, 68]], [14, [157, 23, 77]]];
  function paletteColor(v) {
    if (v <= STOPS[0][0]) return STOPS[0][1];
    for (let i = 1; i < STOPS.length; i++) {
      if (v <= STOPS[i][0]) {
        const [v0, c0] = STOPS[i - 1], [v1, c1] = STOPS[i], t = (v - v0) / (v1 - v0);
        return [c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t];
      }
    }
    return STOPS[STOPS.length - 1][1];
  }
  // Sebaran visual: konsentrasi meluruh dari stasiun (bukan interpolasi data terukur)
  function renderField(ctx, w, h, sc, st, mpp, value) {
    const R = 4500 * (0.6 + 0.8 * Math.min(value, 14) / 14);
    const img = ctx.createImageData(w, h), d = img.data;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = (x * sc - st.x) * mpp, dy = (y * sc - st.y) * mpp;
        const g = Math.exp(-(dx * dx + dy * dy) / (R * R)), i = (y * w + x) * 4;
        if (g < 0.01) continue;
        const c = paletteColor(value * g);
        d[i] = c[0]; d[i + 1] = c[1]; d[i + 2] = c[2]; d[i + 3] = Math.round(255 * 0.72 * Math.pow(g, 0.7));
      }
    }
    ctx.putImageData(img, 0, 0);
  }
  window.AirField = { paletteColor, renderField, statusOf };

  // ---------- Data fallback ----------
  const FALLBACK_OPTIONS = Array.from({ length: 10 }, (_, i) => {
    const h = 18 + i;
    return { index: i, label: `${h >= 24 ? '11' : '10'}-03-2004 ${String(h % 24).padStart(2, '0')}:00` };
  });
  const FALLBACK_CHART = {
    labels: FALLBACK_OPTIONS.map((o) => o.label),
    actual: [2.6, 2.0, 2.2, 2.2, 1.6, 1.2, 1.2, 1.0, 0.9, 0.6],
    pred: [2.4, 2.1, 2.1, 2.0, 1.7, 1.3, 1.1, 1.0, 0.9, 0.7],
  };

  document.querySelectorAll('[data-jinja]').forEach((el) => {
    if (/\{\{|\{%/.test(el.textContent)) el.textContent = el.dataset.default;
  });

  const ds = $('flaskData').dataset;
  const isStatic = location.protocol === 'file:' || Object.values(ds).some((v) => v.includes('{{'));
  if (isStatic) document.querySelectorAll('[data-jinja-block]').forEach((el) => el.remove());

  let predValue = !isStatic && ds.hasPrediction === 'true' ? parseFloat(ds.predValue) : NaN;
  let waktuLabel = '';

  function readJSON(id, fallback) {
    try {
      const v = JSON.parse($(id).textContent);
      const ok = Array.isArray(v) ? v.length > 0 : v && Array.isArray(v.labels) && v.labels.length > 0;
      return ok ? v : fallback;
    } catch (e) { return fallback; }
  }

  const select = $('selected_index');
  const form = $('predictForm');
  const options = readJSON('waktuOptionsScript', FALLBACK_OPTIONS);
  if (isStatic || select.options.length === 0) {
    select.innerHTML = '';
    options.forEach((o) => select.add(new Option(o.label, o.index)));
  }
  if (!isStatic && ds.selectedIndex !== '') select.value = ds.selectedIndex;
  const currentIndex = () => { const n = parseInt(select.value, 10); return Number.isNaN(n) ? 0 : n; };
  function ensureOption(idx, label) {
    if (![...select.options].some((o) => +o.value === idx)) select.add(new Option(label || 'Jam ke-' + idx, idx));
    select.value = String(idx);
  }

  // ---------- Peta Leaflet ----------
  const center = [45.4642, 9.19];
  let map = null, marker = null, field = null, fieldOn = true;
  const makeIcon = (color) => L.divIcon({
    className: '', iconSize: [24, 24], iconAnchor: [12, 12],
    html: `<div class="pulse-marker" style="--marker-color: ${color};"><span class="pulse-ring"></span><span class="pulse-ring"></span><span class="pulse-ring"></span><span class="pulse-dot"></span></div>`,
  });
  function setLevel(v) {  // v: nilai prediksi (NaN = belum ada)
    if (!map) return;
    marker.setIcon(makeIcon(Number.isNaN(v) ? COLORS.good : COLORS[statusOf(v)]));
    field.value = v; field.redraw();
  }

  if (typeof L !== 'undefined') {
    map = L.map('map', { zoomControl: false, zoomAnimation: false }).setView(center, 11);
    map.createPane('field').style.zIndex = 250;
    map.createPane('labels').style.zIndex = 300;
    const ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/';
    const dark = L.tileLayer(ESRI + 'World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
      { maxNativeZoom: 16, maxZoom: 18, attribution: 'Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ' }).addTo(map);
    const labels = L.tileLayer(ESRI + 'World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
      { maxNativeZoom: 16, maxZoom: 18, pane: 'labels' }).addTo(map);
    let ok = 0, bad = 0, switched = false;   // cadangan jika tile Esri gagal dimuat
    dark.on('tileload', () => { ok++; });
    dark.on('tileerror', () => {
      if (++bad >= 4 && ok === 0 && !switched) {
        switched = true; map.removeLayer(dark); map.removeLayer(labels);
        L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
          { maxZoom: 19, className: 'osm-dark', attribution: '&copy; OpenStreetMap contributors' }).addTo(map);
      }
    });
    L.control.zoom({ position: 'bottomright' }).addTo(map);

    const pane = map.getPane('field'); pane.style.pointerEvents = 'none';
    const cv = document.createElement('canvas'); cv.className = 'field-canvas'; pane.appendChild(cv);
    const ctx = cv.getContext('2d'), SC = 3; let raf = 0;
    field = { value: NaN, redraw() { if (!raf) raf = requestAnimationFrame(draw); } };
    function draw() {
      raf = 0;
      const s = map.getSize(), w = Math.ceil(s.x / SC), h = Math.ceil(s.y / SC);
      cv.width = w; cv.height = h; cv.style.width = s.x + 'px'; cv.style.height = s.y + 'px';
      L.DomUtil.setPosition(cv, map.containerPointToLayerPoint([0, 0]));
      if (Number.isNaN(field.value) || !fieldOn) return;
      const st = map.latLngToContainerPoint(center);
      const mpp = 156543.03392 * Math.cos(center[0] * Math.PI / 180) / Math.pow(2, map.getZoom());
      renderField(ctx, w, h, SC, st, mpp, field.value);
    }
    map.on('move zoom resize', field.redraw);

    marker = L.marker(center, { icon: makeIcon(COLORS.good) }).addTo(map)
      .bindPopup('<b>Stasiun Pemantauan</b><br>Milano · Sistem Prediksi Kualitas Udara');
    setLevel(predValue);
  }
  function toggleLayer(btn, on, fn) { btn.classList.toggle('on', on); btn.setAttribute('aria-pressed', on); fn(on); }
  $('toggleField').addEventListener('click', (e) => {
    fieldOn = !fieldOn; toggleLayer(e.currentTarget, fieldOn, () => field && field.redraw());
  });
  $('toggleMarker').addEventListener('click', (e) => {
    const on = !e.currentTarget.classList.contains('on');
    toggleLayer(e.currentTarget, on, () => { if (map) on ? marker.addTo(map) : map.removeLayer(marker); });
  });

  // ---------- Banner ----------
  document.querySelectorAll('.banner').forEach((b) => {
    b.style.cursor = 'pointer'; b.title = 'Ketuk untuk menutup';
    b.addEventListener('click', () => { b.hidden = true; });
  });
  function showError(msg) {
    const b = $('jsError'); b.innerHTML = '<i class="bi bi-exclamation-triangle-fill"></i> ' + esc(msg);
    b.hidden = false; clearTimeout(b._t); b._t = setTimeout(() => { b.hidden = true; }, 6000);
  }

  // ---------- Hasil prediksi (tanpa reload) ----------
  function renderResult(d) {
    $('resultPanel').innerHTML =
      `<div class="pred-block"><div class="pred-value">${esc(d.prediction_text)} <small>mg/m³</small></div>` +
      `<span class="status-badge ${esc(d.status)}">${esc(d.status_label)}</span>` +
      `<p class="pred-meta">Perkiraan untuk <b id="waktuBerikutnya">${esc(d.waktu_berikutnya)}</b></p>` +
      `<p class="pred-meta">Kondisi sensor: CO ${esc(d.co_sebelumnya)} mg/m³ · ${esc(d.suhu)} °C · RH ${esc(d.kelembapan)}%</p></div>`;
  }
  function applyResult(d) {
    predValue = d.nilai_prediksi; waktuLabel = d.waktu_berikutnya;
    ensureOption(d.selected_index);
    renderResult(d);
    $('miniCo').textContent = d.co_sebelumnya; $('miniT').textContent = d.suhu; $('miniRh').textContent = d.kelembapan;
    document.querySelectorAll('.banner-error').forEach((b) => { b.hidden = true; });
    setLevel(predValue);
    if (chart) { chart.destroy(); chart = null; }
    syncStrip(d.selected_index);
  }

  let busy = false;
  async function requestPrediction() {
    if (busy) return false;
    busy = true;
    const btn = $('btnPredict'), label = btn.innerHTML;
    btn.disabled = true; btn.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Memproses…';
    try {
      const r = await fetch('/predict', { method: 'POST', headers: { Accept: 'application/json' }, body: new URLSearchParams(new FormData(form)) });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error_message || 'Prediksi gagal.');
      applyResult(data); return true;
    } catch (e) { showError(e.message); return false; }
    finally { btn.disabled = false; btn.innerHTML = label; busy = false; }
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    if (isStatic) {
      const n = $('staticNotice'); n.hidden = false;
      clearTimeout(n._t); n._t = setTimeout(() => { n.hidden = true; }, 6000);
      return;
    }
    requestPrediction();
  });

  // ---------- Timeline ----------
  const strip = $('strip');
  let tl = [];
  async function loadTimeline(centerIdx) {
    if (isStatic) {
      tl = FALLBACK_OPTIONS.map((o, i) => ({ index: o.index, label: o.label, pred: FALLBACK_CHART.pred[i] }));
    } else {
      try {
        const r = await fetch(`/api/forecast?center=${centerIdx}&count=48`, { headers: { Accept: 'application/json' } });
        tl = (await r.json()).items || [];
      } catch (e) { tl = []; }
    }
    renderStrip();
  }
  function renderStrip() {
    strip.innerHTML = '';
    if (!tl.length) { strip.innerHTML = '<span class="strip-empty">Timeline tidak tersedia</span>'; return; }
    tl.forEach((it, n) => {
      const hour = it.label.slice(11, 16), date = it.label.slice(0, 5);
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'cell'; b.dataset.index = it.index; b.setAttribute('role', 'option');
      b.style.setProperty('--c', COLORS[statusOf(it.pred)]);
      b.title = `${it.label} → prediksi ${Number(it.pred).toFixed(3)} mg/m³`;
      b.innerHTML = `<span class="bar"></span><small>${n === 0 || hour === '00:00' ? date : ''}</small><b>${hour}</b>`;
      b.addEventListener('click', () => goTo(it.index, it.label));
      strip.appendChild(b);
    });
    syncStrip(currentIndex());
  }
  function syncStrip(idx) {
    let active = null;
    strip.querySelectorAll('.cell').forEach((c) => {
      const on = +c.dataset.index === idx; c.classList.toggle('active', on); c.setAttribute('aria-selected', on);
      if (on) active = c;
    });
    if (active) strip.scrollTo({ left: active.offsetLeft - strip.clientWidth / 2 + active.offsetWidth / 2, behavior: 'smooth' });
    else if (!isStatic && tl.length) loadTimeline(idx);   // di luar jendela 48 jam -> muat ulang
  }
  async function goTo(idx, label) {
    ensureOption(idx, label); syncStrip(idx);
    return isStatic ? true : requestPrediction();
  }
  async function step(delta) {
    if (isStatic) {
      const i = select.selectedIndex + delta;
      if (i < 0 || i >= select.options.length) return false;
      select.selectedIndex = i; syncStrip(currentIndex()); return true;
    }
    const next = currentIndex() + delta;
    if (next < 0) return false;
    return goTo(next);
  }
  $('btnPrev').addEventListener('click', () => step(-1));
  $('btnNext').addEventListener('click', () => step(1));

  let timer = null;
  function setPlaying(on) {
    clearInterval(timer); timer = null;
    $('btnPlay').innerHTML = `<i class="bi bi-${on ? 'pause' : 'play'}-fill"></i>`;
    if (on) timer = setInterval(async () => { if (!busy && !(await step(1))) setPlaying(false); }, 1400);
  }
  $('btnPlay').addEventListener('click', () => setPlaying(!timer));

  loadTimeline(currentIndex());

  // ---------- Chart.js (lazy init saat modal tampil) ----------
  const base = readJSON('chartDataScript', FALLBACK_CHART);
  let chart = null;
  $('chartModal').addEventListener('shown.bs.modal', () => {
    if (chart) { chart.resize(); return; }
    if (typeof Chart === 'undefined') return;
    const labels = [...base.labels], actual = [...base.actual], pred = [...base.pred];
    const chosen = labels.map(() => null);
    if (!Number.isNaN(predValue)) {
      const w = $('waktuBerikutnya');
      labels.push(waktuLabel || (w ? w.textContent : 'Pilihan Anda'));
      actual.push(null); pred.push(null); chosen.push(predValue);
    }
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";
    const c = COLORS[statusOf(Number.isNaN(predValue) ? 0 : predValue)];
    chart = new Chart($('predictionChart'), {
      type: 'line',
      data: { labels, datasets: [
        { label: 'Aktual', data: actual, borderColor: '#2dd4bf', backgroundColor: 'rgba(45,212,191,.12)', tension: 0.3, pointRadius: 2, fill: true },
        { label: 'Prediksi', data: pred, borderColor: '#fb923c', borderDash: [6, 4], tension: 0.3, pointRadius: 2 },
        { label: 'Prediksi pilihan Anda', data: chosen, borderColor: c, backgroundColor: c, pointRadius: 7, showLine: false },
      ] },
      options: {
        responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        scales: {
          x: { grid: { color: 'rgba(148,163,184,.12)' }, ticks: { maxTicksLimit: 8 } },
          y: { grid: { color: 'rgba(148,163,184,.12)' }, title: { display: true, text: 'CO (mg/m³)' }, beginAtZero: true },
        },
      },
    });
  });
})();