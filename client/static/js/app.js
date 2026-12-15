(() => {
  'use strict';

  // =============================================
  // THRESHOLD CONFIG — sesuai FastAPI backend
  // =============================================
  const THRESHOLDS = [
    { max: 4,        level: 'BAIK',                       color: '#00C853', bg: 'rgba(0,200,83,.12)' },
    { max: 10,       level: 'SEDANG',                     color: '#FFD600', bg: 'rgba(255,214,0,.12)' },
    { max: 15,       level: 'TIDAK SEHAT BAGI SENSITIF',  color: '#FF6D00', bg: 'rgba(255,109,0,.12)' },
    { max: 30,       level: 'TIDAK SEHAT',                color: '#D50000', bg: 'rgba(213,0,0,.12)' },
    { max: 60,       level: 'SANGAT TIDAK SEHAT',         color: '#6A1B9A', bg: 'rgba(106,27,154,.12)' },
    { max: Infinity, level: 'BERBAHAYA',                  color: '#9E9E9E', bg: 'rgba(33,33,33,.35)' },
  ];

  function getThreshold(co) {
    return THRESHOLDS.find(t => co < t.max) || THRESHOLDS[THRESHOLDS.length - 1];
  }

  // =============================================
  // DOM REFS
  // =============================================
  const form        = document.getElementById('predictForm');
  const btnPredict  = document.getElementById('btnPredict');
  const resultPanel = document.getElementById('resultPanel');
  const formError   = document.getElementById('formError');
  const modelBox    = document.getElementById('modelInfoBox');

  // =============================================
  // LOAD INFO MODEL SAAT HALAMAN BUKA
  // =============================================
  async function loadModelInfo() {
    try {
      const res = await fetch('/api/model-info');
      if (!res.ok) return;
      const data = await res.json();
      document.getElementById('infoMAE').textContent  = data.evaluation?.MAE  ?? '—';
      document.getElementById('infoRMSE').textContent = data.evaluation?.RMSE ?? '—';
      document.getElementById('infoR2').textContent   = data.evaluation?.R2   ?? '—';
      modelBox.hidden = false;
    } catch (_) {
      // Backend belum nyala, skip saja
    }
  }
  loadModelInfo();

  // =============================================
  // VALIDASI FORM
  // =============================================
  function validateForm() {
    let valid = true;
    Array.from(form.elements).forEach(el => {
      if (el.tagName === 'INPUT' && el.required) {
        if (el.value.trim() === '' || isNaN(parseFloat(el.value))) {
          el.classList.add('is-invalid');
          valid = false;
        } else {
          el.classList.remove('is-invalid');
        }
      }
    });
    return valid;
  }

  function clearError() {
    formError.hidden = true;
    formError.textContent = '';
    Array.from(form.elements).forEach(el => el.classList.remove('is-invalid'));
  }

  function showError(msg) {
    formError.textContent = msg;
    formError.hidden = false;
  }

  // =============================================
  // RENDER HASIL PREDIKSI
  // =============================================
  function renderResult(data) {
    const co     = data.predicted_co;
    const status = data.status;
    const th     = getThreshold(co);

    resultPanel.innerHTML = `
      <div class="result-card" style="--level-color:${th.color}; --level-bg:${th.bg}">
        <div class="result-header">
          <span class="result-label">Prediksi CO 1 Jam ke Depan</span>
          <span class="status-pill">
            <span class="dot"></span>
            ${escHtml(status.level)}
          </span>
        </div>

        <div class="co-value">
          ${co.toFixed(4)}<small>mg/m³</small>
        </div>

        <p class="result-desc">${escHtml(status.description)}</p>

        <div class="result-rec">
          <strong>Rekomendasi</strong>
          ${escHtml(status.recommendation)}
        </div>
      </div>
    `;
  }

  function renderLoading() {
    resultPanel.innerHTML = `
      <div class="empty-state">
        <span class="spinner-border" style="color:var(--accent);width:2rem;height:2rem;"></span>
        <p class="mt-3">Memproses prediksi…</p>
      </div>
    `;
  }

  function renderError(msg) {
    resultPanel.innerHTML = `
      <div class="empty-state">
        <i class="bi bi-exclamation-triangle" style="color:#ef4444"></i>
        <p style="color:#f87171">Prediksi Gagal</p>
        <small>${escHtml(msg)}</small>
      </div>
    `;
  }

  function escHtml(str) {
    return String(str ?? '').replace(/[&<>"']/g, c =>
      ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[c])
    );
  }

  // =============================================
  // SUBMIT FORM
  // =============================================
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearError();

    if (!validateForm()) {
      showError('Lengkapi semua field dengan nilai numerik yang valid.');
      return;
    }

    const payload = {
      CO_lag_1:     parseFloat(form.elements['CO_lag_1'].value),
      CO_lag_2:     parseFloat(form.elements['CO_lag_2'].value),
      CO_rolling_3: parseFloat(form.elements['CO_rolling_3'].value),
      PT08_S1_CO:   parseFloat(form.elements['PT08_S1_CO'].value),
      C6H6:         parseFloat(form.elements['C6H6'].value),
      NOx:          parseFloat(form.elements['NOx'].value),
      NO2:          parseFloat(form.elements['NO2'].value),
      T:            parseFloat(form.elements['T'].value),
      RH:           parseFloat(form.elements['RH'].value),
      AH:           parseFloat(form.elements['AH'].value),
    };

    btnPredict.disabled = true;
    btnPredict.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Memproses…';
    renderLoading();

    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
        body: JSON.stringify(payload),
      });

      const data = await res.json();

      if (!res.ok) {
        const msg = data.error || data.detail || 'Prediksi gagal.';
        showError(msg);
        renderError(msg);
        return;
      }

      renderResult(data);

    } catch (err) {
      const msg = 'Tidak dapat terhubung ke server. Pastikan backend berjalan.';
      showError(msg);
      renderError(msg);
    } finally {
      btnPredict.disabled = false;
      btnPredict.innerHTML = '<i class="bi bi-cpu"></i> Prediksi Kadar CO';
    }
  });

})();
