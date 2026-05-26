/* ── VehicleIQ Dashboard – app.js ── */

const API   = window.location.origin;
const WS_URL = `ws://${window.location.host}/ws/live`;

// ─────────────────────────────────────────────────────────────
// STATE
// ─────────────────────────────────────────────────────────────
let charts      = {};
let logRows     = [];
let approvedMap = {};
let alertRows   = [];
let ws          = null;
let configDebounce = {};

// ─────────────────────────────────────────────────────────────
// INIT
// ─────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  startClock();
  setupTabs();
  connectWS();
  initCharts();
  loadConfig();
  loadLogs();
  loadApproved();
  loadAlerts();
  loadAnalytics();
  // Poll status every 3 s as fallback if WS disconnects
  setInterval(async () => {
    try {
      const d = await apiFetch('/api/status');
      updateKPIs({...d, type:'heartbeat'});
      updateBadges({...d, type:'heartbeat'});
    } catch(e){}
  }, 3000);
});

// ─────────────────────────────────────────────────────────────
// CLOCK
// ─────────────────────────────────────────────────────────────
function startClock() {
  function tick() {
    const now = new Date();
    document.getElementById('clock').textContent =
      now.toLocaleDateString('en-IN', { weekday:'short', day:'2-digit', month:'short' })
      + '  ' + now.toLocaleTimeString('en-IN', { hour12: false });
  }
  tick(); setInterval(tick, 1000);
}

// ─────────────────────────────────────────────────────────────
// TABS
// ─────────────────────────────────────────────────────────────
const TAB_TITLES = {
  live:'Live Feed', analytics:'Analytics',
  logs:'Vehicle Logs', security:'Security', settings:'Settings'
};

function setupTabs() {
  document.querySelectorAll('.nav-item').forEach(a => {
    a.addEventListener('click', e => {
      e.preventDefault();
      const tab = a.dataset.tab;
      document.querySelectorAll('.nav-item').forEach(x => x.classList.remove('active'));
      a.classList.add('active');
      document.querySelectorAll('.tab-content').forEach(s => s.classList.remove('active'));
      document.getElementById('tab-' + tab).classList.add('active');
      document.getElementById('page-title').textContent = TAB_TITLES[tab];
      if (tab === 'analytics')  loadAnalytics();
      if (tab === 'logs')       loadLogs();
      if (tab === 'security')   { loadAlerts(); loadApproved(); }
    });
  });
}

function toggleSidebar() {
  document.getElementById('sidebar').classList.toggle('collapsed');
  document.querySelector('.main').classList.toggle('expanded');
}

// ─────────────────────────────────────────────────────────────
// WEBSOCKET
// ─────────────────────────────────────────────────────────────
function connectWS() {
  try {
    ws = new WebSocket(WS_URL);
    ws.onopen = () => {
      setConnStatus(true);
    };
    ws.onmessage = e => {
      const msg = JSON.parse(e.data);
      handleWSmsg(msg);
    };
    ws.onclose = () => {
      setConnStatus(false);
      setTimeout(connectWS, 3000);
    };
    ws.onerror = () => ws.close();
  } catch (err) {
    setConnStatus(false);
    setTimeout(connectWS, 5000);
  }
}

function setConnStatus(online) {
  const dot   = document.getElementById('conn-dot');
  const label = document.getElementById('conn-label');
  dot.className   = 'status-dot' + (online ? ' online' : '');
  label.textContent = online ? 'Connected' : 'Reconnecting…';
}

function handleWSmsg(msg) {
  if (msg.type === 'snapshot' || msg.type === 'heartbeat') {
    updateKPIs(msg);
    updateBadges(msg);
    return;
  }
  if (msg.type === 'crossing') {
    prependPlateItem(msg);
    flashKPIs();
    return;
  }
  if (msg.type === 'alert' || msg.type === 'parking_alert') {
    prependAlertItem(msg);
    bump('kpi-alerts');
    return;
  }
  if (msg.type === 'plate_update') {
    loadLogs();
    loadAlerts();
    return;
  }
}

// ─────────────────────────────────────────────────────────────
// KPI UPDATE
// ─────────────────────────────────────────────────────────────
function updateKPIs(data) {
  const io  = data.io  || {};
  const pk  = data.parking || {};
  const sec = data.security || {};

  setText('kpi-in',    io.total_in   ?? 0);
  setText('kpi-out',   io.total_out  ?? 0);
  const occ = pk.occupied ?? 0;
  const tot = pk.total    ?? 0;
  setText('kpi-park', `${occ} / ${tot}`);
  const pct = tot ? Math.round(occ / tot * 100) : 0;
  document.getElementById('park-bar').style.width = pct + '%';
  setText('kpi-auth',   sec.authorized   ?? 0);
  setText('kpi-unauth', sec.unauthorized ?? 0);

  setText('io-fps',   io.fps  !== undefined ? io.fps  + ' fps' : '—');
  setText('park-fps', pk.fps  !== undefined ? pk.fps  + ' fps' : '—');

  const alist = data.alerts || [];
  setText('kpi-alerts', alist.length);
  setText('alert-count-badge', alist.length);

  // recent plates
  const plates = data.recent_plates || [];
  const pList = document.getElementById('plate-list');
  if (plates.length) {
    pList.innerHTML = '';
    plates.forEach(p => pList.appendChild(buildPlateItem(p)));
  } else if (!pList.children.length || pList.querySelector('.empty-msg')) {
    pList.innerHTML = '<div class="empty-msg">No plates detected yet</div>';
  }

  // live alerts
  const alerts = data.alerts || [];
  const ticker = document.getElementById('alert-ticker');
  if (alerts.length) {
    ticker.innerHTML = '';
    alerts.slice(0, 6).forEach(a => ticker.appendChild(buildAlertItem(a)));
  }

  // update gauge
  if (charts.gauge) updateGauge(pct);
  document.getElementById('gauge-label').textContent = pct + '%';

  // types mini chart
  if (charts.typeMini && data.vehicle_types) {
    const labels = Object.keys(data.vehicle_types);
    const vals   = Object.values(data.vehicle_types);
    charts.typeMini.data.labels = labels;
    charts.typeMini.data.datasets[0].data = vals;
    charts.typeMini.update('none');
  }
}

function updateBadges(data) {
  const io = data.io || {};
  const pk = data.parking || {};
  const ioBadge = document.getElementById('io-badge');
  const pkBadge = document.getElementById('park-badge');
  ioBadge.textContent = io.running ? `IO: ${io.fps ?? 0} fps` : 'IO: Stopped';
  ioBadge.className   = 'badge ' + (io.running ? 'badge-green' : 'badge-red');
  pkBadge.textContent = pk.running ? `Parking: ${pk.fps ?? 0} fps` : 'Parking: Stopped';
  pkBadge.className   = 'badge ' + (pk.running ? 'badge-green' : 'badge-red');

  setText('io-status-txt',   io.running ? '● Running' : '○ Stopped');
  setText('park-status-txt', pk.running ? '● Running' : '○ Stopped');
}

// ─────────────────────────────────────────────────────────────
// PLATE / ALERT ITEMS
// ─────────────────────────────────────────────────────────────
function buildPlateItem(p) {
  const el = document.createElement('div');
  el.className = 'plate-item';
  el.innerHTML = `
    <span class="plate-badge">${p.plate || '—'}</span>
    <span class="${p.direction === 'IN' ? 'dir-in' : 'dir-out'}">${p.direction || '—'}</span>
    <span style="color:var(--text-3);font-size:11px">${p.time || ''}</span>`;
  return el;
}

function buildAlertItem(a) {
  const el = document.createElement('div');
  el.className = 'alert-item';
  el.innerHTML = `<span class="alert-icon">🚨</span>
    <div>
      <div style="font-weight:600;color:var(--red)">${a.detail || a.type || 'Alert'}</div>
      <div style="color:var(--text-3)">${a.plate || ''} &nbsp;·&nbsp; ${a.time || ''}</div>
    </div>`;
  return el;
}

function prependPlateItem(msg) {
  const el = document.getElementById('plate-list');
  const item = buildPlateItem({ plate: msg.plate, direction: msg.direction, time: msg.time });
  el.prepend(item);
  while (el.children.length > 10) el.removeChild(el.lastChild);
}

function prependAlertItem(msg) {
  const el = document.getElementById('alert-ticker');
  const item = buildAlertItem({ type: msg.type, detail: msg.detail, plate: msg.plate, time: msg.time });
  el.prepend(item);
  while (el.children.length > 6) el.removeChild(el.lastChild);
}

function flashKPIs() {
  ['kpi-in','kpi-out'].forEach(id => {
    const el = document.getElementById(id);
    el.style.color = 'var(--cyan)';
    setTimeout(() => el.style.color = '', 600);
  });
}

// ─────────────────────────────────────────────────────────────
// CHARTS
// ─────────────────────────────────────────────────────────────
const CHART_DEFAULTS = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: { legend: { labels: { color: '#94a3b8', font: { family: 'Inter' } } } },
};

function initCharts() {
  const C = Chart;

  // Hourly bar
  charts.hourly = new C(document.getElementById('hourly-chart'), {
    type: 'bar',
    data: {
      labels: Array.from({length:24}, (_,i) => `${String(i).padStart(2,'0')}:00`),
      datasets: [
        { label:'IN',  data: new Array(24).fill(0),
          backgroundColor: 'rgba(16,185,129,.65)', borderRadius: 4 },
        { label:'OUT', data: new Array(24).fill(0),
          backgroundColor: 'rgba(239,68,68,.65)',  borderRadius: 4 },
      ]
    },
    options: { ...CHART_DEFAULTS,
      scales: {
        x: { ticks: { color:'#64748b', maxTicksLimit:12 }, grid: { color:'#1e293b' } },
        y: { ticks: { color:'#64748b' }, grid: { color:'#1e293b' }, beginAtZero: true }
      }
    }
  });

  // Daily line
  charts.daily = new C(document.getElementById('daily-chart'), {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        { label:'IN',  data:[], borderColor:'#10b981', backgroundColor:'rgba(16,185,129,.1)',
          fill:true, tension:.35, pointRadius:4 },
        { label:'OUT', data:[], borderColor:'#ef4444', backgroundColor:'rgba(239,68,68,.1)',
          fill:true, tension:.35, pointRadius:4 },
      ]
    },
    options: { ...CHART_DEFAULTS,
      scales: {
        x: { ticks: { color:'#64748b' }, grid: { color:'#1e293b' } },
        y: { ticks: { color:'#64748b' }, grid: { color:'#1e293b' }, beginAtZero: true }
      }
    }
  });

  // Type doughnut (analytics tab)
  charts.typeMain = new C(document.getElementById('type-chart'), {
    type: 'doughnut',
    data: {
      labels: ['Car','Motorcycle','Bus','Truck'],
      datasets: [{ data:[0,0,0,0],
        backgroundColor:['#06b6d4','#8b5cf6','#f59e0b','#10b981'],
        borderWidth:0, hoverOffset:6 }]
    },
    options: { ...CHART_DEFAULTS, cutout: '65%' }
  });

  // Type mini (live tab)
  charts.typeMini = new C(document.getElementById('type-mini-chart'), {
    type: 'doughnut',
    data: {
      labels: ['Car','Motorcycle','Bus','Truck'],
      datasets: [{ data:[0,0,0,0],
        backgroundColor:['#06b6d4','#8b5cf6','#f59e0b','#10b981'],
        borderWidth:0 }]
    },
    options: { ...CHART_DEFAULTS, cutout: '60%', plugins: { legend: { position:'bottom', labels:{ color:'#64748b', font:{size:11}} } } }
  });

  // Gauge (doughnut hack)
  charts.gauge = new C(document.getElementById('gauge-chart'), {
    type: 'doughnut',
    data: {
      datasets: [{ data:[0,100],
        backgroundColor:['#06b6d4','#1e293b'],
        borderWidth:0 }]
    },
    options: { ...CHART_DEFAULTS, cutout:'72%', rotation:-90, circumference:180,
      plugins:{ legend:{display:false}, tooltip:{enabled:false} } }
  });
}

function updateGauge(pct) {
  const ds = charts.gauge.data.datasets[0];
  ds.data = [pct, 100 - pct];
  const color = pct >= 90 ? '#ef4444' : pct >= 75 ? '#f59e0b' : '#06b6d4';
  ds.backgroundColor[0] = color;
  charts.gauge.update('none');
}

async function loadAnalytics() {
  try {
    const [hr, dy, sm] = await Promise.all([
      apiFetch('/api/analytics/hourly'),
      apiFetch('/api/analytics/daily'),
      apiFetch('/api/analytics/summary'),
    ]);

    // hourly
    if (hr && charts.hourly) {
      charts.hourly.data.datasets[0].data = hr.map(h => h.in);
      charts.hourly.data.datasets[1].data = hr.map(h => h.out);
      charts.hourly.update();
    }
    // daily
    if (dy && charts.daily) {
      charts.daily.data.labels              = dy.map(d => d.label);
      charts.daily.data.datasets[0].data   = dy.map(d => d.in);
      charts.daily.data.datasets[1].data   = dy.map(d => d.out);
      charts.daily.update();
    }
    // summary
    if (sm) {
      setText('sum-peak',   sm.peak_hour !== undefined ? `${sm.peak_hour}:00` : '—');
      setText('sum-total',  sm.total_in ?? 0);
      setText('sum-unauth', sm.unauthorized_today ?? 0);

      // type charts
      const types  = sm.vehicle_types || {};
      const labels = Object.keys(types);
      const vals   = Object.values(types);
      if (charts.typeMain) {
        charts.typeMain.data.labels = labels;
        charts.typeMain.data.datasets[0].data = vals;
        charts.typeMain.update();
      }
    }
  } catch (e) { console.warn('Analytics load:', e); }
}

// ─────────────────────────────────────────────────────────────
// VEHICLE LOGS TABLE
// ─────────────────────────────────────────────────────────────
async function loadLogs() {
  try {
    logRows = await apiFetch('/api/logs?limit=300') || [];
    renderLogs(logRows);
  } catch (e) { console.warn('Logs:', e); }
}

function renderLogs(rows) {
  const tbody = document.getElementById('log-body');
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="empty-msg">No records yet</td></tr>';
    return;
  }
  tbody.innerHTML = rows.slice().reverse().map(r => {
    const dir   = r['Direction'] || '';
    const auth  = r['Authorized'] || '';
    const rc    = dir === 'IN' ? 'row-in' : 'row-out';
    const ap    = auth === 'Yes'
      ? '<span class="pill pill-green">✓ Auth</span>'
      : '<span class="pill pill-red">✗ Unauth</span>';
    return `<tr class="${rc}">
      <td>${r['Time'] || '—'}</td>
      <td><b style="color:var(--cyan);font-family:monospace">${r['Plate'] || '—'}</b></td>
      <td>${r['Vehicle Type'] || '—'}</td>
      <td><span class="pill ${dir==='IN'?'pill-green':'pill-red'}">${dir}</span></td>
      <td>${r['Location'] || '—'}</td>
      <td>${ap}</td>
      <td>${r['Confidence'] || '—'}</td>
    </tr>`;
  }).join('');
}

function filterLogs() {
  const q    = document.getElementById('log-search').value.toLowerCase();
  const dir  = document.getElementById('log-dir-filter').value;
  const auth = document.getElementById('log-auth-filter').value;
  const filtered = logRows.filter(r =>
    (!q    || Object.values(r).join(' ').toLowerCase().includes(q)) &&
    (!dir  || r['Direction'] === dir) &&
    (!auth || r['Authorized'] === auth));
  renderLogs(filtered);
}

// ─────────────────────────────────────────────────────────────
// ALERTS TABLE
// ─────────────────────────────────────────────────────────────
async function loadAlerts() {
  try {
    alertRows = await apiFetch('/api/alerts?limit=100') || [];
    renderAlerts(alertRows);
    setText('alert-count-badge', alertRows.length);
    setText('kpi-alerts', alertRows.length);
  } catch (e) { console.warn('Alerts:', e); }
}

function renderAlerts(rows) {
  const tbody = document.getElementById('alert-body');
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty-msg">No alerts</td></tr>';
    return;
  }
  tbody.innerHTML = rows.slice().reverse().map(r =>
    `<tr class="row-alert">
      <td>${r['Time'] || '—'}</td>
      <td><span class="pill pill-red">${r['Alert Type'] || '—'}</span></td>
      <td><b style="color:var(--cyan);font-family:monospace">${r['Plate'] || '—'}</b></td>
      <td>${r['Details'] || '—'}</td>
      <td>${r['Resolved'] === 'Yes' ? '✅' : '❌'}</td>
    </tr>`
  ).join('');
}

// ─────────────────────────────────────────────────────────────
// APPROVED VEHICLES
// ─────────────────────────────────────────────────────────────
async function loadApproved() {
  try {
    approvedMap = await apiFetch('/api/vehicles/approved') || {};
    renderApproved(approvedMap);
  } catch (e) { console.warn('Approved:', e); }
}

function renderApproved(map) {
  const tbody = document.getElementById('approved-body');
  const entries = Object.entries(map);
  if (!entries.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty-msg">No approved vehicles</td></tr>';
    return;
  }
  tbody.innerHTML = entries.map(([plate, v]) =>
    `<tr>
      <td><b style="color:var(--cyan);font-family:monospace">${plate}</b></td>
      <td>${v.owner || '—'}</td>
      <td><span class="pill pill-blue">${v.category || '—'}</span></td>
      <td>${v.valid || '—'}</td>
      <td><button class="btn-xs btn-danger" onclick="removeVehicle('${plate}')">Remove</button></td>
    </tr>`
  ).join('');
}

function filterApproved() {
  const q = document.getElementById('appr-search').value.toLowerCase();
  const filtered = {};
  for (const [p, v] of Object.entries(approvedMap)) {
    if (!q || p.toLowerCase().includes(q) ||
        (v.owner || '').toLowerCase().includes(q))
      filtered[p] = v;
  }
  renderApproved(filtered);
}

function showAddVehicleModal() {
  document.getElementById('add-vehicle-modal').classList.add('open');
}

function closeModal(e) {
  if (!e || e.target === document.getElementById('add-vehicle-modal')) {
    document.getElementById('add-vehicle-modal').classList.remove('open');
  }
}

async function addVehicle() {
  const plate = document.getElementById('new-plate').value.trim().toUpperCase();
  const owner = document.getElementById('new-owner').value.trim();
  if (!plate || !owner) { showToast('Plate and owner are required', 'error'); return; }
  const body = {
    plate, owner,
    category:    document.getElementById('new-cat').value,
    valid_until: document.getElementById('new-valid').value,
    notes:       document.getElementById('new-notes').value,
  };
  try {
    await apiPost('/api/vehicles/approved', body);
    showToast('Vehicle added ✓', 'success');
    closeModal();
    ['new-plate','new-owner','new-notes'].forEach(id =>
      document.getElementById(id).value = '');
    loadApproved();
  } catch (e) { showToast('Failed to add vehicle', 'error'); }
}

async function removeVehicle(plate) {
  if (!confirm(`Remove ${plate} from approved list?`)) return;
  try {
    await apiDelete(`/api/vehicles/approved/${plate}`);
    showToast('Vehicle removed', 'success');
    loadApproved();
  } catch (e) { showToast('Failed to remove', 'error'); }
}

// ─────────────────────────────────────────────────────────────
// ENGINE CONTROLS
// ─────────────────────────────────────────────────────────────
async function startEngine() {
  const ioSrc   = document.getElementById('cfg-io-src').value.trim();
  const pkSrc   = document.getElementById('cfg-park-src').value.trim();
  const body    = {};
  if (ioSrc) body.io_source      = ioSrc;
  if (pkSrc) body.parking_source = pkSrc;
  try {
    const r = await apiPost('/api/engine/start', body);
    showToast('Engine started ✓', 'success');
    // refresh MJPEG streams
    refreshStream('io-feed',   '/stream/io');
    refreshStream('park-feed', '/stream/parking');
  } catch (e) { showToast('Failed to start engine', 'error'); }
}

async function stopEngine() {
  try {
    await apiPost('/api/engine/stop', {});
    showToast('Engine stopped', 'success');
  } catch (e) { showToast('Failed to stop engine', 'error'); }
}

function refreshStream(imgId, src) {
  const img   = document.getElementById(imgId);
  const phId  = imgId === 'io-feed' ? 'io-placeholder' : 'park-placeholder';
  const ph    = document.getElementById(phId);
  // force reload with cache-buster
  img.src = src + '?t=' + Date.now();
  img.style.display = 'block';
  if (ph) ph.style.display = 'none';
  img.onerror = () => {
    img.style.display = 'none';
    if (ph) ph.style.display = 'flex';
  };
}

async function applySource(which) {
  const ioSrc = document.getElementById('cfg-io-src').value.trim();
  const pkSrc = document.getElementById('cfg-park-src').value.trim();
  const body  = which === 'io'
    ? { io_source: ioSrc }
    : { parking_source: pkSrc };
  try {
    await apiPost('/api/engine/start', body);
    showToast('Source applied ✓', 'success');
    if (which === 'io')      refreshStream('io-feed',   '/stream/io');
    else                     refreshStream('park-feed', '/stream/parking');
  } catch (e) { showToast('Error', 'error'); }
}

// ─────────────────────────────────────────────────────────────
// CONFIG (debounced live push)
// ─────────────────────────────────────────────────────────────
async function loadConfig() {
  try {
    const cfg = await apiFetch('/api/config') || {};
    // Populate settings fields
    setVal('cfg-io-src',   cfg.io_source       || '');
    setVal('cfg-park-src', cfg.parking_source  || '');
    setVal('cfg-anpr-model', cfg.anpr_model    || 'anpr_best.pt');
    setVal('cfg-slots',    cfg.parking_slots_config || '');
    setVal('cfg-max-slots', cfg.max_parking_slots || 100);
    setVal('cfg-park-model', cfg.parking_model || '');
    setVal('cfg-groq-key', cfg.groq_api_key   || '');

    setSlider('sl-conf',     cfg.detection_conf ?? 0.4,   2);
    setSlider('sl-pconf',    cfg.plate_conf     ?? 0.3,   2);
    setSlider('sl-line',     (cfg.line_pos      ?? 0.5)*100, 0, '%');
    setSlider('sl-zone',     cfg.capture_zone   ?? 200,   0);
    setSlider('sl-iou',      cfg.iou_threshold  ?? 0.3,   2);
    setSlider('sl-alert-th', cfg.alert_threshold ?? 80,   0);

    if (cfg.vehicle_model)
      document.getElementById('sel-vm').value = cfg.vehicle_model;
    if (cfg.region)
      document.getElementById('sel-region').value = cfg.region;
    if (cfg.anpr_enabled !== undefined)
      document.getElementById('chk-anpr').checked = cfg.anpr_enabled;
    
    // OCR method
    if (cfg.ocr_method) {
      document.getElementById('sel-ocr-method').value = cfg.ocr_method;
      updateOCRInfo(cfg.ocr_method);
    }
  } catch (e) { console.warn('Config load:', e); }
}

function liveConfig(key, value) {
  clearTimeout(configDebounce[key]);
  configDebounce[key] = setTimeout(async () => {
    const parsed = isNaN(value) ? value : parseFloat(value);
    try {
      await apiPost('/api/config', { [key]: parsed });
    } catch (e) { console.warn('Config update failed:', e); }
  }, 400);
}

// ─────────────────────────────────────────────────────────────
// OCR CONFIGURATION
// ─────────────────────────────────────────────────────────────
function updateOCRInfo(method) {
  const localInfo = document.getElementById('ocr-info-local');
  const groqInfo = document.getElementById('ocr-info-groq');
  if (method === 'local') {
    localInfo.style.display = 'block';
    groqInfo.style.display = 'none';
  } else {
    localInfo.style.display = 'none';
    groqInfo.style.display = 'block';
  }
}

function changeOCRMethod(method) {
  updateOCRInfo(method);
  try {
    liveConfig('ocr_method', method);
  } catch (e) {
    console.warn('OCR method change failed:', e);
  }
}

async function saveOCRConfig() {
  const method = document.getElementById('sel-ocr-method').value;
  const key = document.getElementById('cfg-groq-key').value;
  try {
    await apiPost('/api/config', {
      ocr_method: method,
      groq_api_key: key
    });
    showToast('✅ OCR configuration saved!', 'success');
  } catch (e) {
    showToast('❌ Failed to save OCR config', 'error');
    console.warn('OCR config save failed:', e);
  }
}

async function testOCR() {
  try {
    showToast('🧪 Testing OCR...', '');
    const response = await apiFetch('/api/ocr/test');
    if (response.ok) {
      showToast(`✅ OCR Test OK: ${response.method}`, 'success');
    } else {
      showToast(`⚠️ OCR Test failed: ${response.error}`, 'error');
    }
  } catch (e) {
    showToast('❌ OCR test error: ' + e, 'error');
  }
}

async function showOCRStatus() {
  try {
    const response = await apiFetch('/api/ocr/status');
    const msg = `📊 OCR Status\n\nMethod: ${response.method || 'unknown'}\nStatus: ${response.status || 'unknown'}\nAvailable: ${response.available ? 'Yes' : 'No'}`;
    alert(msg);
  } catch (e) {
    showToast('❌ Failed to get OCR status', 'error');
  }
}

// ─────────────────────────────────────────────────────────────
// HELPERS
// ─────────────────────────────────────────────────────────────
function updateLabel(sliderId, labelId, decimals = 2, suffix = '') {
  const val = parseFloat(document.getElementById(sliderId).value).toFixed(decimals);
  document.getElementById(labelId).textContent = val + suffix;
}

function setSlider(id, value, dec = 2, suffix = '') {
  const el = document.getElementById(id);
  if (!el) return;
  el.value = value;
  // find matching label by convention: sl-X → lbl-X
  const lblId = id.replace('sl-', 'lbl-');
  const lbl   = document.getElementById(lblId);
  if (lbl) lbl.textContent = parseFloat(value).toFixed(dec) + suffix;
}

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function setVal(id, val) {
  const el = document.getElementById(id);
  if (el) el.value = val;
}

function bump(id) {
  const el = document.getElementById(id);
  if (el) el.textContent = parseInt(el.textContent || '0') + 1;
}

function showToast(msg, type = '') {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className   = 'toast show ' + type;
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.className = 'toast', 3200);
}

// ─────────────────────────────────────────────────────────────
// API HELPERS
// ─────────────────────────────────────────────────────────────
async function apiFetch(path) {
  const r = await fetch(API + path);
  if (!r.ok) throw new Error(r.status);
  return r.json();
}

async function apiPost(path, body) {
  const r = await fetch(API + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(r.status);
  return r.json();
}

async function apiDelete(path) {
  const r = await fetch(API + path, { method: 'DELETE' });
  if (!r.ok) throw new Error(r.status);
  return r.json();
}
