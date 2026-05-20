document.querySelectorAll('.nav-item').forEach(btn => {
  btn.addEventListener('click', () => {
    const panelId = btn.dataset.panel;
    document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(panelId).classList.add('active');
    if (panelId === 'panel-modelo') cargarInfoModelo();
    if (panelId === 'panel-graficos') renderDashboard();
  });
});

document.getElementById('btn-ver-dashboard').addEventListener('click', () => {
  document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelector('[data-panel="panel-graficos"]').classList.add('active');
  document.getElementById('panel-graficos').classList.add('active');
  renderDashboard();
});

// DRAG & DROP + UPLOAD CSV
const dropzone  = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');

dropzone.addEventListener('dragover',  e => { e.preventDefault(); dropzone.classList.add('dragover'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', e => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file) procesarCSV(file);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) procesarCSV(fileInput.files[0]);
  fileInput.value = '';
});

window.dashData = null;
window.dashArchivo = null;
window.dashFilas = [];

async function procesarCSV(file) {
  if (!file.name.endsWith('.csv')) { alert('El archivo debe ser .csv'); return; }

  mostrar('progress-wrap');
  ocultar('metrics-section');
  ocultar('results-section');
  animarBarra();

  const formData = new FormData();
  formData.append('archivo', file);

  try {
    const res  = await fetch('/api/analizar-csv', { method: 'POST', body: formData });
    const data = await res.json();
    if (data.error) { alert('Error: ' + data.error); ocultar('progress-wrap'); return; }

    // Guardar datos reales para el dashboard
    window.dashData = data.metricas;
    window.dashFilas = data.filas || [];
    window.dashArchivo = data.archivo_resultado;

    ocultar('progress-wrap');
    mostrarMetricas(data.metricas);
    mostrarTabla(data.filas, data.total_columnas);

    const btnDl = document.getElementById('btn-download');
    btnDl.classList.remove('hidden');
    btnDl.onclick = () => window.location = '/api/descargar/' + data.archivo_resultado;

  } catch (err) {
    ocultar('progress-wrap');
    alert('Error al conectar con el servidor. ¿Está corriendo app.py?');
  }
}

function animarBarra() {
  const fill  = document.getElementById('progress-fill');
  const label = document.getElementById('progress-label');
  let pct = 0;
  const mensajes = ['Leyendo archivo...', 'Vectorizando textos...', 'Clasificando sentimientos...', 'Calculando métricas...'];
  let mi = 0;
  fill.style.width = '0%';
  label.textContent = mensajes[0];
  const intervalo = setInterval(() => {
    pct = Math.min(pct + Math.random() * 18, 90);
    fill.style.width = pct + '%';
    mi = Math.min(Math.floor(pct / 25), mensajes.length - 1);
    label.textContent = mensajes[mi];
  }, 300);
  window._barInterval = intervalo;
}

function mostrarMetricas(m) {
  document.getElementById('m-total').textContent  = m.total;
  document.getElementById('m-acc').textContent    = m.accuracy + '%';
  document.getElementById('m-tiempo').textContent = m.tiempo + 's';
  document.getElementById('m-pos').textContent    = m.positivos;
  document.getElementById('m-neg').textContent    = m.negativos;
  document.getElementById('m-neu').textContent    = m.neutrales;
  mostrar('metrics-section');
  setTimeout(() => {
    setBar('bar-pos', 'pct-pos', m.pct_pos);
    setBar('bar-neg', 'pct-neg', m.pct_neg);
    setBar('bar-neu', 'pct-neu', m.pct_neu);
  }, 80);
}

function setBar(barId, pctId, valor) {
  document.getElementById(barId).style.width = valor + '%';
  document.getElementById(pctId).textContent = valor + '%';
}

function mostrarTabla(filas, columnas) {
  const tbody  = document.getElementById('results-tbody');
  const badge  = document.getElementById('badge-preview');
  const limite = Math.min(filas.length, 50);
  badge.textContent = `Mostrando ${limite} de ${filas.length}`;
  tbody.innerHTML = filas.slice(0, limite).map((f, i) => {
    const cls   = f.sentimiento === 'positivo' ? 'tag-pos' : f.sentimiento === 'negativo' ? 'tag-neg' : 'tag-neu';
    const icono = f.sentimiento === 'positivo' ? '↑' : f.sentimiento === 'negativo' ? '↓' : '→';
    return `<tr><td>${i+1}</td><td>${escapeHtml(f.comentario)}</td><td><span class="tag ${cls}">${icono} ${f.sentimiento}</span></td><td>${f.confianza}%</td></tr>`;
  }).join('');
  mostrar('results-section');
}

// Manual
const historial = [];

document.getElementById('btn-analizar').addEventListener('click', analizarTexto);
document.getElementById('texto-input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.ctrlKey) analizarTexto();
});

async function analizarTexto() {
  const texto = document.getElementById('texto-input').value.trim();
  if (!texto) return;
  const btn = document.getElementById('btn-analizar');
  btn.disabled = true;
  btn.textContent = 'Analizando...';
  try {
    const res  = await fetch('/api/analizar-texto', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ texto })
    });
    const data = await res.json();
    if (data.error) { alert(data.error); return; }
    const card    = document.getElementById('result-card');
    const sentEl  = document.getElementById('res-sentiment');
    sentEl.textContent = data.sentimiento;
    sentEl.className   = 'result-sentiment ' + (data.sentimiento === 'positivo' ? 'pos' : data.sentimiento === 'negativo' ? 'neg' : 'neu');
    document.getElementById('res-conf').textContent = data.confianza + '%';
    document.getElementById('res-text').textContent = '"' + texto + '"';
    card.classList.remove('hidden');
    historial.unshift({ texto, sentimiento: data.sentimiento, confianza: data.confianza });
    renderHistorial();
    document.getElementById('texto-input').value = '';
  } catch {
    alert('Error al conectar con el servidor.');
  }
  btn.disabled = false;
  btn.innerHTML = 'Analizar sentimiento <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>';
}

function renderHistorial() {
  if (!historial.length) return;
  const wrap = document.getElementById('history-wrap');
  const list = document.getElementById('history-list');
  wrap.style.display = 'block';
  list.innerHTML = historial.slice(0, 10).map(h => {
    const cls = h.sentimiento === 'positivo' ? 'tag-pos' : h.sentimiento === 'negativo' ? 'tag-neg' : 'tag-neu';
    return `<div class="history-item"><span class="history-txt">${escapeHtml(h.texto.substring(0,90))}${h.texto.length > 90 ? '…' : ''}</span><span class="tag ${cls} history-tag">${h.sentimiento} · ${h.confianza}%</span></div>`;
  }).join('');
}

// INFO DEL MODELO

async function cargarInfoModelo() {
  try {
    const res  = await fetch('/api/modelo-info');
    const data = await res.json();
    document.getElementById('mod-tipo').textContent  = data.tipo;
    document.getElementById('mod-vocab').textContent = data.vocabulario.toLocaleString() + ' términos';
    document.getElementById('mod-train').textContent = data.entrenado_con + ' comentarios';
  } catch {
    document.getElementById('mod-tipo').textContent = 'No disponible';
  }
}

// DASHBOARD DE GRÁFICOS

const _charts = {};

async function renderDashboard() {
  const tieneReales = window.dashData && window.dashArchivo;
  if (!tieneReales) {
    document.getElementById('dash-notice').style.display = 'none';
    document.getElementById('graficos-grid').style.display = 'none';
    document.getElementById('dash-summary').style.display = 'none';
    return;
  }

  document.getElementById('dash-notice').style.display = 'none';
  document.getElementById('dash-summary').style.display = 'flex';
  document.getElementById('graficos-grid').style.display = 'grid';

  // Actualizar resumen
  const m = window.dashData;
  document.getElementById('ds-total').textContent = m.total;
  document.getElementById('ds-pos').textContent   = m.positivos;
  document.getElementById('ds-neg').textContent   = m.negativos;
  document.getElementById('ds-neu').textContent   = m.neutrales;
  document.getElementById('ds-conf').textContent  = m.accuracy + '%';

  document.querySelectorAll('.grafico-img').forEach(img => {
    img.src = '';
    img.style.opacity = '0.3';
});
  try {
    const res  = await fetch('/api/graficas', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ archivo: window.dashArchivo })
    });
    const imgs = await res.json();
    if (imgs.error) { alert('Error generando gráficas: ' + imgs.error); return; }

    // Asignar cada imagen a su <img> correspondiente
    Object.entries(imgs).forEach(([key, b64]) => {
      const el = document.getElementById('img-' + key);
      if (el) { el.src = 'data:image/png;base64,' + b64; el.style.opacity = '1'; }
    });
  } catch {
    alert('Error al conectar con el servidor.');
  }
}
 
// HELPERS

function mostrar(id) { document.getElementById(id).classList.remove('hidden'); }
function ocultar(id) { document.getElementById(id).classList.add('hidden'); }
function escapeHtml(t) {
  return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}