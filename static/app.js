const $ = (selector) => document.querySelector(selector);
const money = (value) => new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(value);
const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
const safeHttpUrl = (value) => { try { const url = new URL(value); return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password ? url.href : '#'; } catch { return '#'; } };
let overview = null;
let selectedModel = localStorage.getItem('terra-model') || '';

async function api(url, options = {}) {
  const response = await fetch(url, { headers: { 'Content-Type': 'application/json' }, ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || data.message || 'Something went wrong.');
  return data;
}
function toast(message) {
  const node = $('#toast'); node.textContent = message; node.classList.add('show');
  clearTimeout(toast.timer); toast.timer = setTimeout(() => node.classList.remove('show'), 3200);
}
function showPage(name, updateHash = true) {
  const pages = ['overview', 'estimate', 'find', 'signals'];
  const page = pages.includes(name) ? name : 'overview';
  document.querySelectorAll('.page-view').forEach((node) => node.classList.toggle('active', node.dataset.view === page));
  document.querySelectorAll('[data-page]').forEach((node) => node.classList.toggle('active', node.dataset.page === page));
  const labels = { overview: 'Overview', estimate: 'Price estimate', find: 'Find a property', signals: 'Local signals' };
  $('#pageTitle').textContent = labels[page];
  if (updateHash && location.hash !== `#${page}`) history.pushState(null, '', `#${page}`);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
document.addEventListener('click', (event) => {
  const link = event.target.closest('[data-page]');
  if (link) { event.preventDefault(); showPage(link.dataset.page); }
});
window.addEventListener('popstate', () => showPage(location.hash.slice(1), false));
function fillLocalities(localities, propertyTypes, bedroomCounts, defaultPropertyType) {
  const predict = $('#predictLocality'), recommend = $('#recommendLocality');
  predict.innerHTML = '<option value="">Choose a locality</option>';
  recommend.innerHTML = '<option value="">Any locality</option>';
  localities.forEach((place) => { predict.add(new Option(place, place)); recommend.add(new Option(place, place)); });
  const typeSelect = $('#propertyTypeSearch');
  typeSelect.innerHTML = '<option value="">Any type</option>';
  propertyTypes.forEach((type) => typeSelect.add(new Option(type, type)));
  const predictType = $('#predictPropertyType');
  predictType.replaceChildren();
  propertyTypes.forEach((type) => predictType.add(new Option(type, type)));
  if (propertyTypes.includes(defaultPropertyType)) predictType.value = defaultPropertyType;
  const predictBedrooms = $('#predictBhk'), recommendBedrooms = $('#recommendBhk');
  predictBedrooms.replaceChildren();
  recommendBedrooms.replaceChildren(new Option('Any', ''));
  bedroomCounts.forEach((count) => {
    predictBedrooms.add(new Option(String(count), String(count)));
    recommendBedrooms.add(new Option(String(count), String(count)));
  });
  if (bedroomCounts.includes(2)) predictBedrooms.value = '2';
}
function renderScores(model) {
  const scores = model.scores || [];
  const max = Math.max(...scores.map((score) => score.mae), 1);
  const min = Math.min(...scores.map((score) => score.mae), max);
  $('#modelScores').innerHTML = scores.map((score) => {
    const width = 35 + (max === min ? 65 : ((max - score.mae) / (max - min)) * 65);
    const active = score.name === selectedModel;
    return `<article class="model-card ${active ? 'selected' : ''}"><div class="model-card-top"><span class="model-dot"></span><span>${active ? 'CURRENT MODEL' : 'BENCHMARK'}</span></div><h3>${escapeHtml(score.name)}</h3><p class="model-mae">${money(score.mae)} <small>MAE</small></p><div class="bar-track" aria-label="Relative MAE"><div class="bar" style="width:${width}%"></div></div><div class="model-metrics"><span>R² <b>${Number(score.r2).toFixed(3)}</b></span><span>RMSE <b>${money(score.rmse)}</b></span></div><button class="select-model" type="button" data-model="${escapeHtml(score.name)}" ${active ? 'disabled' : ''}>${active ? 'Selected' : 'Use this model'}</button></article>`;
  }).join('') || '<p class="panel-desc">No model results available.</p>';
  document.querySelectorAll('.select-model').forEach((button) => button.addEventListener('click', () => setModel(button.dataset.model)));
}
function setModel(name) {
  if (!overview?.model.scores.some((score) => score.name === name)) return;
  selectedModel = name;
  localStorage.setItem('terra-model', name);
  $('#modelSelect').value = name;
  $('#modelName').textContent = name;
  const score = overview.model.scores.find((item) => item.name === name);
  $('#modelR2').textContent = Number(score.r2).toFixed(3);
  renderScores(overview.model);
}
$('#modelSelect').addEventListener('change', (event) => setModel(event.target.value));
async function loadOverview() {
  try {
    overview = await api('/api/overview');
    $('#recordCount').textContent = Number(overview.record_count).toLocaleString('en-IN');
    $('#datasetLabel').textContent = overview.dataset_label;
    $('#localityCount').textContent = overview.localities.length;
    $('#localityCaption').textContent = overview.localities.slice(0, 3).join(' · ') + (overview.localities.length > 3 ? ` · +${overview.localities.length - 3}` : '');
    const available = overview.model.scores.map((score) => score.name);
    selectedModel = available.includes(selectedModel) ? selectedModel : overview.model.selected;
    $('#modelSelect').innerHTML = overview.model.scores.map((score) => `<option value="${escapeHtml(score.name)}">${escapeHtml(score.name)}</option>`).join('');
    fillLocalities(overview.localities, overview.property_types || [], overview.bedroom_counts || [], overview.default_property_type);
    setModel(selectedModel);
  } catch (error) {
    $('#datasetLabel').textContent = 'Dataset or model unavailable';
    $('#modelScores').innerHTML = `<p class="panel-desc">${escapeHtml(error.message)}</p>`;
    toast(error.message);
  }
}
$('#predictForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  const payload = Object.fromEntries(new FormData(event.currentTarget).entries());
  payload.garage = payload.garage === 'true';
  payload.model = selectedModel;
  const box = $('#predictionResult'); box.className = 'result-placeholder loading'; box.innerHTML = '<span class="placeholder-icon">…</span><b>Calculating your estimate</b><p>Using the selected model.</p>';
  try {
    const result = await api('/api/predict', { method: 'POST', body: JSON.stringify(payload) });
    box.className = 'estimate-result';
    box.innerHTML = `<span class="result-label">${escapeHtml(result.model)} ESTIMATE</span><strong>${money(result.estimate_inr)}</strong><span class="estimate-secondary">₹${Number(result.estimate_lakh).toLocaleString('en-IN')} lakh</span>`;
    try {
      const { model: _estimator, ...bandPayload } = payload;
      const band = await api('/api/classify', { method: 'POST', body: JSON.stringify(bandPayload) });
      const chances = band.probabilities ? ' · ' + Object.entries(band.probabilities).map(([name, value]) => `${escapeHtml(name)} ${(value * 100).toFixed(0)}%`).join(' / ') : '';
      box.insertAdjacentHTML('beforeend', `<span class="estimate-secondary price-band">Price band: <b>${escapeHtml(band.band)}</b> (${escapeHtml(band.range)}) · ${escapeHtml(band.model)}${chances}</span>`);
    } catch (bandError) { /* the price estimate stays available if the band classifier is unavailable */ }
  } catch (error) { box.className = 'result-placeholder'; box.innerHTML = `<b>Estimate unavailable</b><p>${escapeHtml(error.message)}</p>`; toast(error.message); }
});
$('#recommendForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  const payload = Object.fromEntries(new FormData(event.currentTarget).entries());
  const target = $('#recommendationResult'); target.className = 'result-placeholder loading'; target.textContent = 'Finding properties that match…';
  try {
    const result = await api('/api/recommendations', { method: 'POST', body: JSON.stringify(payload) });
    target.className = 'recommendation-result';
    if (!result.listings.length) {
      target.className = 'result-placeholder';
      target.innerHTML = '<span class="placeholder-icon">⌂</span><b>No matching properties found</b><p>Try a higher budget, a broader locality, or fewer filters.</p>';
      return;
    }
    const cards = result.listings.map((item) => {
      const details = [`${item.bhk} BHK`, `${Number(item.area_sqft).toLocaleString('en-IN')} sq ft`, `${item.bathrooms} bath`, item.property_type, item.status, item.transaction, item.furnishing, item.floor ? `Floor ${item.floor}` : '', item.facing, item.society].filter((value) => value && value !== 'Unknown');
      return `<article class="property-card"><div class="property-card-head"><div><span class="property-locality">${escapeHtml(item.locality)}</span><h3>${escapeHtml(item.title)}</h3></div><strong>${money(item.price_inr)}</strong></div><div class="property-details">${details.map((detail) => `<span>${escapeHtml(detail)}</span>`).join('')}</div></article>`;
    }).join('');
    target.innerHTML = `<div class="results-summary">Showing ${result.count} of ${result.total_matches} matching ${result.total_matches === 1 ? 'property' : 'properties'} · up to ${money(result.budget_lakh * 100000)}</div><div class="property-list">${cards}</div>`;
  } catch (error) { target.className = 'result-placeholder'; target.textContent = error.message; toast(error.message); }
});
async function searchNews() {
  const button = $('#searchNews'); button.disabled = true; button.textContent = 'Searching…';
  const locality = encodeURIComponent($('#newsLocality').value.trim() || 'Pune');
  try {
    const result = await api(`/api/news?locality=${locality}`); const target = $('#newsResults');
    if (!result.articles?.length) {
      target.innerHTML = `<div class="empty-news"><span>✳</span><b>${result.status === 'not_configured' ? 'Connect web search' : 'No sourced results found'}</b><p>${escapeHtml(result.message || 'Try another locality or check back later.')}</p></div>`; return;
    }
    target.innerHTML = `${result.summary ? `<p class="panel-desc">${escapeHtml(result.summary)}</p>` : ''}<p class="panel-desc">${escapeHtml(result.message || '')}</p>` + result.articles.map((article) => {
      const date = article.published_at && !Number.isNaN(Date.parse(article.published_at)) ? new Date(article.published_at).toLocaleDateString() : '';
      const meta = [article.source, date, article.factor].filter(Boolean).map(escapeHtml).join(' · ');
      return `<article class="news-card"><span class="row-tag">${escapeHtml(article.kind || 'context')} · tone: ${escapeHtml(article.sentiment || 'unclassified')} · confidence: ${escapeHtml(article.confidence || 'low')}</span><a href="${escapeHtml(safeHttpUrl(article.url))}" target="_blank" rel="noopener noreferrer">${escapeHtml(article.title)}</a><p class="panel-desc">${escapeHtml(article.description || '')}</p><div class="news-meta">${meta}</div></article>`;
    }).join('');
  } catch (error) { toast(error.message); }
  finally { button.disabled = false; button.textContent = 'Search'; }
}
$('#searchNews').addEventListener('click', searchNews);
$('#newsLocality').addEventListener('keydown', (event) => { if (event.key === 'Enter') searchNews(); });
showPage(location.hash.slice(1), false);
loadOverview();
