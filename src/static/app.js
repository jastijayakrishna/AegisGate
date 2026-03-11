/**
 * AegisGate Dashboard — Enterprise Frontend
 * Zero-dependency. Production-grade.
 */

/* =========================================================================
   API
   ========================================================================= */
const API = {
  base: location.origin,
  async get(p) {
    const r = await fetch(`${this.base}${p}`);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return r.json();
  },
  async post(p, b) {
    const r = await fetch(`${this.base}${p}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(b),
    });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.detail || e.message || `${r.status}`);
    }
    return r.json();
  },
  async del(p) {
    const r = await fetch(`${this.base}${p}`, { method: 'DELETE' });
    if (!r.ok) throw new Error(`${r.status}`);
    return r;
  },
};

/* =========================================================================
   Utilities
   ========================================================================= */
const $ = (s, c = document) => c.querySelector(s);
const $$ = (s, c = document) => c.querySelectorAll(s);

function fmtNum(n) {
  if (n == null) return '0';
  if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
  return n.toLocaleString();
}

function timeAgo(iso) {
  if (!iso) return '—';
  const d = (Date.now() - new Date(iso).getTime()) / 1000;
  if (d < 60) return 'just now';
  if (d < 3600) return Math.floor(d / 60) + 'm ago';
  if (d < 86400) return Math.floor(d / 3600) + 'h ago';
  return Math.floor(d / 86400) + 'd ago';
}

function fmtDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' });
}

function fmtUptime(s) {
  if (!s) return '';
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h > 0) return `${h}h ${m}m uptime`;
  return `${m}m uptime`;
}

function esc(s) {
  const d = document.createElement('div');
  d.textContent = s || '';
  return d.innerHTML;
}

function riskBadge(level) {
  const m = { low: 'green', medium: 'yellow', high: 'orange', critical: 'red' };
  const cls = m[level] || 'neutral';
  return `<span class="badge badge--${cls}"><span class="badge__dot"></span>${level || 'n/a'}</span>`;
}

function toast(msg, type = 'ok') {
  const el = document.createElement('div');
  el.className = `toast toast--${type}`;
  el.textContent = msg;
  $('#toasts').appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

/* =========================================================================
   Navigation
   ========================================================================= */
const tabTitles = {
  overview: 'Overview',
  audit: 'Audit Log',
  policies: 'Governance Policies',
  inventory: 'AI System Inventory',
  keys: 'API Keys',
};

const navItems = $$('.sidebar__item');
const panels = $$('.tab-panel');

function switchTab(id) {
  navItems.forEach(n => n.classList.toggle('sidebar__item--active', n.dataset.tab === id));
  panels.forEach(p => p.classList.toggle('tab-panel--active', p.id === `panel-${id}`));
  $('#topbar-title').textContent = tabTitles[id] || id;
  location.hash = id;

  const load = { overview: loadOverview, audit: loadAudit, policies: loadPolicies, inventory: loadInventory, keys: loadKeys };
  if (load[id]) load[id]();
}

navItems.forEach(n => n.addEventListener('click', () => switchTab(n.dataset.tab)));

/* =========================================================================
   Modals
   ========================================================================= */
function openModal(id) { $(`#${id}`).classList.add('modal-overlay--open'); }
function closeModal(id) { $(`#${id}`).classList.remove('modal-overlay--open'); }

$$('[data-close]').forEach(btn => {
  btn.addEventListener('click', () => closeModal(btn.dataset.close));
});

// Close on overlay click
$$('.modal-overlay').forEach(ov => {
  ov.addEventListener('click', e => { if (e.target === ov) closeModal(ov.id); });
});

/* =========================================================================
   Overview
   ========================================================================= */
async function loadOverview() {
  try {
    const [st, hl] = await Promise.all([API.get('/dashboard/stats'), API.get('/health')]);

    $('#m-total').textContent = fmtNum(st.total_interactions);
    $('#m-today').textContent = fmtNum(st.interactions_today);
    $('#m-tokens').textContent = fmtNum(st.total_tokens);
    $('#m-models').textContent = fmtNum(st.active_models);
    $('#m-pii').textContent = fmtNum(st.pii_detections);
    $('#m-inject').textContent = fmtNum(st.injection_attempts);
    $('#m-shadow').textContent = fmtNum(st.shadow_ai_events);
    $('#m-violations').textContent = fmtNum(st.policy_violations_count);

    renderRiskChart(st.risk_breakdown || {});
    renderTopModels(st.top_models || []);
    renderHealth(hl);

    $('#sidebar-status-dot').className = 'sidebar__status-dot';
    $('#sidebar-status-text').textContent = `Healthy · ${fmtUptime(hl.uptime_seconds)}`;
    $('#topbar-uptime').textContent = fmtUptime(hl.uptime_seconds);
  } catch (err) {
    console.error('Overview load failed:', err);
    $('#sidebar-status-dot').className = 'sidebar__status-dot sidebar__status-dot--error';
    $('#sidebar-status-text').textContent = 'Connection error';
  }
}

function renderRiskChart(bd) {
  const levels = ['low', 'medium', 'high', 'critical'];
  const max = Math.max(1, ...levels.map(l => bd[l] || 0));
  const total = levels.reduce((s, l) => s + (bd[l] || 0), 0);

  if (total === 0) {
    $('#risk-chart').innerHTML = '<div class="empty" style="padding:32px 0;"><div class="empty__desc">No risk data yet</div></div>';
    return;
  }

  $('#risk-chart').innerHTML = levels.map(l => {
    const v = bd[l] || 0;
    const h = Math.max(3, (v / max) * 110);
    return `<div class="risk-bar">
      <div class="risk-bar__val">${v}</div>
      <div class="risk-bar__fill risk-bar__fill--${l}" style="height:${h}px"></div>
      <div class="risk-bar__label">${l}</div>
    </div>`;
  }).join('');
}

function renderTopModels(models) {
  const el = $('#top-models');
  if (!models.length) {
    el.innerHTML = '<li class="empty" style="padding:24px 0;"><div class="empty__desc">No model data yet</div></li>';
    return;
  }
  el.innerHTML = models.slice(0, 6).map((m, i) => `
    <li class="top-item">
      <span class="top-item__rank">${i + 1}</span>
      <span class="top-item__name">${esc(m.model || m.name || '—')}</span>
      <span class="top-item__value">${fmtNum(m.count || m.requests || 0)}</span>
    </li>`).join('');
}

function renderHealth(h) {
  const items = [
    { l: 'Status', v: h.status, ok: h.status === 'healthy' },
    { l: 'Database', v: h.database, ok: h.database === 'connected' },
    { l: 'PII Scanner', v: h.pii_scanner, ok: h.pii_scanner === 'ready' },
    { l: 'Uptime', v: fmtUptime(h.uptime_seconds).replace(' uptime', ''), ok: true },
    { l: 'Version', v: h.version, ok: true },
  ];
  $('#health-row').innerHTML = items.map(it => `
    <div class="health-chip">
      <div class="health-chip__dot health-chip__dot--${it.ok ? 'ok' : 'err'}"></div>
      <span class="health-chip__label">${it.l}</span>
      <span class="health-chip__val">${it.v}</span>
    </div>`).join('');
}

/* =========================================================================
   Audit Log
   ========================================================================= */
let auditPage = 1;
const PAGE_SZ = 50;

async function loadAudit() {
  try {
    const p = new URLSearchParams({ page: auditPage, page_size: PAGE_SZ });
    const prov = $('#f-provider').value;
    const risk = $('#f-risk').value;
    if (prov) p.set('provider', prov);
    if (risk) p.set('risk', risk);
    if ($('#f-pii').checked) p.set('pii_only', 'true');
    if ($('#f-inj').checked) p.set('injection_only', 'true');

    const data = await API.get(`/audit/interactions?${p}`);
    renderAudit(data);
  } catch (err) { console.error('Audit load failed:', err); }
}

function renderAudit(data) {
  const { interactions: rows, total, page, page_size } = data;
  $('#audit-total').textContent = `${total.toLocaleString()} total`;
  $('#nav-audit-count').textContent = total || '';

  if (!rows.length) {
    $('#audit-body').innerHTML = `<tr><td colspan="7"><div class="empty">
      <div class="empty__icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg></div>
      <div class="empty__title">No interactions found</div>
      <div class="empty__desc">Adjust filters or proxy requests through AegisGate.</div>
    </div></td></tr>`;
    $('#audit-pag').style.display = 'none';
    return;
  }

  $('#audit-body').innerHTML = rows.map(r => {
    const flags = [];
    if (r.pii_detected) flags.push('<span class="badge badge--yellow badge--sm">PII</span>');
    if (r.injection_detected) flags.push('<span class="badge badge--red badge--sm">Injection</span>');
    if (r.is_shadow_ai) flags.push('<span class="badge badge--purple badge--sm">Shadow</span>');
    if (r.policy_action_taken === 'blocked') flags.push('<span class="badge badge--red badge--sm">Blocked</span>');

    return `<tr>
      <td class="t-cell--primary t-cell--numeric">${timeAgo(r.timestamp)}</td>
      <td>${esc(r.provider)}</td>
      <td class="t-cell--primary">${esc(r.model)}</td>
      <td class="t-cell--numeric">${fmtNum(r.total_tokens)}</td>
      <td class="t-cell--numeric">${r.latency_ms ? r.latency_ms + 'ms' : '—'}</td>
      <td>${riskBadge(r.risk_classification)}</td>
      <td>${flags.join(' ') || '<span class="badge badge--ghost">Clean</span>'}</td>
    </tr>`;
  }).join('');

  const pages = Math.ceil(total / page_size);
  $('#pag-info').textContent = `Page ${page} of ${pages}`;
  $('#audit-pag').style.display = pages > 1 ? 'flex' : 'none';
  $('#btn-prev').disabled = page <= 1;
  $('#btn-next').disabled = page >= pages;
}

$('#btn-filter').addEventListener('click', () => { auditPage = 1; loadAudit(); });
$('#btn-prev').addEventListener('click', () => { auditPage--; loadAudit(); });
$('#btn-next').addEventListener('click', () => { auditPage++; loadAudit(); });

/* =========================================================================
   Policies
   ========================================================================= */
async function loadPolicies() {
  try {
    const data = await API.get('/audit/policies');
    renderPolicies(data);
  } catch (err) { console.error('Policies load failed:', err); }
}

function renderPolicies(list) {
  const el = $('#policy-list');
  if (!list.length) {
    el.innerHTML = `<div class="empty">
      <div class="empty__icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg></div>
      <div class="empty__title">No policies configured</div>
      <div class="empty__desc">Define governance policies to enforce security controls.</div>
    </div>`;
    return;
  }

  el.innerHTML = list.map(p => {
    const actionCls = p.action === 'block' ? 'red' : p.action === 'warn' ? 'yellow' : 'blue';
    return `<div class="policy-row">
      <div class="policy-row__info">
        <div class="policy-row__name">${esc(p.name)}</div>
        <div class="policy-row__desc">${esc(p.description || 'No description')}</div>
        <div class="policy-row__tags">
          <span class="badge badge--neutral">${p.rule_type}</span>
          <span class="badge badge--${actionCls}">${p.action}</span>
          <span class="badge badge--ghost">P${p.priority}</span>
        </div>
      </div>
      <div class="policy-row__actions">
        <span class="badge badge--${p.enabled ? 'green' : 'neutral'}">${p.enabled ? 'Active' : 'Disabled'}</span>
        <button class="btn btn--danger btn--sm" onclick="window._delPolicy('${p.id}')">Delete</button>
      </div>
    </div>`;
  }).join('');
}

$('#btn-new-policy').addEventListener('click', () => openModal('dlg-policy'));

$('#btn-save-policy').addEventListener('click', async () => {
  const name = $('#p-name').value.trim();
  if (!name) { toast('Name is required', 'err'); return; }
  let cfg;
  try { cfg = JSON.parse($('#p-config').value || '{}'); }
  catch { toast('Invalid JSON in config', 'err'); return; }

  try {
    await API.post('/audit/policies', {
      name,
      description: $('#p-desc').value.trim(),
      rule_type: $('#p-type').value,
      rule_config: cfg,
      action: $('#p-action').value,
      enabled: true,
      priority: 100,
    });
    toast('Policy created');
    closeModal('dlg-policy');
    $('#p-name').value = '';
    $('#p-desc').value = '';
    $('#p-config').value = '';
    loadPolicies();
  } catch (e) { toast(e.message, 'err'); }
});

window._delPolicy = async (id) => {
  if (!confirm('Delete this policy?')) return;
  try { await API.del(`/audit/policies/${id}`); toast('Policy deleted'); loadPolicies(); }
  catch (e) { toast(e.message, 'err'); }
};

/* =========================================================================
   Inventory
   ========================================================================= */
async function loadInventory() {
  try {
    const data = await API.get('/inventory/systems');
    renderInventory(data);
  } catch (err) { console.error('Inventory load failed:', err); }
}

function renderInventory(data) {
  const systems = data.systems || data;
  const grid = $('#inv-grid');

  if (!systems.length) {
    grid.innerHTML = `<div class="empty" style="grid-column:1/-1;">
      <div class="empty__icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 7V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v2"/></svg></div>
      <div class="empty__title">No AI systems discovered</div>
      <div class="empty__desc">Systems auto-register when proxied through AegisGate.</div>
    </div>`;
    return;
  }

  const cnt = data.total_systems || systems.length;
  $('#inv-count').textContent = `${cnt} system${cnt !== 1 ? 's' : ''}`;

  grid.innerHTML = systems.map(s => `
    <div class="inv-card">
      <div class="inv-card__top">
        <div>
          <div class="inv-card__provider">${esc(s.provider)}</div>
          <div class="inv-card__model">${esc(s.model)}</div>
        </div>
        ${riskBadge(s.risk_tier)}
      </div>
      <div class="inv-card__stats">
        <div><div class="inv-card__stat-label">Requests</div><div class="inv-card__stat-val">${fmtNum(s.total_requests)}</div></div>
        <div><div class="inv-card__stat-label">Tokens</div><div class="inv-card__stat-val">${fmtNum(s.total_tokens)}</div></div>
        <div><div class="inv-card__stat-label">First Seen</div><div class="inv-card__stat-val">${fmtDate(s.first_seen)}</div></div>
        <div><div class="inv-card__stat-label">Last Active</div><div class="inv-card__stat-val">${timeAgo(s.last_seen)}</div></div>
        <div><div class="inv-card__stat-label">Owner</div><div class="inv-card__stat-val">${esc(s.owner || 'Unassigned')}</div></div>
        <div><div class="inv-card__stat-label">Status</div><div class="inv-card__stat-val">${esc(s.deployment_status)}</div></div>
      </div>
    </div>`).join('');
}

/* =========================================================================
   API Keys
   ========================================================================= */
async function loadKeys() {
  try {
    const data = await API.get('/api-keys');
    renderKeys(data);
  } catch (err) { console.error('Keys load failed:', err); }
}

function renderKeys(keys) {
  const el = $('#keys-body');
  if (!keys.length) {
    el.innerHTML = `<tr><td colspan="7"><div class="empty">
      <div class="empty__icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 2l-2 2m-7.61 7.61a5.5 5.5 0 1 1-7.778 7.778 5.5 5.5 0 0 1 7.777-7.777zm0 0L15.5 7.5m0 0l3 3L22 7l-3-3m-3.5 3.5L19 4"/></svg></div>
      <div class="empty__title">No API keys</div>
      <div class="empty__desc">Generate keys to authenticate clients.</div>
    </div></td></tr>`;
    return;
  }

  el.innerHTML = keys.map(k => `<tr>
    <td class="t-cell--primary">${esc(k.name)}</td>
    <td class="t-cell--mono">${k.key_prefix}…</td>
    <td>${(k.scopes || []).map(s => `<span class="badge badge--neutral">${s}</span>`).join(' ')}</td>
    <td>${k.is_active ? '<span class="badge badge--green"><span class="badge__dot"></span>Active</span>' : '<span class="badge badge--red">Revoked</span>'}</td>
    <td class="t-cell--numeric">${fmtDate(k.created_at)}</td>
    <td class="t-cell--numeric">${k.expires_at ? fmtDate(k.expires_at) : '—'}</td>
    <td>${k.is_active ? `<button class="btn btn--danger btn--sm" onclick="window._revokeKey('${k.id}')">Revoke</button>` : ''}</td>
  </tr>`).join('');
}

$('#btn-new-key').addEventListener('click', () => openModal('dlg-key'));

$('#btn-save-key').addEventListener('click', async () => {
  const name = $('#k-name').value.trim();
  if (!name) { toast('Name is required', 'err'); return; }

  const scopes = $('#k-scopes').value.split(',').map(s => s.trim()).filter(Boolean);
  const exp = $('#k-expires').value ? parseInt($('#k-expires').value) : null;

  try {
    const body = { name, scopes };
    if (exp) body.expires_in_days = exp;
    const res = await API.post('/api-keys', body);

    closeModal('dlg-key');
    $('#k-name').value = '';
    $('#k-scopes').value = 'proxy';
    $('#k-expires').value = '';

    $('#reveal-key').textContent = res.key;
    openModal('dlg-reveal');
    loadKeys();
    toast('API key created');
  } catch (e) { toast(e.message, 'err'); }
});

$('#btn-copy-key').addEventListener('click', () => {
  navigator.clipboard.writeText($('#reveal-key').textContent);
  toast('Copied to clipboard');
});

window._revokeKey = async (id) => {
  if (!confirm('Revoke this API key?')) return;
  try { await API.del(`/api-keys/${id}`); toast('Key revoked'); loadKeys(); }
  catch (e) { toast(e.message, 'err'); }
};

/* =========================================================================
   Init
   ========================================================================= */
const initTab = location.hash.replace('#', '') || 'overview';
switchTab(initTab);

// Auto-refresh overview every 30s
setInterval(() => {
  const active = $('.sidebar__item--active');
  if (active && active.dataset.tab === 'overview') loadOverview();
}, 30_000);
