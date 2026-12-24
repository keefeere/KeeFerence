"""A minimal web page for the front: the model list and family control.

stdlib and vanilla JS only, no bundler. The page deliberately cannot generate text: it shows which family
is resident now, the model list and whether it is live, and lets you switch the family. The data comes from
the same `/dispatch/*` routes the CLI uses.

The page is served without a token (`/dispatch/*` is not), because a token in the query string would end up in
browser history and logs; keep the front on loopback or behind a TLS proxy with a LAN ACL instead. The browser
performs control actions with a token from `sessionStorage`, entered once in the field on the page.
"""
from __future__ import annotations

import json

PAGE = """<!doctype html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KeeFerence</title>
<style>
  :root { color-scheme: light dark; }
  body { font: 14px/1.45 system-ui, sans-serif; margin: 0; padding: 16px; max-width: 1080px; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  .muted { opacity: .65; font-size: 12px; }
  .bar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin: 12px 0; }
  input[type=password] { width: 22em; padding: 4px 6px; }
  button { padding: 4px 10px; cursor: pointer; }
  table { border-collapse: collapse; width: 100%; margin-top: 8px; }
  th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid rgba(128,128,128,.28); vertical-align: top; }
  th { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; opacity: .7; }
  .badge { display: inline-block; padding: 1px 7px; border-radius: 9px; font-size: 12px; border: 1px solid currentColor; }
  .on { color: #0a7d38; } .off { opacity: .55; } .warn { color: #b26a00; }
  code { font-family: ui-monospace, monospace; font-size: 12.5px; }
  #err { color: #b00020; white-space: pre-wrap; }
</style>
</head>
<body>
<h1>KeeFerence <span class="muted">one front · one resident engine</span></h1>
<div id="state" class="muted">loading…</div>
<div class="bar">
  <button id="refresh">Refresh</button>
  <input id="token" type="password" placeholder="API key (needed to switch)" autocomplete="off">
  <span class="muted">The key stays in this browser window; it never reaches the address bar.</span>
</div>
<div id="err"></div>
<table>
  <thead><tr><th>Model</th><th>Family</th><th>Engine</th><th>State</th><th></th></tr></thead>
  <tbody id="rows"></tbody>
</table>
<p class="muted">The list comes from the registry and from the live engine. A family that is not running is marked "in registry": its
model list was not verified, because nobody starts an engine just to show it.</p>

<script>
const $ = (id) => document.getElementById(id);
const tokenBox = $('token');
// A key from the address bar (an "Open" link from a dashboard) goes to sessionStorage and leaves the URL.
(function seedFromUrl() {
  const q = new URLSearchParams(location.search);
  const key = q.get('key');
  if (key) { sessionStorage.setItem('kf_token', key); history.replaceState(null, '', location.pathname); }
})();
tokenBox.value = sessionStorage.getItem('kf_token') || '';
tokenBox.addEventListener('change', () => sessionStorage.setItem('kf_token', tokenBox.value.trim()));

async function call(path, opts) {
  const headers = {'Accept': 'application/json'};
  const tok = tokenBox.value.trim();
  if (tok) headers['Authorization'] = 'Bearer ' + tok;
  const res = await fetch(path, {...(opts || {}), headers});
  const text = await res.text();
  let data; try { data = JSON.parse(text); } catch { data = {error: text.slice(0, 200)}; }
  if (!res.ok) throw new Error((data && data.error ? data.error : res.status + ' ' + res.statusText));
  return data;
}

function row(family, model, fam, inv) {
  const tr = document.createElement('tr');
  const resident = !!fam.resident;
  const live = inv.active_family === family;
  const state = resident
    ? '<span class="badge on">resident</span>'
    : (fam.models_source === 'declared' || !live
        ? '<span class="badge off">in registry</span>'
        : '<span class="badge off">not running</span>');
  tr.innerHTML =
    '<td><code>' + esc(model) + '</code></td>' +
    '<td>' + esc(family) + '</td>' +
    '<td>' + esc(fam.engine || '') + '</td>' +
    '<td>' + state + '</td>' +
    '<td></td>';
  if (!resident) {
    const b = document.createElement('button');
    b.textContent = 'Switch';
    b.onclick = () => act('switch', family);
    tr.lastChild.appendChild(b);
  }
  return tr;
}

function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

async function act(action, family) {
  $('err').textContent = '';
  try {
    if (action === 'switch') await call('/dispatch/switch', {method: 'POST', body: JSON.stringify({family})});
    if (action === 'stop') await call('/dispatch/stop', {method: 'POST', body: '{}'});
    await load();
  } catch (e) { $('err').textContent = String(e.message || e); }
}

async function load() {
  $('err').textContent = '';
  try {
    const [status, inv] = await Promise.all([call('/dispatch/status'), call('/dispatch/models')]);
    const fams = status.families || {};
    const active = status.active_family;
    $('state').innerHTML = active
      ? 'resident: <b>' + esc(active) + '</b> (' + esc((fams[active] || {}).engine || '') + ') · ' +
        (fams[active] && fams[active].healthy ? 'health OK' : '<span class="warn">health not OK</span>')
      : '<span class="off">no engine is running; the list is from the registry</span>';
    const tbody = $('rows');
    tbody.textContent = '';
    for (const r of inv.data) tbody.appendChild(row(r.family, r.id, fams[r.family] || {}, inv));
    if (active) {
      const stop = document.createElement('button');
      stop.textContent = 'Stop resident';
      stop.onclick = () => act('stop');
      $('state').appendChild(document.createTextNode(' '));
      $('state').appendChild(stop);
    }
  } catch (e) { $('err').textContent = String(e.message || e); $('state').textContent = 'failed to load'; }
}

$('refresh').onclick = load;
load();
</script>
</body>
</html>
"""


def render(seed_token: str | None = None) -> bytes:
    """When the front is opened by a link with the key in the query, the key lands in sessionStorage and leaves the URL."""
    if not seed_token:
        return PAGE.encode("utf-8")
    inject = ("<script>sessionStorage.setItem('kf_token', " + json.dumps(str(seed_token)) + ")</script>")
    return PAGE.replace("</head>", inject + "</head>", 1).encode("utf-8")
