(function () {
  const CSS = `
#camPanel{position:fixed;top:0;right:0;bottom:0;width:min(760px,100vw);z-index:75;background:var(--panel);color:var(--ink);border-left:1px solid var(--line2);box-shadow:var(--shadow);display:flex;flex-direction:column;font:13px/1.45 var(--font)}
#camPanel[hidden]{display:none}
#camPanel .cam-ch{display:flex;align-items:center;gap:8px;padding:8px 12px;border-bottom:1px solid var(--line);flex:none}
#camPanel .cam-ch b{font-size:15px}
#camPanel .cam-ch .cam-sp{flex:1}
#camPanel .cam-cb{overflow:auto;padding:10px 12px 40px;flex:1}
#camPanel button{font:500 12px/1 var(--font);color:var(--ink);background:var(--raise);border:1px solid var(--line2);padding:6px 9px;cursor:pointer}
#camPanel button:hover{background:var(--hover)}
#camPanel button.cam-on{border-color:var(--acc);color:var(--acc);background:var(--accfill)}
#camPanel button:disabled{opacity:.45;cursor:default}
#camPanel h3{font:600 13px/1.3 var(--font);margin:16px 0 6px;color:var(--ink)}
#camPanel table{border-collapse:collapse;width:100%}
#camPanel td,#camPanel th{border-bottom:1px solid var(--line);padding:5px 6px;vertical-align:top;text-align:left}
#camPanel th{font-weight:600;color:var(--ink2)}
#camPanel .cam-k{font:11px/1.3 var(--mono);color:var(--ink3)}
#camPanel .cam-dim{color:var(--ink2)}
#camPanel .cam-drop{display:inline-block;font:600 10.5px/15px var(--mono);text-transform:uppercase;color:var(--bad);border:1px solid var(--bad);padding:0 4px;margin-left:4px;white-space:nowrap}
#camPanel .cam-cand{display:inline-block;font:600 10.5px/15px var(--mono);text-transform:uppercase;color:var(--warn);border:1px solid var(--warn);padding:0 4px;margin-left:4px;white-space:nowrap}
#camPanel .cam-rate{display:flex;gap:18px;align-items:baseline;border:1px solid var(--line2);background:var(--raise);padding:8px 10px;margin:8px 0}
#camPanel .cam-rate .cam-n{font:600 20px/1 var(--mono)}
#camPanel .cam-presets{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:8px}
#camPanel .cam-preset{border:1px solid var(--line2);padding:8px;background:var(--raise)}
#camPanel .cam-preset button{margin-top:6px}
#camPanel input,#camPanel select{font:12px var(--mono);color:var(--ink);background:var(--bg);border:1px solid var(--line2);padding:3px 4px;width:86px}
#camPanel input[type=checkbox]{width:auto}
#camPanel .cam-msg{border:1px solid var(--line2);padding:8px;margin:8px 0;white-space:pre-wrap;font:12px/1.4 var(--mono)}
#camPanel .cam-msg.cam-bad{border-color:var(--bad);color:var(--bad)}
#camPanel .cam-msg.cam-ok{border-color:var(--ok)}
#camPanel ul{margin:4px 0 0 18px;padding:0}
#camPanel .cam-state{display:block;font:11px/1.3 var(--mono);color:var(--warn)}
#camPanel .cam-state.cam-unknown{color:var(--bad)}
#camPanel .cam-narrow{display:none;margin-top:4px}
@media(max-width:700px){#camPanel .cam-wide{display:none}#camPanel .cam-narrow{display:block}#camPanel .cam-set thead{display:none}#camPanel .cam-set tr{display:grid;grid-template-columns:minmax(0,1fr) auto auto;border-bottom:1px solid var(--line)}#camPanel .cam-set td{border-bottom:none}#camPanel .cam-set td.cam-what{grid-column:1/-1;padding-top:0}}
`;
  const ICON = '<svg class="i" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><rect x="3" y="7" width="18" height="12" rx="1"/><circle cx="12" cy="13" r="3.5"/><path d="M8 7l1.5-2.5h5L16 7"/></svg>';
  const P = { tab: 'camera', data: null, result: null, timer: 0, busy: false };

  function el(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === 'class') e.className = v; else if (k.startsWith('on')) e[k] = v; else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
    }
    for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) e.append(c.nodeType ? c : String(c));
    return e;
  }
  const num = n => n === null || n === undefined ? 'n/a' : n >= 1e6 ? (n / 1e6).toFixed(2) + ' M' : n >= 1e3 ? (n / 1e3).toFixed(1) + ' k' : String(n);

  async function load() {
    try {
      const r = await fetch('/api/v1/cameras', { cache: 'no-store' });
      P.data = await r.json();
    } catch (e) {
      P.data = { error: String(e) };
    }
  }

  async function cmd(op, args) {
    P.busy = true;
    render();
    let out;
    try {
      const r = await fetch('/api/v1/cmd', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ op, args }) });
      const j = await r.json();
      out = j.ok ? { ok: true, op, args, result: j.result } : { ok: false, op, args, message: (j.error && j.error.message) || JSON.stringify(j) };
    } catch (e) {
      out = { ok: false, op, args, message: String(e) };
    }
    P.result = out;
    P.busy = false;
    await load();
    render();
  }

  function input(s, v) {
    const id = 'cam-' + s.key.replace(/\W/g, '_');
    if (s.kind === 'bool') return el('input', { id, type: 'checkbox', checked: v === undefined || v === null ? s.default === true : !!v });
    if (s.kind && s.kind.choice) return el('select', { id }, s.kind.choice.map(c => el('option', { value: c, selected: String(v) === c }, c)));
    if (s.kind && s.kind.int) return el('input', { id, type: 'number', min: s.kind.int[0], max: s.kind.int[1], step: 1, value: v === undefined || v === null ? s.default : v });
    return el('span', { class: 'cam-dim' }, v === undefined || v === null ? '' : String(v));
  }
  function read(s) {
    const e = document.getElementById('cam-' + s.key.replace(/\W/g, '_'));
    if (!e) return undefined;
    if (e.type === 'checkbox') return e.checked;
    if (e.type === 'number') return Number(e.value);
    return e.value;
  }

  function args(cam, s, panel) {
    const rowsOf = g => panel.settings.filter(x => x.group === g);
    const groupVals = g => Object.fromEntries(rowsOf(g).map(x => [x.arg, read(x)]));
    switch (s.group) {
      case 'bias': return cam === 'imx636' ? { bias: { [s.arg]: read(s) } } : { controls: { ['bias_' + s.arg]: read(s) } };
      case 'stc': { const g = groupVals('stc'); return { stc: g.mode, stc_ms: g.ms }; }
      case 'afk': return { afk: groupVals('afk') };
      case 'erc': {
        const g = groupVals('erc');
        if (cam === 'imx636') return { erc: { on: g.on, kev_s: g.kev_s } };
        const now = P.data.now || {}, drv = now.driver || {}, per = (now.scale || {})[s.key] || 1;
        return { controls: { [drv[s.key]]: s.kind === 'bool' ? (read(s) ? 1 : 0) : Math.round(read(s) * per) } };
      }
      case 'roi': { const g = groupVals('roi'); return { roi: g.on ? { x: g.x, y: g.y, width: g.width, height: g.height } : null }; }
      case 'batch': return { batch_ms: Number(read(s)) };
    }
    return null;
  }

  function presetCmd(cam, p) {
    if (cam === 'imx636') return ['sensor.set', { preset: p.key }];
    if (p.key === 'factory') return ['sensor.reset', {}];
    const controls = {};
    for (const [k, v] of Object.entries(p.values || {})) if (k.startsWith('sensor.bias_')) controls[k.slice(7)] = v;
    return ['sensor.set', { controls }];
  }

  function resultBox() {
    const r = P.result;
    if (!r) return null;
    const what = r.op + ' ' + JSON.stringify(r.args);
    if (!r.ok) return el('div', { class: 'cam-msg cam-bad', role: 'alert' }, 'Refused: ' + r.message + '\n' + what);
    const applied = r.result && r.result.applied;
    if (!applied) return el('div', { class: 'cam-msg cam-ok' }, 'Done: ' + what + '\nThe sensor now reports: ' + JSON.stringify((r.result && (r.result.controls || r.result.stc)) || r.result).slice(0, 600));
    return el('div', { class: 'cam-msg cam-ok' }, 'Done: ' + what + '\nLedger entries for this change:\n' + applied.map(ledgerLine).join('\n'));
  }

  function ledgerLine(e) {
    const rb = (e.read_back || []).slice(0, 3).map(x => x.register + ' wrote ' + x.wrote + ' read ' + x.read).join('; ');
    const more = (e.read_back || []).length > 3 ? ' (+' + (e.read_back.length - 3) + ' more registers)' : '';
    return [e.utc, e.event, e.setting || '', e.setting ? JSON.stringify(e.value) : '', e.state || (e.ok ? 'held' : 'failed'),
      'sensor time ' + e.sensor_us + ' us', e.drops_events ? 'DROPS EVENTS' : '', e.effective_kev_s ? 'effective ' + e.effective_kev_s + ' kev/s' : '', e.message || '', rb + more].filter(Boolean).join(' | ');
  }

  function historyLine(h) {
    const a = h.afk || {};
    const afk = h.afk_state === 'on' ? 'anti-flicker on ' + a.low_hz + '-' + a.high_hz + ' Hz' : 'anti-flicker ' + (h.afk_state || 'not known');
    return [h.utc, 'from packet ' + h.from_packet_seq, 'mask ' + h.mask_state + (h.mask_pixels ? ' (' + h.mask_pixels + ' pixels)' : ''), afk, h.learning ? 'Learn noise running' : ''].filter(Boolean).join(' | ');
  }

  function cameraView(cam) {
    const d = P.data, panel = d.cameras[cam], now = d.now || {}, vals = now.values || {}, settable = now.settable || [];
    const out = [];
    out.push(el('table', null, el('tbody', null, panel.about.filter(a => ['Sensor', 'Board', 'Resolution', 'Interface', 'Camera batching', 'Better at'].includes(a.label)).map(a => el('tr', null, el('th', null, a.label), el('td', null, a.value))))));
    const rate = d.rate || {};
    out.push(el('div', { class: 'cam-rate', 'aria-live': 'polite' },
      el('span', null, el('span', { class: 'cam-n', id: 'camRate' }, num(rate.ev_s)), ' events/s now'),
      el('span', null, el('span', { class: 'cam-n' }, num(rate.median_5s_ev_s)), ' median of the last 5 s'),
      el('span', { class: 'cam-dim' }, 'Keep the scene still to read the still-scene noise under the current settings.')));
    if ((now.drops_events || []).length) out.push(el('div', { class: 'cam-msg' }, 'Dropping events on the sensor now: ' + now.drops_events.join(', ')));
    if ((now.unknown || []).length) out.push(el('div', { class: 'cam-msg cam-bad' }, 'Not known (a write failed; Factory writes them again): ' + now.unknown.join(', ')));
    out.push(resultBox());
    out.push(el('h3', null, 'Presets'));
    for (const n of panel.preset_note || []) out.push(el('div', { class: 'cam-dim' }, n));
    const blocked = now.blocked || {};
    out.push(el('div', { class: 'cam-presets' }, panel.presets.map(p => el('div', { class: 'cam-preset' },
      el('b', null, p.name), p.candidate ? el('span', { class: 'cam-cand' }, 'experimental') : null, p.drops_events ? el('span', { class: 'cam-drop' }, 'drops events') : null,
      el('div', { class: 'cam-dim' }, p.sets), el('div', null, 'Measured: ' + p.measured), p.earlier && p.earlier !== 'none' ? el('div', { class: 'cam-dim' }, 'Earlier: ' + p.earlier) : null,
      el('div', { class: 'cam-k' }, p.status),
      blocked[p.key] ? el('div', { class: 'cam-msg cam-bad' }, 'Not available: this driver does not list ' + blocked[p.key].join(', ') + '.') : null,
      el('button', { 'data-preset': p.key, disabled: P.busy || !!blocked[p.key], onclick: () => cmd(...presetCmd(cam, p)) }, 'Use ' + p.name)))));
    out.push(el('h3', null, 'Settings'));
    for (const n of panel.note) out.push(el('div', { class: 'cam-dim' }, n));
    const states = now.states || {};
    const stateOf = k => states[k] ? el('span', { class: 'cam-state' + (states[k].state === 'unknown' ? ' cam-unknown' : '') }, states[k].state + ': ' + states[k].reason) : null;
    out.push(el('table', { class: 'cam-set' },
      el('thead', null, el('tr', null, el('th', null, 'Setting'), el('th', null, 'Now'), el('th', null, ''), el('th', null, 'What it does'), el('th', { class: 'cam-wide' }, 'Example'), el('th', { class: 'cam-wide' }, 'Cost'))),
      el('tbody', null, panel.settings.map(s => {
        const can = settable.includes(s.key) && s.group !== 'none' && s.group !== 'mask';
        const why = s.group === 'mask' ? 'Noise panel' : s.group === 'none' ? 'set at start' : 'not offered by this driver';
        return el('tr', { 'data-key': s.key },
          el('td', null, el('b', null, s.name), s.drops_events ? el('span', { class: 'cam-drop' }, 'drops events') : null, el('div', { class: 'cam-k' }, s.key + ' · ' + s.range)),
          el('td', null, can ? input(s, vals[s.key]) : el('span', null, vals[s.key] === undefined ? '' : String(vals[s.key])), stateOf(s.key)),
          el('td', null, can ? el('button', { disabled: P.busy, onclick: () => cmd('sensor.set', args(cam, s, panel)) }, 'Set') : el('span', { class: 'cam-dim' }, why)),
          el('td', { class: 'cam-what' }, s.effect, el('div', { class: 'cam-narrow cam-dim' }, 'Example: ' + s.example), el('div', { class: 'cam-narrow cam-dim' }, 'Cost: ' + s.cost)),
          el('td', { class: 'cam-wide cam-dim' }, s.example), el('td', { class: 'cam-wide cam-dim' }, s.cost));
      }))));
    if (now.ledger) {
      out.push(el('h3', null, 'Ledger: the newest sensor changes'));
      out.push(el('div', { class: 'cam-msg', id: 'camLedger' }, now.ledger.length ? now.ledger.map(ledgerLine).join('\n') : 'No change since the camera started.'));
    }
    if (now.history) {
      out.push(el('h3', null, 'Sensor changes: the mask and anti-flicker as the sensor confirmed them, newest first'));
      out.push(el('div', { class: 'cam-msg', id: 'camHistory' }, now.history.length ? now.history.map(historyLine).join('\n') : 'No change since the camera started.'));
    }
    out.push(el('h3', null, 'How to use this panel'));
    out.push(el('ul', null, d.how.map(h => el('li', null, h.replace(/\*\*/g, '')))));
    return out;
  }

  function compareView() {
    const c = P.data.compare;
    return [el('table', { id: 'camCompare' }, el('thead', null, el('tr', null, c.columns.map(x => el('th', null, x)))),
      el('tbody', null, c.rows.map(r => el('tr', null, el('th', null, r[0]), r.slice(1).map(x => el('td', null, x))))))];
  }

  function render() {
    const box = document.getElementById('camPanel');
    if (!box || box.hidden) return;
    const d = P.data, body = box.querySelector('.cam-cb');
    const cam = d && d.connected;
    box.querySelector('#camTitle').textContent = cam ? 'Camera: ' + d.cameras[cam].name : 'Camera';
    for (const b of box.querySelectorAll('[data-tab]')) b.classList.toggle('cam-on', b.dataset.tab === P.tab);
    body.replaceChildren();
    if (!d) return body.append('Loading.');
    if (d.error) return body.append(el('div', { class: 'cam-msg cam-bad' }, 'The Studio did not answer: ' + d.error));
    if (P.tab === 'compare' || !cam) {
      if (!cam && P.tab !== 'compare') body.append(el('div', { class: 'cam-msg' }, 'No camera is connected: the source is ' + (d.source || 'none') + '. Here is what each camera offers.'));
      return body.append(...compareView());
    }
    body.append(...cameraView(cam).filter(Boolean));
  }

  function editing() {
    const a = document.activeElement;
    return a && a.closest && a.closest('#camPanel') && /INPUT|SELECT/.test(a.tagName);
  }

  async function tick() {
    await load();
    if (editing()) {
      const r = document.getElementById('camRate');
      if (r && P.data.rate) r.textContent = num(P.data.rate.ev_s);
    } else if (!P.busy) render();
  }

  function open(on) {
    const box = document.getElementById('camPanel');
    box.hidden = !on;
    document.getElementById('riCamera').setAttribute('aria-pressed', on ? 'true' : 'false');
    clearInterval(P.timer);
    if (on) {
      P.timer = setInterval(tick, 1000);
      tick();
    }
  }

  function setup() {
    document.head.append(el('style', null, CSS));
    const box = el('div', { id: 'camPanel', role: 'dialog', 'aria-label': 'Camera', hidden: true },
      el('div', { class: 'cam-ch' }, el('b', { id: 'camTitle' }, 'Camera'),
        el('button', { 'data-tab': 'camera', onclick: () => { P.tab = 'camera'; render(); } }, 'This camera'),
        el('button', { 'data-tab': 'compare', onclick: () => { P.tab = 'compare'; render(); } }, 'Compare cameras'),
        el('span', { class: 'cam-sp' }), el('button', { 'aria-label': 'Close the camera panel', onclick: () => open(false) }, 'Close')),
      el('div', { class: 'cam-cb' }));
    document.body.append(box);
    const rail = document.getElementById('rail');
    const b = el('button', { class: 'ri', id: 'riCamera', title: 'Camera: what this camera is, its settings and presets', 'aria-pressed': 'false', onclick: () => open(box.hidden) });
    b.innerHTML = ICON + '<span class="rl">Camera</span>';
    if (rail) rail.insertBefore(b, rail.querySelector('.rspacer'));
    else { b.style.cssText = 'position:fixed;left:8px;bottom:8px;z-index:76;width:auto;height:auto;padding:6px'; document.body.append(b); }
    if (/[?&]camera=(1|compare)/.test(location.search)) {
      if (/camera=compare/.test(location.search)) P.tab = 'compare';
      open(true);
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', setup); else setup();
})();
