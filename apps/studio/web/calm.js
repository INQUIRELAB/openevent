/* ===== calm.js : the calm page in real mode (inlined after real.js, in the calm page only) =====
   The design's NOISE menu chooses the picture only (noise.set: Clean, Max clean, Show everything); the sensor and
   recordings never change with it. The stuck pixels at the sensor have their own control in Settings > Noise
   (noise.mute, noise.learn, noise.cancel, noise.undo, noise.forget), and the NOISE menu says, with Show everything,
   how many are muted there. The page's own speck filter stays off: the server's filter decides what the picture and
   every Views tile show, so Clean reaches every picture style. */
'use strict';
(() => {
  if (!REAL.on || !REAL.calm) return;
  const R = REAL;
  const NAME = { clean: 'Clean', max: 'Max clean', all: 'Show everything' };
  /* the three choices change only the picture; the sensor and recordings stay as they are */
  const LINE = () => R.live ? {
    clean: 'Hides lone dots in the picture. Recordings keep every event the sensor sent.',
    max: 'Also needs two neighbours, so faint real motion may fade too. Picture only, like Clean.',
    all: 'Draws every event in the picture. Picture only: the sensor and recordings stay as they are.',
  } : {
    clean: 'Hides lone dots in the picture. The file is not changed.',
    max: 'Also needs two neighbours, so faint real motion may fade too. The file is not changed.',
    all: 'Draws every event in the file.',
  };
  /* a click shows at once; the page keeps that choice until the meters carry it, so a quick second N press acts on it */
  let pending = null, pendAt = 0, key = '';
  const nz = () => R.nz() || {};
  const can = () => R.live && V.mode === 'live' && !!(R.m && R.m.source && R.m.source.state === 'streaming');

  /* the server's choice is the page's choice; a click shows at once and the server's answer settles it */
  const expired = () => pending && performance.now() - pendAt > 4000;
  window.noiseMode = () => { if (expired()) { pending = null; key = ''; } return pending || nz().mode || 'clean'; };
  window.setNoise = m => {
    if (m !== 'all') NOISE.last = m;
    pending = m; pendAt = performance.now(); refreshNoise();
    R.cmd('noise.set', { mode: m }).then(r => { if (!r.ok) { pending = null; toast('Noise not changed', r.error.message, 'bad'); } key = ''; refreshNoise(); });
  };
  const op = (o, label) => R.cmd(o).then(r => { if (!r.ok) toast(label + ' not done', r.error.message, 'bad'); key = ''; refreshNoise(); });
  window.noiseStart = () => {
    if (!R.needLive('Learn noise')) return;
    if (V.mode !== 'live') return toast('Learn noise needs the live picture', 'Go back to Live and keep the scene still.', 'warn');
    R.cmd('noise.learn').then(r => { if (!r.ok) toast('Learn noise did not start', r.error.message, 'bad'); key = ''; refreshNoise(); });
  };
  window.noiseCancel = () => op('noise.cancel', 'Cancel');
  window.noiseForget = () => op('noise.forget', 'Forget');
  const noiseUndo = () => op('noise.undo', 'Undo');

  /* Learn noise in progress, from the server: [fraction done, seconds left, words] */
  const learning = () => {
    const L = nz().learn; if (!L) return null;
    const left = Math.max(0, Math.ceil(L.left_s || 0));
    return [L.progress || 0, left, L.phase === 'clearing' ? 'Switching the sensor mask off' : L.phase === 'computing' ? 'Working out the noisy pixels' : (L.progress || 0) === 0 ? 'Starting in a moment' : 'Learning, ' + left + ' s left'];
  };
  window.noiseBtnSync = () => {
    const m = noiseMode(), L = learning(), t = L ? 'Learning ' + L[1] + ' s' : NAME[m] || m;
    setText('noiseBtnTxt', t); setText('noiseBtn2Txt', t);
    $$('#noiseBtn, #noiseBtn2').forEach(b => { b.classList.remove('cust'); b.classList.toggle('learning', !!L); b.style.setProperty('--np', ((L ? L[0] : 0) * 100).toFixed(1) + '%'); });
  };
  /* the stuck pixels in one line: how many are saved, and what the sensor holds (real.js maskTxt says writing, failed,
     waiting, not muted) */
  const mutedLine = n => {
    const mk = n.mask, st = (n.sensor || {}).state, px = mk ? fmtN(mk.pixels) + (mk.pixels === 1 ? ' stuck pixel' : ' stuck pixels') : 'No stuck pixels saved';
    if (!mk && st !== 'failed' && st !== 'writing') return [px, R.live ? 'Learn noise finds the pixels that fire on their own in a still scene.' : 'Stuck pixels are a camera setting: a file has none.'];
    return [px, R.maskTxt(n)];
  };
  /* how many pixels the sensor mutes now, in one line (the NOISE menu with Show everything) */
  const atSensor = n => {
    const mk = n.mask, ss = n.sensor || {}, held = ss.held && ss.held.mask;
    if (!R.live) return 'A file has no sensor: Clean and Max clean hide its stuck pixels in the picture.';
    // a claim only from a state the sensor confirmed; writing, failed, waiting and not responding first
    if (ss.state === 'applied') return fmtN(held ? held.pixels : mk ? mk.pixels : 0) + ' stuck pixels are muted at the sensor.';
    if (ss.state === 'cleared') return 'No pixels are muted at the sensor.';
    return R.maskTxt(n);
  };
  /* Learn noise running: its bar, words and Cancel */
  const learnRun = L => [h('div', { class: 'nbar' }, h('i', { style: 'width:' + (L[0] * 100).toFixed(1) + '%' })), h('div', { class: 'nrow' }, h('span', { class: 'num' }, L[2]), h('span', { class: 'spacer' }), h('button', { class: 'btn sm', onclick: noiseCancel }, 'Cancel')),
    h('p', { class: 'nhint' }, 'Keep the scene still. Nothing changes until it finishes.')];
  /* the NOISE menu also holds the stuck pixels at the sensor: Learn noise and Undo are used often (a
     request to "calibrate the current one as noise"), Mute and Forget sometimes. Settings > Noise keeps the same controls. */
  const stuckPop = n => {
    const L = learning(), ok = can(), mk = n.mask, live = R.live;
    const sw = h('button', { class: 'tgl', role: 'switch', id: 'nzMuteP', 'aria-checked': String(!!n.mute), 'aria-label': 'Mute stuck pixels',
      title: live ? 'On: the sensor stops sending the stuck pixels, and recordings skip and list them. Off: every pixel sends.' : 'A camera setting: a file has no sensor.',
      onclick: () => { const v = sw.getAttribute('aria-checked') !== 'true'; R.cmd('noise.mute', { on: v }).then(r => { if (!r.ok) toast('Not changed', r.error.message, 'bad'); key = ''; refreshNoise(); }); } },
      h('span', { class: 'trk' }, h('i')), h('span', { class: 'st' }));
    if (!live || L) sw.disabled = true;
    const box = h('div', { class: 'nlearn nsens nstuck', id: 'nzPop' },
      h('div', { class: 'nrow' }, h('b', { class: 'nsh' }, 'Stuck pixels'), h('span', { class: 'spacer' }), h('span', { class: 'nml' }, 'Mute at the sensor'), sw),
      h('p', { class: 'nhint', id: 'nzPopLine' }, atSensor(n)));
    if (L) { box.append(...learnRun(L)); return box; }
    if (n.result && n.result.message && n.result.ok === false) box.append(h('p', { class: 'nhint', style: 'color:var(--warn)' }, n.result.message));
    box.append(h('div', { class: 'nrow' },
      h('button', { class: 'btn sm', id: 'learnBtnP', disabled: !ok, title: ok ? 'Keep the scene still for 10 s. Pixels that fire on their own are added to the stuck pixels and muted at the sensor.' : live ? 'Go back to Live, with the camera streaming' : 'Needs the live camera; Studio is playing a file.', onclick: noiseStart }, mk ? 'Learn again' : 'Learn noise'),
      h('button', { class: 'btn sm ghost', id: 'undoBtnP', disabled: !n.undo, title: n.undo ? 'Back to the stuck pixels before the last change. Press again to go forward.' : 'Nothing to undo yet', onclick: noiseUndo }, 'Undo'),
      h('button', { class: 'btn sm ghost', id: 'forgetBtnP', disabled: !mk, title: mk ? 'Clear every stuck pixel. Undo brings them back.' : 'No stuck pixels saved', onclick: noiseForget }, 'Forget')));
    return box;
  };
  window.fillNoise = box => {
    const n = nz(), mode = noiseMode(), u = box.dataset.u || (box.dataset.u = 'nz' + (++NOISE_UID)), had = box.contains(document.activeElement), menu = !box.closest('#spanel');
    box.innerHTML = '';
    ['clean', 'max', 'all'].forEach(v => box.append(h('label', { class: 'nrad' }, h('input', { type: 'radio', name: u, checked: mode === v, onchange: () => setNoise(v) }), h('span', { class: 'nt' }, h('b', null, NAME[v]), h('span', null, LINE()[v])))));
    if (menu) box.append(stuckPop(n));
    if (had) { const r = $('input:checked', box); if (r) r.focus(); }
  };
  /* Settings > Noise: the stuck pixels at the sensor, the one control that changes what the sensor sends */
  const stuckSec = () => {
    const n = nz(), [px, line] = mutedLine(n), L = learning(), ok = can();
    const sec = h('div', { class: 'sec', id: 'nzOnSensor' }, h('header', null, h('h4', null, 'Stuck pixels'), h('span', { class: 'lab' }, 'on the sensor')));
    const mute = toggleRow('Mute stuck pixels', R.live ? 'The sensor stops sending them: recordings skip them, and each recording lists them. Off: every pixel sends.' : 'A camera setting: a file has no sensor.', !!n.mute, v => {
      R.cmd('noise.mute', { on: v }).then(r => { if (!r.ok) toast('Not changed', r.error.message, 'bad'); key = ''; refreshNoise(); });
    });
    const tb = $('.tgl', mute); if (tb) { tb.id = 'nzMute'; if (!R.live || L) tb.disabled = true; }
    sec.append(mute, h('div', { class: 'tg' }, h('span', { class: 'tl' }, px, h('small', { id: 'nzSensorLine' }, line))));
    if (L) sec.append(h('div', { class: 'nlearn' }, ...learnRun(L)));
    else {
      if (n.result && n.result.message && n.result.ok === false) sec.append(h('p', { class: 'nhint', style: 'color:var(--warn)' }, n.result.message));
      sec.append(h('div', { class: 'nrow', style: 'display:flex;gap:8px;margin:4px 0 6px' },
        h('button', { class: 'btn sm', id: 'learnBtnS', disabled: !ok, title: ok ? 'Learn which pixels fire on their own in a still scene' : R.live ? 'Go back to Live, with the camera streaming' : 'Needs the live camera; Studio is playing a file.', onclick: noiseStart }, n.mask ? 'Learn again' : 'Learn noise'),
        n.undo ? h('button', { class: 'btn sm ghost', onclick: noiseUndo, title: 'Back to the stuck pixels before the last change' }, 'Undo') : null,
        n.mask ? h('button', { class: 'btn sm ghost', onclick: noiseForget, title: 'Clear every stuck pixel' }, 'Forget') : null),
        h('p', { class: 'hint' }, !R.live ? 'Learn noise needs the live camera.' : !ok ? 'Go back to Live to learn noise.' : 'Keep the scene still for 10 seconds. Pixels above ' + (n.learn_rate_ev_s || 50) + ' events/s are added to the stuck pixels and muted at the sensor. The picture choices never change them.'));
    }
    return sec;
  };
  /* the page's own speck filter stays off: the server's filter covers every picture style */
  const isoOff = () => ISO_MODES.forEach(k => { S.view.iso[k] = false; });
  isoOff(); syncPanes();

  /* Settings > Noise: the noise choice and Learn noise, then what the sensor holds */
  const rs = window.renderSettings;
  window.renderSettings = function (...a) {
    const r = rs.apply(this, a);
    if (SET_TAB === 'noise') {
      const note = $('#noiseNote'); if (note) setText(note, 'saved in Studio');
      const old = $$('#spanel .sec').find(x => { const t = $('header h4', x); return t && t.firstChild && t.firstChild.textContent === 'Stuck pixels on the camera'; });
      if (old) old.replaceWith(stuckSec());
      if (!R.live) { const ch = $$('#spanel .sec').find(x => { const t = $('header h4', x); return t && t.firstChild && t.firstChild.textContent === 'Camera chip filters'; }); const tl = ch && $('.tl', ch); if (tl) tl.firstChild.textContent = 'Light flicker and the sensor noise filter: camera only'; }
    }
    /* the driver does not report how many events the camera's rate limit dropped: say nothing rather than a guess */
    const ed = $('#ercDrops'); if (ed) ed.remove();
    if (S.view.iso && ISO_MODES.some(k => S.view.iso[k])) { isoOff(); syncPanes(); }
    rareParts();
    return r;
  };

  /* ---------- round calm2: the rarely used functions, in Settings ---------- */
  const secOf = title => $$('#spanel .sec').find(x => { const t = $('header h4', x); return t && t.firstChild && t.firstChild.textContent === title; });
  const camOnly = 'Needs the live camera; Studio is playing a file.';
  /* a button that changes the camera asks for a second click within 4 s */
  const twice = (b, label, fn) => { let armed = 0; b.onclick = () => { if (performance.now() - armed < 4000) { armed = 0; b.textContent = label; fn(); } else { armed = performance.now(); b.textContent = 'Click again to confirm'; setTimeout(() => { if (armed) { armed = 0; b.textContent = label; } }, 4000); } }; return b; };
  const sensorOp = (op, done) => R.cmd(op).then(r => { if (!r.ok) return toast('Not done', r.error.message, 'bad'); R.adoptSensor(r.result); toast(done, '', 'ok'); });
  function rareParts() {
    const tabs = $('#spanel .tabs');
    if (tabs && !$('[data-tab=diag]', tabs)) tabs.append(h('button', { role: 'tab', 'data-tab': 'diag', 'aria-selected': SET_TAB === 'diag', onclick: () => { SET_TAB = 'diag'; renderSettings(); } }, 'Diagnostics'));
    const cur = tabs && $('[aria-selected=true]', tabs); if (cur && cur.scrollIntoView) cur.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    const body = $('#spanel .body'); if (!body) return;
    if (SET_TAB === 'diag') diagBody(body);
    if (SET_TAB === 'advanced') {
      const sv = secOf('Sensor values');
      if (sv) sv.append(h('div', { style: 'display:flex;gap:8px;margin:2px 0 12px;flex-wrap:wrap' },
        h('button', { class: 'btn sm', id: 'sensRefresh', disabled: !R.live, title: R.live ? 'Read every value again from the camera driver' : camOnly, onclick: () => sensorOp('sensor.refresh', 'Read again from the camera') }, 'Read again from the camera'),
        twice(h('button', { class: 'btn sm ghost', id: 'sensReset', disabled: !R.live, title: R.live ? 'Put the six sensor values back to the camera driver\'s defaults' : camOnly }, 'Reset to the driver defaults'), 'Reset to the driver defaults', () => sensorOp('sensor.reset', 'Sensor values reset'))));
    }
    if (SET_TAB === 'capture') {
      const mr = secOf('Motion recordings');
      if (mr) mr.append(h('div', { style: 'display:flex;gap:8px;margin:2px 0 12px;align-items:center;flex-wrap:wrap' },
        h('button', { class: 'btn sm', id: 'trigRelearn', disabled: !R.live, title: R.live ? 'Learn the normal activity of the scene again' : camOnly, onclick: () => R.cmd('trigger.relearn').then(r => r.ok ? toast('Learning the normal level again', 'Motion recording compares against it.', 'ok') : toast('Not done', r.error.message, 'bad')) }, 'Learn the normal level again'),
        h('span', { class: 'hint', style: 'margin:0' }, 'After the scene changed for good, such as a light switched on.')));
    }
    if (SET_TAB === 'layout') body.append(h('div', { class: 'sec' }, h('header', null, h('h4', null, 'Other pages')),
      h('div', { style: 'display:flex;gap:8px;margin:2px 0 12px;flex-wrap:wrap' }, h('a', { class: 'btn sm', id: 'linkClassic', href: '/classic' }, 'Classic layout'), h('a', { class: 'btn sm ghost', id: 'linkBasic', href: '/basic' }, 'Basic view')),
      h('p', { class: 'hint' }, 'The classic layout shows every panel at once. The basic view is a bare picture with raw numbers.')));
  }
  /* Settings > Diagnostics: every raw number of the basic view, the disk speed, the addresses scripts use */
  const API = [['/api/v1/state', 'everything Studio knows now'], ['/api/v1/sensor', 'the sensor values'], ['/api/v1/storage', 'disk numbers'], ['/api/v1/clips', 'recordings and files'], ['/api/v1/snapshots', 'snapshots'], ['/healthz', 'answers ok']];
  function diagBody(body) {
    const sec = (t, right, ...k) => h('div', { class: 'sec' }, h('header', null, h('h4', null, t), right ? h('span', { class: 'lab' }, right) : null), ...k);
    body.append(sec('Raw numbers', 'from Studio, live', h('dl', { class: 'kv', id: 'diagKv', style: 'margin:4px 0 14px' })),
      sec('Disk', null, h('div', { class: 'tg' }, h('span', { class: 'tl' }, 'Disk write speed', h('small', { id: 'diagDisk' }, '')),
        h('button', { class: 'btn sm', id: 'diagCal', title: 'Writes and syncs 64 MB in the recordings folder, then deletes it', onclick: e => { const b = e.currentTarget; b.disabled = true; setText(b, 'Measuring…');
          R.cmd('storage.calibrate').then(r => { b.disabled = false; setText(b, 'Measure again'); if (!r.ok) return toast('Not measured', r.error.message, 'bad'); toast('Disk measured', (r.result.write_bytes_s / 1e6).toFixed(1) + ' MB/s', 'ok'); diagFill(); }); } }, 'Measure'))),
      sec('For scripts', 'no sign-in', h('p', { class: 'hint' }, 'Studio answers these addresses on this port. Commands go to POST /api/v1/cmd or the WebSocket /ws/v1.'),
        h('div', { id: 'diagApi', style: 'display:flex;flex-direction:column;gap:6px;margin:0 0 14px' }, ...API.map(([p, d]) => h('div', null, h('a', { class: 'lnk', href: p, target: '_blank', rel: 'noopener', style: 'font:500 12.5px var(--mono)' }, p), h('span', { class: 'hint', style: 'margin:0 0 0 10px' }, d)))),
        h('div', { style: 'display:flex;gap:8px;margin:0 0 12px;flex-wrap:wrap' }, h('a', { class: 'btn sm', href: '/basic', id: 'diagBasic' }, 'Basic view'), h('a', { class: 'btn sm ghost', href: '/classic', id: 'diagClassic' }, 'Classic layout'))));
    diagFill();
  }
  const num = (v, d) => typeof v === 'number' && isFinite(v) ? (d == null ? fmtN(Math.round(v)) : v.toFixed(d)) : 'n/a';
  function diagFill() {
    const kv = $('#diagKv'); if (!kv) return;
    const m = R.m || {}, st = m.stats || {}, tr = m.transport || {}, pr = m.process || {}, lg = m.ledger || {}, src = m.source || {}, sto = m.storage || {};
    const rates = tr.mode === 'live' ? st : tr, off = typeof rates.ev_s === 'number' && typeof rates.on_s === 'number' ? Math.max(0, rates.ev_s - rates.on_s) : null;
    const rows = [['Connection', R.connected ? 'connected' : 'reconnecting'], ['Studio build', (R.hello && R.hello.build) || 'n/a'],
      ['Source', (src.kind || 'source') + ', ' + (src.state || 'waiting') + (src.message ? ' (' + src.message + ')' : '')], ['Playing from', (tr.mode || 'n/a') + (tr.playing === false ? ', paused' : '')],
      ['Events/s', num(rates.ev_s)], ['ON events/s', num(rates.on_s)], ['OFF events/s', num(off)], ['Busiest, last minute', num(st.peak_ev_s)],
      ['Data chunks received', num(st.packets)], ['Camera data, MB/s', num(typeof rates.bw_mbps === 'number' ? rates.bw_mbps / 8 : null, 2)],
      ['Pictures Studio draws, per s', num(m.fps)], ['Pictures this page shows, per s', num(R.fps)],
      ['Processor use, % of all cores', num(pr.cpu_pct_all, 1)], ['Studio memory, MB', num(pr.rss_mb, 1)],
      ['Picture lane thinned, data chunks', num(lg.view_thinned_packets)], ['Studio notifications missed', num(R.notificationDrops)],
      ['Pages on the Views screen', num(m.views_clients)], ['Loss counts', lg.summary || 'waiting']];
    kv.innerHTML = ''; rows.forEach(([k, v]) => kv.append(h('dt', null, k), h('dd', null, v)));
    const w = sto.write; setText('diagDisk', w && w.write_bytes_s ? (w.write_bytes_s / 1e6).toFixed(1) + ' MB/s, measured ' + (w.measured_utc ? clockHMS(new Date(w.measured_utc)) : '') : 'Not measured yet');
  }
  let diagAt = 0;
  const openDiag = () => { v3Close(); SET_TAB = 'diag'; go('settings'); };
  console.info('Studio: the camera driver does not report the data rate limit\'s dropped events, so "Camera dropped" is not shown.');
  try { Object.defineProperty(Cap, 'ercDrops', { get: () => 0, set: () => { }, configurable: true }); } catch (e) { }
  const css = document.createElement('style');
  /* round calm2: the camera setup leaves the view bar for More > Camera setups and Settings > Setups (rarely used);
     the NOISE menu's stuck-pixel block */
  css.textContent = '#cLedger.erc #lgErc,#cLedger.erc #lgErcL{display:none!important}.npop .nsens .lnk{flex:none}#presetBtn{display:none!important}'
    + '.npop .nstuck{border-top:1px solid var(--line);margin-top:2px}.npop .nstuck .nsh{font:600 13px/1.25 var(--font)}.npop .nstuck .nml{font:400 12px var(--font);color:var(--ink2)}.npop .nstuck .tgl{height:22px}';
  document.head.append(css);

  /* the meters carry the noise state: the menus follow it, the NOISE button shows Learn noise's progress */
  const om = R.onMeters.bind(R);
  R.onMeters = m => {
    om(m);
    /* the camera's data rate limit drops events before they are sent and the driver does not count them: say so, no number */
    if (R.live && S.settings.erc.on) { const ln = $('#lgNote'); if (ln && !/rate limit is on/.test(ln.textContent)) ln.textContent += " The camera's data rate limit is on: what it drops before sending is not reported."; }
    const n = m.noise; if (!n) return;
    if (pending && (n.mode === pending || expired())) { pending = null; key = ''; }
    const k = JSON.stringify([n.mode, n.mute, n.mask && n.mask.hash, n.mask && n.mask.pixels, n.undo, n.learn && n.learn.phase, n.learn && Math.round(n.learn.left_s), n.result && n.result.message, n.sensor && n.sensor.state, can()]);
    if (k !== key) {
      key = k; if (!pending) refreshNoise();
      // Settings > Noise is drawn again whole: the count, the switch and the line always agree
      const old = $('#nzOnSensor'); if (old) old.replaceWith(stuckSec());
    }
    noiseBtnSync();
    if (S.screen === 'settings' && SET_TAB === 'diag' && performance.now() - diagAt > 500) { diagAt = performance.now(); diagFill(); }
  };

  /* the three-dot menu: the classic layout one click away; the demo's UI states are not offered on a real server */
  $('#btnMore').onclick = e => {
    v3Close();
    menu(e.currentTarget, [{ label: S.ui === 'dark' ? 'Light theme' : 'Dark theme', small: 'T', fn: () => $('#btnTheme').click() }, { label: 'Keyboard shortcuts', small: '?', fn: openHelp },
      { sep: true }, { label: 'Camera setups', desc: 'Load, save or revert a set of sensor values', fn: () => { v3Close(); SET_TAB = 'presets'; go('settings'); } },
      { label: 'Diagnostics', desc: 'Raw numbers, disk speed, addresses for scripts', fn: openDiag },
      { sep: true }, { label: 'Classic layout', desc: 'The earlier page, with every panel open', fn: () => { location.href = '/classic'; } }]);
  };
  $('#btnMore').title = 'More: light or dark, keyboard shortcuts, camera setups, diagnostics, classic layout';
  refreshNoise();
})();
