/* ===== v3.js : noise controls, loop and speed popovers, the three headline numbers, More menu, picture-tool menu ===== */
var NOISE = { muteOn: true, mask: null, n: 0, phase: 'idle', k0: 0, k: 0, counts: null, cfg: null, DUR: 10000 };
const NOISE_CAP = 0.05, NOISE_MIN = 10, ISO_MODES = ['polarity', 'surface', 'count', 'on', 'off', 'motion', 'rhythm', 'spacetime', 'voxel'];
const NOISE_NAME = { clean: 'Clean', max: 'Max clean', all: 'Show everything', custom: 'Custom' };
const NOISE_LINE = { clean: 'Hides lone dots and muted pixels. Recordings keep everything.', max: 'Also needs two neighbours, so faint real motion may fade.', all: 'Nothing hidden: every event the camera sends is drawn.' };
const SCALE_NAME = { lin: 'Even', sqrt: 'Compressed', log: 'Log' };
const MODE_DESC = { polarity: 'Brighter and darker changes in two colours', surface: 'Newest events bright, older ones fade out', count: 'How many events each pixel fired', on: 'Only the pixels that got brighter', off: 'Only the pixels that got darker', motion: 'The newest events, older ones fade', rhythm: 'Pixels that flash at a steady beat', spacetime: 'Across, down and time as a 3D block', voxel: 'The time window cut into 4 slices' };
let NOISE_UID = 0, nPop = null;

/* ---------- noise: Clean, Max clean, Show everything, and Learn noise ---------- */
function noiseLoad() {
  const s = store.get('noise', null); if (!s) return;
  NOISE.muteOn = s.muteOn !== false;
  if (s.idx && s.idx.length) { NOISE.mask = new Uint8Array(NPIX); s.idx.forEach(i => { if (i >= 0 && i < NPIX) NOISE.mask[i] = 1; }); NOISE.n = s.idx.length; NOISE.phase = 'done'; }
}
function noiseSave() { const idx = []; if (NOISE.mask) for (let i = 0; i < NPIX; i++) if (NOISE.mask[i]) idx.push(i); store.set('noise', { muteOn: NOISE.muteOn, idx }); }
/* the label is read from the settings, so the N key, the filters in Advanced and a loaded setup all agree with it */
function noiseMode() {
  const b = S.settings.baf, isoAll = ISO_MODES.every(k => S.view.iso[k]), isoNone = ISO_MODES.every(k => !S.view.iso[k]);
  if (b.on && b.support === 2 && isoAll) return 'max';
  if (!b.on && isoAll) return 'clean';
  if (!b.on && isoNone && !NOISE.muteOn) return 'all';
  return 'custom';
}
const fmtK = n => n >= 1e6 ? (n / 1e6).toFixed(1) + ' M' : n >= 1e3 ? Math.round(n / 1e3) + ' k' : String(Math.round(n));
function setNoise(m) {
  const b = S.settings.baf, was = JSON.stringify(b);
  if (m !== 'all') NOISE.last = m;   /* the N key goes back to this one, so Max clean is not lost */
  ISO_MODES.forEach(k => { S.view.iso[k] = m !== 'all'; });
  b.on = m === 'max'; if (m === 'max') b.support = 2;
  NOISE.muteOn = m !== 'all';
  applySettings(JSON.stringify(b) !== was); noiseSave(); refreshNoise();
  if (S.screen === 'settings' && SET_TAB === 'advanced') renderSettings();
}
function noiseStart() {
  if (V.mode !== 'live' || isFrozen()) return toast('Learn noise needs the live picture', 'Go back to Live and keep the scene still.', 'warn');
  const tmp = JSON.parse(JSON.stringify(S.settings)); tmp.baf.on = false; tmp.mask = false; tmp.roi.on = false;
  NOISE.cfg = compileCfg(tmp, true); NOISE.counts = new Uint16Array(NPIX); NOISE.k0 = NOISE.k = Math.floor(sceneNow()); NOISE.phase = 'learning'; refreshNoise();
}
/* The simulated stream cannot hold still, so the demo counts only the sensor-noise events it makes. The real build counts every
   event over 10 s of a still scene, and the muted pixels are hidden on the view lane only: the record branch never sees the mask (INV1). */
function noiseTick() {
  if (NOISE.phase !== 'learning') return;
  if (V.mode !== 'live' || isFrozen()) return noiseCancel();
  const end = Math.min(Math.floor(sceneNow()), NOISE.k0 + NOISE.DUR), c = NOISE.counts;
  for (let k = NOISE.k, lim = NOISE.k + 600; k < end && k < lim; k++) { const ev = getSlice(NOISE.cfg, k); for (let j = 0; j < ev.length; j++) { const e = ev[j], cl = (e >>> 26) & 3; if (cl === 1 || cl === 2) c[e & 0x1FFFF]++; } NOISE.k = k + 1; }
  const f = clamp((NOISE.k - NOISE.k0) / NOISE.DUR, 0, 1);
  $$('[data-nbar]').forEach(e => { e.style.width = (f * 100).toFixed(1) + '%'; }); $$('[data-ntxt]').forEach(e => setText(e, 'Learning, ' + Math.max(0, Math.ceil((1 - f) * NOISE.DUR / 1000)) + ' s left'));
  if (NOISE.k >= NOISE.k0 + NOISE.DUR) noiseFinish(); else noiseBtnSync();
}
function noiseFinish() {
  /* a pixel is noisy when it fired at least 10 times in the 10 s and at least 5 times the typical firing pixel; never more than 5 % of the sensor */
  const c = NOISE.counts, nz = [], cand = []; for (let i = 0; i < NPIX; i++) if (c[i]) nz.push(c[i]);
  nz.sort((a, b) => a - b); const T = Math.max(NOISE_MIN, 5 * (nz.length ? nz[nz.length >> 1] : 0));
  for (let i = 0; i < NPIX; i++) if (c[i] >= T) cand.push(i);
  cand.sort((a, b) => c[b] - c[a]); const pick = cand.slice(0, Math.floor(NPIX * NOISE_CAP)), m = new Uint8Array(NPIX); pick.forEach(i => { m[i] = 1; });
  NOISE.mask = m; NOISE.n = pick.length; NOISE.phase = 'done'; NOISE.counts = null; NOISE.cfg = null;
  if (noiseMode() === 'all') setNoise('clean'); else { NOISE.muteOn = true; applySettings(); noiseSave(); refreshNoise(); }
  toast('Noise learned', fmtN(NOISE.n) + ' noisy pixels muted', 'ok');
}
function noiseCancel() { NOISE.phase = NOISE.mask ? 'done' : 'idle'; NOISE.counts = null; NOISE.cfg = null; refreshNoise(); }
function noiseForget() { NOISE.mask = null; NOISE.n = 0; NOISE.phase = 'idle'; applySettings(); noiseSave(); refreshNoise(); toast('Muted pixels cleared', 'Every pixel is shown again.', 'warn'); }
function fillNoise(box) {
  const mode = noiseMode(), u = box.dataset.u || (box.dataset.u = 'nz' + (++NOISE_UID)), had = box.contains(document.activeElement);
  box.innerHTML = '';
  ['clean', 'max', 'all'].forEach(v => box.append(h('label', { class: 'nrad' }, h('input', { type: 'radio', name: u, checked: mode === v, onchange: () => setNoise(v) }), h('span', { class: 'nt' }, h('b', null, NOISE_NAME[v]), h('span', null, NOISE_LINE[v])))));
  if (mode === 'custom') box.append(h('p', { class: 'nhint', style: 'margin:8px 0 0;font:400 12.5px/1.4 var(--font);color:var(--warn)' }, 'Custom: the filters in Advanced do not match one of these.'));
  const L = h('div', { class: 'nlearn' });
  if (NOISE.phase === 'learning') L.append(h('div', { class: 'nbar' }, h('i', { 'data-nbar': '1' })), h('div', { class: 'nrow' }, h('span', { class: 'num', 'data-ntxt': '1' }, 'Learning, 10 s left'), h('span', { class: 'spacer' }), h('button', { class: 'btn sm', onclick: noiseCancel }, 'Cancel')), h('p', { class: 'nhint' }, 'Keep the scene still.'));
  else {
    const can = V.mode === 'live' && !isFrozen();
    if (NOISE.mask) L.append(h('div', { class: 'nres' }, h('b', null, fmtN(NOISE.n) + ' noisy pixels muted'), h('span', null, 'Hidden in the picture only. Saved in this browser.')));
    L.append(h('div', { class: 'nrow' }, h('button', { class: 'btn sm', id: 'learnBtn' + u, disabled: !can, title: can ? 'Learn which pixels fire on their own' : 'Go back to Live first', onclick: noiseStart }, NOISE.mask ? 'Learn again' : 'Learn noise'), NOISE.mask ? h('button', { class: 'btn sm ghost', onclick: noiseForget }, 'Forget') : null),
      h('p', { class: 'nhint' }, can ? 'Keep the scene still for 10 seconds.' : 'Go back to Live to learn noise.'));
  }
  box.append(L);
  if (had) { const r = $('input:checked', box); if (r) r.focus(); }
}
/* while Learn noise runs, the button itself shows the seconds left and fills like a bar, so the popover can be closed */
function noiseBtnSync() {
  const m = noiseMode(), L = NOISE.phase === 'learning', f = L ? clamp((NOISE.k - NOISE.k0) / NOISE.DUR, 0, 1) : 0;
  const t = L ? 'Learning ' + Math.max(0, Math.ceil((1 - f) * NOISE.DUR / 1000)) + ' s' : NOISE_NAME[m];
  setText('noiseBtnTxt', t); setText('noiseBtn2Txt', t);
  $$('#noiseBtn, #noiseBtn2').forEach(b => { b.classList.toggle('cust', m === 'custom' && !L); b.classList.toggle('learning', L); b.style.setProperty('--np', (f * 100).toFixed(1) + '%'); });
}
function refreshNoise() {
  noiseBtnSync();
  $$('.noisectl').forEach(fillNoise);
}
function openNoisePop(a) {
  closeMenu(); v3Close();
  const el = h('div', { class: 'npop', role: 'dialog', 'aria-label': 'Noise' }, h('div', { class: 'noisectl' }),
    h('div', { class: 'nfoot' }, h('span', null, 'Camera chip filters (light flicker, sensor noise filter) change what is recorded.'), h('button', { class: 'lnk', onclick: () => { v3Close(); SET_TAB = 'advanced'; go('settings'); } }, 'Open Advanced')));
  $('#layers').append(el); fillNoise($('.noisectl', el));
  const r = a.getBoundingClientRect(), w = el.offsetWidth, hh = el.offsetHeight; let x = r.left, y = r.bottom + 4; if (x + w > innerWidth - 8) x = innerWidth - w - 8; if (y + hh > innerHeight - 8) y = Math.max(8, innerHeight - hh - 8);
  el.style.left = Math.max(8, x) + 'px'; el.style.top = y + 'px'; a.setAttribute('aria-expanded', 'true'); nPop = el;
  setTimeout(() => document.addEventListener('pointerdown', outNoise, true), 0);
  const f = $('input:checked', el); if (f) f.focus();
}
function outNoise(e) { if (nPop && !nPop.contains(e.target) && !e.target.closest('#noiseBtn, #noiseBtn2')) v3Close(); }
function v3Close() {
  if (nPop) { nPop.remove(); nPop = null; document.removeEventListener('pointerdown', outNoise, true); $$('#noiseBtn, #noiseBtn2').forEach(b => b.setAttribute('aria-expanded', 'false')); }
  POPS.forEach(p => p.close());
}

/* ---------- timeline popovers: Loop a section, Speed ---------- */
const POPS = [];
function bindPop(btn, pop) {
  const close = () => { pop.hidden = true; btn.setAttribute('aria-expanded', 'false'); };
  btn.addEventListener('click', e => { e.stopPropagation(); const open = pop.hidden; v3Close(); closeMenu(); if (open) { pop.hidden = false; btn.setAttribute('aria-expanded', 'true'); loopUI(); } });
  document.addEventListener('pointerdown', e => { if (!pop.hidden && !pop.contains(e.target) && !btn.contains(e.target)) close(); }, true);
  POPS.push({ close });
}
function loopUI() {
  const live = V.mode === 'live', a = V.A, b = V.B, on = V.loop && a != null && b != null;
  const rel = t => V.mode === 'clip' ? fmtDur(t - V.clip.t0) : '−' + ((liveNow() - t) / 1000).toFixed(1) + ' s';
  setText('loopTxt', on ? 'Looping' : (a != null || b != null) ? 'Section marked' : 'Loop a section');
  $('#loopBtn').setAttribute('aria-pressed', on);
  setText('loopHelp', live ? 'Pause the picture or open a recording first. Then mark a start and an end, and turn on Repeat.' : 'Mark a start and an end on the timeline, then turn on Repeat.');
  setText('loopRead', a == null && b == null ? 'No section marked' : 'Start ' + (a == null ? 'not set' : rel(a)) + '  ·  End ' + (b == null ? 'not set' : rel(b)));
}

/* ---------- the three headline numbers, read from the cards that already hold them ---------- */
function v3Mirror() {
  setText('hnRateV', $('#rateBig').textContent); setText('hnRateU', $('#rateUnit').textContent);
  const lc = $('#lgChip'), lt = lc.textContent, lossy = lc.classList.contains('warn'), dropped = lt === 'Camera dropped events';
  $('#hnLoss').className = 'hn ' + (lossy ? 'warn' : lc.classList.contains('ok') ? 'ok' : ''); setText('hnLossT', dropped ? 'Camera dropped ' + fmtK(Cap.ercDrops) : lt);
  $('#hnLoss').title = (typeof REAL !== 'undefined' && REAL.on ? REAL.ledgerTitle() : dropped ? 'The camera dropped ' + fmtN(Cap.ercDrops) + ' events because its data rate limit is on. Studio counted every event it received. Click for the counts.' : lossy ? 'Events were lost. Click for the counts.' : V.mode === 'clip' ? 'The loss counts describe this file. Click for the counts.' : 'Nothing lost: every event the camera sent was received' + (S.rec.on ? ' and written to the open recording' : '') + '. Click for the counts.')
    + (typeof REAL !== 'undefined' && REAL.on && S.settings.erc.on && !dropped ? " The camera's data rate limit is on: what it drops before sending is not reported." : '');
  const can = V.mode === 'live' && !isFrozen(); if (NOISE.can !== can) { NOISE.can = can; refreshNoise(); }
  const d = $('#mDisk'), dn = /^[\d.,]+$/.test(d.textContent); setText('hnDiskV', dn ? d.textContent : '—'); setText($('#hnDisk span'), dn ? 'GB free' : 'disk space unknown'); $('#hnDisk').className = 'hn' + (d.classList.contains('bad') ? ' bad' : d.classList.contains('warn') ? ' warn' : '');
  if (!$('#btnSave').disabled) $('#btnSave').title = 'Keep the last ' + $('#ringSec').textContent + ' s as a recording (' + $('#ringMB').textContent + ')';
  $('#cLedger').classList.toggle('erc', !!S.settings.erc.on);
  setText('scaleTxt', 'Scale: ' + (SCALE_NAME[S.view.scale] || 'Compressed'));
  noiseBtnSync();
  loopUI();
  const th = THEMES[S.view.theme], k = S.view.theme, vk = $('#vwKey');
  if (vk && vk.dataset.k !== k) { vk.dataset.k = k; vk.innerHTML = '<span><i style="background:' + th.on + '"></i>ON, got brighter</span><span><i style="background:' + th.off + '"></i>OFF, got darker</span>'; }
}

/* ---------- picture tools: five icons and a More menu ---------- */
const TOOLMORE = [
  { head: 'Draw on the picture' },
  { id: 'roi', label: 'Use only part of the sensor', desc: 'Drag a window. The camera sends nothing outside it.', tool: true },
  { id: 'trig', label: 'Draw the motion area', desc: 'Only motion inside it starts a recording.', tool: true },
  { sep: true }, { head: 'Turn the picture' },
  { label: 'Flip left to right', small: 'F', fn: () => flip('x') }, { label: 'Flip top to bottom', small: 'Shift F', fn: () => flip('y') }, { label: 'Rotate 90°', small: 'W', fn: () => rotate() },
  { sep: true }, { head: 'Show' },
  { id: 'grid', label: 'Pixel grid', desc: 'Appears when zoomed in 6×.', small: 'G', toggle: 'grid' }, { id: 'pixhud', label: 'Pixel details on hover', toggle: 'pixhud' },
];
function toolMoreMenu(a) {
  const pj = isProjected(S.view.mode);
  menu(a, TOOLMORE.map(d => (d.sep || d.head) ? d : {
    label: d.label, desc: d.desc, small: d.small, disabled: pj && (d.id === 'roi' || d.id === 'trig' || d.id === 'pixhud'),
    checked: d.tool ? S.view.tool === d.id : d.toggle === 'grid' ? S.view.grid : d.toggle === 'pixhud' ? S.layout.pixhud : false,
    fn: () => { if (d.tool) { setTool(d.id); toast('Drag a rectangle on the picture', d.id === 'roi' ? 'It becomes the sensor window.' : 'Only motion inside it counts.', 'acc'); } else if (d.toggle) { if (d.toggle === 'pixhud') { S.layout.pixhud = !S.layout.pixhud; saveState(); } else S.view.grid = !S.view.grid; syncPanes(); syncTools(); } else d.fn(); } }));
}
function modeMenu(a) {
  const keys = Object.keys(RENDER_MODES);
  menu(a, [{ head: 'Pictures from the sensor' }, ...keys.map((k, i) => ({ label: RENDER_MODES[k], desc: MODE_DESC[k], small: String(i + 1), checked: k === S.view.mode, fn: () => setMode(k) })),
    { sep: true }, { head: 'More views' }, ...Object.keys(XMODES).map(k => ({ label: XMODES[k], desc: MODE_DESC[k], checked: k === S.view.mode, fn: () => setMode(k) })),
    { label: 'All views at once', desc: 'Every view side by side', small: 'V', fn: () => go('views') },
    { sep: true }, { head: 'Colours' }, ...Object.keys(THEMES).map(k => ({ label: THEMES[k].name, small: THEMES[k].note, checked: k === S.view.theme, fn: () => { S.view.theme = k; syncPanes(); saveState(); } }))]);
}

function v3Init() {
  $$('#noiseBtn, #noiseBtn2').forEach(b => { b.onclick = e => { if (nPop) v3Close(); else openNoisePop(e.currentTarget); }; });
  $('#btnMore').onclick = e => { v3Close(); menu(e.currentTarget, [{ label: S.ui === 'dark' ? 'Light theme' : 'Dark theme', small: 'T', fn: () => $('#btnTheme').click() }, { label: 'Keyboard shortcuts', small: '?', fn: openHelp }, { sep: true }, { label: 'UI states', small: 'demo only', fn: () => reviewMenu($('#btnMore')) }]); };
  $('#hnRate').onclick = () => { openInsp(); $('#insp').scrollTo({ top: 0, behavior: 'smooth' }); };
  $('#hnLoss').onclick = () => { openInsp(); const c = $('#cLedger'); c.classList.remove('collapsed'); $('#insp').scrollTo({ top: c.offsetTop - 4, behavior: 'smooth' }); };
  $('#hnDisk').onclick = () => go('recordings');
  $('#scaleBtn').onclick = e => menu(e.currentTarget, [{ head: 'Graph scale' }, { label: 'Even', desc: 'A straight scale. Big spikes hide small values.', checked: S.view.scale === 'lin', fn: () => { S.view.scale = 'lin'; syncPanes(); saveState(); } },
    { label: 'Compressed', desc: 'Square-root scale. Small values stay visible.', checked: S.view.scale === 'sqrt', fn: () => { S.view.scale = 'sqrt'; syncPanes(); saveState(); } },
    { label: 'Log', desc: 'Strongly compressed. Shows rates over many orders of size.', checked: S.view.scale === 'log', fn: () => { S.view.scale = 'log'; syncPanes(); saveState(); } }]);
  bindPop($('#loopBtn'), $('#loopPop')); bindPop($('#speedBtn'), $('#speedPop'));
  document.addEventListener('keydown', e => { if (e.key === 'Escape') v3Close(); });
  const rl = $('#recList'); if (rl) new MutationObserver(() => $$('.clip', rl).forEach(r => { const p = r.querySelector('.cp .num'), sp = r.querySelector('canvas.sp'); if (p && sp) sp.title = 'Busiest moment: ' + p.textContent; })).observe(rl, { childList: true });
  setInterval(noiseTick, 100); setInterval(v3Mirror, 250); refreshNoise(); v3Mirror();
}
