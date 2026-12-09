function renderSettings() {
  const sp = $('#spanel'), s = S.settings; sp.innerHTML = '';
  if (SET_TAB === 'filters') SET_TAB = 'advanced';
  const tabs = [['sensor', 'Camera'], ['noise', 'Noise'], ['presets', 'Setups'], ['capture', 'Recording'], ['layout', 'Display'], ['advanced', 'Advanced']];
  sp.append(h('div', { class: 'tabs', role: 'tablist' }, tabs.map(([k, t]) => h('button', { role: 'tab', 'aria-selected': k === SET_TAB, onclick: () => { SET_TAB = k; renderSettings(); } }, t))));
  if (SET_TAB === 'sensor' || SET_TAB === 'noise' || SET_TAB === 'advanced' || SET_TAB === 'presets') sp.append(pbarEl());
  const body = h('div', { class: 'body' }); sp.append(body);
  const sec = (title, right, ...kids) => h('div', { class: 'sec' }, h('header', null, h('h4', null, title), right ? h('span', { class: 'lab', id: right[0] }, right[1]) : null), ...kids);
  const openTab = tab => () => { SET_TAB = tab; renderSettings(); };
  const pointer = (label, sub, btn, fn) => h('div', { class: 'tg' }, h('span', { class: 'tl' }, label, sub ? h('small', null, sub) : null), h('button', { class: 'btn sm', onclick: fn }, btn));
  if (SET_TAB === 'sensor') {
    const b = s.bias, d0 = defaultSettings().bias, same = x => Object.keys(d0).every(k => (k === 'diff' && x ? 45 : d0[k]) === b[k]);
    body.append(sec('Sensitivity', ['sensStatus', S.dirty ? 'Applied ' + clockHMS(new Date()) : 'Applied'],
      segRow('Sensitivity', [['std', 'Standard'], ['far', 'Far away'], ['custom', 'Custom']], same(false) ? 'std' : same(true) ? 'far' : 'custom', v => { if (v === 'std') Object.assign(b, defaultSettings().bias); if (v === 'far') { Object.assign(b, defaultSettings().bias); b.diff = 45; } touch(); renderSettings(); }),
      pointer('Fine-tune', 'The six raw sensor values', 'Open Advanced', openTab('advanced'))));
    const r = s.roi;
    const roiIn = (k, lbl, max) => { const i = h('input', { type: 'text', 'aria-label': 'Window ' + lbl, value: r[k] }); i.addEventListener('change', () => { let v = clamp(Math.round(+i.value || 0), 0, max); if (k === 'w' || k === 'h') v = Math.max(1, v); r[k] = v; r.x = Math.min(r.x, SW - 1); r.y = Math.min(r.y, SH - 1); r.w = Math.min(r.w, SW - r.x); r.h = Math.min(r.h, SH - r.y); r.on = true; touch(); renderSettings(); }); return h('div', null, h('div', { class: 'lab', style: 'margin-bottom:4px' }, lbl), h('div', { class: 'inp' }, i, h('span', null, 'px'))); };
    body.append(sec('Part of the sensor', null,
      toggleRow('Use only part of the sensor', r.on ? r.w + '×' + r.h + ' at ' + r.x + ', ' + r.y + '. Events outside are never produced.' : 'Whole 320×320 sensor', r.on, v => { r.on = v; touch(); renderSettings(); }),
      r.on ? h('div', { style: 'display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:2px 0 10px' }, roiIn('x', 'X', 319), roiIn('y', 'Y', 319), roiIn('w', 'Width', 320), roiIn('h', 'Height', 320)) : null,
      h('div', { style: 'display:flex;gap:8px;margin:6px 0 10px' }, h('button', { class: 'btn sm', onclick: () => { needPicture(); setTool('roi'); toast('Draw the window', 'Drag on the picture.', 'acc'); } }, h('span', { html: ic('roi') }), 'Draw on picture'), r.on ? h('button', { class: 'btn sm ghost', onclick: () => { r.on = false; touch(); renderSettings(); } }, 'Clear') : null)));
    const e = s.erc;
    body.append(sec('Data rate limit', e.on ? ['ercDrops', 'dropped ' + fmtN(Cap.ercDrops)] : null,
      toggleRow('Limit the camera\'s data rate', 'The chip drops events above the limit before it sends them.', e.on, v => { e.on = v; touch(); renderSettings(); }),
      e.on ? numField({ label: 'Rate limit', sdk: 'sensor.erc_kev_s', min: 10, max: 200000, def: 10000, log: true, unit: 'k events/s', desc: "The most events per second the camera will send.", fmt: v => fmtN(v), round: v => Math.round(v), get: () => e.kev, set: v => { e.kev = v; touch(); } }) : null));
  }
  if (SET_TAB === 'noise') {
    body.append(sec('Noise in the picture', ['noiseNote', 'picture only, saved in this browser'], h('div', { class: 'noisectl' }))); fillNoise($('.noisectl', body));
    body.append(sec('Stuck pixels on the camera', null, toggleRow('Ignore known stuck pixels', 'The camera has a list of 6 stuck pixels. With this on it stops sending them, so recordings change too. This is not the Learn noise result above.', s.mask, v => { s.mask = v; touch(); })));
    const a = s.afk, t = s.stc;
    body.append(sec('Camera chip filters', null,
      pointer('Light flicker ' + (a.on ? 'on' : 'off') + ', sensor noise filter ' + (t.mode === 'off' ? 'off' : 'on'), 'They run inside the camera, so they also change what is recorded.', 'Open Advanced', openTab('advanced'))));
  }
  if (SET_TAB === 'advanced') {
    const b = s.bias;
    body.append(sec('Sensor values', ['sensStatus', S.dirty ? 'Applied ' + clockHMS(new Date()) : 'Applied'],
      numField({ label: 'ON contrast', desc: "How big a brightening must be to make an ON event. Lower fires more easily.", sdk: 'sensor.bias_diff_on', min: 24, max: 78, def: 25, unit: 'code', get: () => b.diff_on, set: v => { b.diff_on = v; touch(); } }),
      numField({ label: 'OFF contrast', desc: "How big a darkening must be to make an OFF event. Lower fires more easily.", sdk: 'sensor.bias_diff_off', min: 19, max: 127, def: 28, unit: 'code', get: () => b.diff_off, set: v => { b.diff_off = v; touch(); } }),
      numField({ label: 'Threshold', desc: "The common trigger level for both. Lower is more sensitive.", sdk: 'sensor.bias_diff', min: 41, max: 51, def: 51, unit: 'code', get: () => b.diff, set: v => { b.diff = v; touch(); } }),
      numField({ label: 'Low-pass cutoff', desc: "Ignores changes that flicker faster than this. Higher lets faster changes through.", sdk: 'sensor.bias_fo', min: 19, max: 50, def: 34, unit: 'code', get: () => b.fo, set: v => { b.fo = v; touch(); } }),
      numField({ label: 'High-pass cutoff', desc: "Ignores very slow changes. Higher ignores more.", sdk: 'sensor.bias_hpf', min: 0, max: 127, def: 40, unit: 'code', get: () => b.hpf, set: v => { b.hpf = v; touch(); } }),
      numField({ label: 'Refractory', desc: "How long a pixel rests after firing before it can fire again.", sdk: 'sensor.bias_refr', min: 0, max: 127, def: 10, unit: 'code', get: () => b.refr, set: v => { b.refr = v; touch(); } })));
    const a = s.afk;
    const afkErr = h('p', { class: 'hint', id: 'afkErr', style: 'color:var(--bad);margin:0 0 8px;min-height:16px' }, a.low > a.high ? 'Low is above high. Lower the low edge.' : '');
    const afkCheck = () => { const bad = a.low > a.high; afkErr.textContent = bad ? 'Low (' + a.low + ' Hz) is above high (' + a.high + ' Hz). Not applied.' : ''; return !bad; };
    body.append(sec('Light flicker', ['afkNote', 'Camera chip'],
      toggleRow('Remove light flicker', 'Filters out 100 Hz and 120 Hz mains lights', a.on, v => { a.on = v; touch(); }),
      numField({ label: 'Band, low', desc: "The lowest flicker frequency the filter looks at.", sdk: 'sensor.afk_low_hz', min: 50, max: 520, def: 50, unit: 'Hz', get: () => a.low, set: v => { const o = a.low; a.low = v; if (!afkCheck()) { a.low = o; return false; } touch(); } }),
      numField({ label: 'Band, high', desc: "The highest flicker frequency the filter looks at.", sdk: 'sensor.afk_high_hz', min: 50, max: 520, def: 520, unit: 'Hz', get: () => a.high, set: v => { const o = a.high; a.high = v; if (!afkCheck()) { a.high = o; return false; } touch(); } }),
      afkErr,
      numField({ label: 'Duty cycle', desc: "A fine setting of the flicker filter, in percent. The default is 50.", sdk: 'sensor.afk_duty_pct', min: 1, max: 100, def: 50, unit: '%', get: () => a.duty, set: v => { a.duty = v; touch(); } }),
      numField({ label: 'Start filter', desc: "How strong the repeating flicker must be before the filter starts removing it (0 to 7).", sdk: 'sensor.afk_start', min: 0, max: 7, def: 6, unit: 'step', get: () => a.start, set: v => { a.start = v; touch(); } }),
      numField({ label: 'Stop filter', desc: "How weak the flicker must get before the filter stops removing it (0 to 7).", sdk: 'sensor.afk_stop', min: 0, max: 7, def: 4, unit: 'step', get: () => a.stop, set: v => { a.stop = v; touch(); } }),
      toggleRow('Band-stop mode', 'On removes the flicker inside the band. Off keeps only the band.', a.bandstop, v => { a.bandstop = v; touch(); })));
    const t = s.stc;
    body.append(sec('Sensor noise filter (STC)', ['stcNote', 'Camera chip'],
      segRow('Mode', [['off', 'Off'], ['stc_cut_trail', 'Cut trail'], ['stc_keep_trail', 'Keep trail'], ['trail', 'Trail']], t.mode, v => { t.mode = v; touch(); }, "How the chip filter treats a burst of events at one pixel. Off keeps them all."),
      numField({ label: 'Burst window', desc: "The time span the chip filter looks at, to catch bursts of events at one pixel.", sdk: 'sensor.stc_ms', min: 1, max: 100, def: 10, unit: 'ms', get: () => t.ms, set: v => { t.ms = v; touch(); } })));
    const f = s.baf, kept = f.on ? (BAF_LEAK[f.support - 1] * 100) : 100;
    body.append(sec('Neighbour filter', ['bafKept', f.on ? 'keeps ' + kept.toFixed(1) + ' % of noise dots' : 'off'],
      toggleRow('Keep an event only if neighbours fire too', 'Runs in Studio. Recordings are not changed.', f.on, v => { f.on = v; touch(); renderSettings(); refreshNoise(); }),
      segRow('Neighbours', [['cross', 'Cross'], ['block', 'Block']], f.nb, v => { f.nb = v; touch(); }, "Cross counts the four pixels that touch. Block counts all eight around."),
      numField({ label: 'Neighbours needed', desc: "How many neighbouring events must have fired for an event to be kept.", sdk: 'pipeline.baf.min_support', min: 1, max: 8, def: 1, get: () => f.support, set: v => { f.support = v; touch(); setText('bafKept', 'keeps ' + (BAF_LEAK[v - 1] * 100).toFixed(1) + ' % of noise dots'); refreshNoise(); } }),
      segRow('Window', [['fixed', 'Fixed'], ['adaptive', 'Adaptive']], f.win, v => { f.win = v; touch(); }, "Fixed always looks back the same time. Adaptive follows how busy the scene is."),
      numField({ label: 'Time window', desc: "How far back the neighbour filter looks for neighbours.", sdk: 'pipeline.baf.dt_us', min: 1, max: 200, def: 50, unit: 'ms', get: () => f.dt, set: v => { f.dt = v; touch(); } }),
      numField({ label: 'History', desc: "How many recent events the neighbour filter remembers. More uses more memory.", sdk: 'pipeline.baf.history', min: 1, max: 16, def: 10, unit: 'slots', get: () => f.hist, set: v => { f.hist = v; touch(); } })));
  }
  if (SET_TAB === 'presets') {
    const nameIn = h('input', { type: 'text', 'aria-label': 'Setup name', placeholder: 'Setup name', value: '', style: 'width:100%;height:100%;border:0;background:transparent;color:var(--ink);font:500 13px var(--mono);padding:0 8px;text-align:left' });
    const list = h('div', { class: 'plist' }, presetNames().map(n => h('div', { class: 'pr' + (n === S.preset ? ' cur' : '') }, h('span', { class: 'nm' }, n + (n === S.preset && S.dirty ? ' *' : '')), h('span', { class: 'lab' }, BUILTIN_PRESETS[n] ? 'built in' : 'saved'),
      h('button', { class: 'btn sm', onclick: () => loadPreset(n) }, 'Load'),
      !BUILTIN_PRESETS[n] ? h('button', { class: 'ibtn', 'aria-label': 'Delete setup ' + n, html: ic('trash'), onclick: () => { const u = store.get('presets', {}); delete u[n]; store.set('presets', u); renderSettings(); } }) : null)));
    body.append(sec('Saved setups', ['pHash', 'fingerprint ' + hash16(tomlText())], h('p', { class: 'hint' }, 'Loaded: ' + S.preset + (S.dirty ? ', with changes not saved' : '')), list,
      h('div', { style: 'display:flex;gap:8px;margin-bottom:12px' }, h('div', { class: 'inp', style: 'flex:1;height:32px' }, nameIn), h('button', { class: 'btn', onclick: () => { const n = nameIn.value.trim(); if (!n) return toast('Name the setup first', '', 'warn'); const u = store.get('presets', {}); u[n] = JSON.parse(JSON.stringify(S.settings)); store.set('presets', u); S.preset = n; S.dirty = false; renderSettings(); toast('Setup saved', n, 'ok'); } }, 'Save current'))));
    body.append(sec('Setup file', null, h('details', { class: 'disc' }, h('summary', null, 'Show the file text'), h('pre', { class: 'codebox', id: 'tomlBox' }, tomlText())), h('div', { style: 'display:flex;gap:8px;margin-bottom:12px' }, h('button', { class: 'btn sm', html: ic('dl') + 'Download the file', onclick: () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([tomlText()], { type: 'text/plain' })); a.download = S.preset.toLowerCase() + '.toml'; document.body.append(a); a.click(); a.remove(); } }), h('span', { class: 'hint', style: 'margin:0;align-self:center' }, 'The same file the camera software reads.'))));
  }
  if (SET_TAB === 'capture') {
    const g = S.storage, T = S.trig;
    body.append(sec('Replay buffer', ['ringNow', 'holds ' + ringTxt()],
      numField({ label: 'Keep last', min: 5, max: 60, def: 30, unit: 's', get: () => g.ringSec, set: v => { g.ringSec = v; saveState(); } }),
      numField({ label: 'Memory limit', min: 16, max: 256, def: 256, log: true, unit: 'MB', fmt: v => fmtN(v), round: v => Math.round(v), get: () => g.ringMB, set: v => { g.ringMB = v; saveState(); } }),
      h('p', { class: 'hint' }, 'Always on. When the scene is busy the memory limit is reached first, and the buffer holds less time.')));
    body.append(sec('Disk space', null,
      numField({ label: 'Recordings limit', min: 5, max: 200, def: 40, unit: 'GB', get: () => g.capGB, set: v => { g.capGB = v; saveState(); renderClips(); } }),
      numField({ label: 'Keep free', min: 1, max: 20, def: 5, unit: 'GB', get: () => g.floorGB, set: v => { g.floorGB = v; saveState(); renderClips(); } }),
      h('p', { class: 'hint' }, 'The oldest recordings are deleted first. Recording is refused when free space is below this.')));
    body.append(sec('Motion recordings', null,
      numField({ label: 'Before motion', min: 0, max: 10, def: 3, unit: 's', get: () => g.pre, set: v => { g.pre = v; saveState(); } }),
      numField({ label: 'After motion', min: 1, max: 30, def: 5, unit: 's', get: () => g.post, set: v => { g.post = v; saveState(); } }),
      numField({ label: 'Pause between', min: 1, max: 60, def: 8, unit: 's', get: () => T.cool, set: v => { T.cool = v; } })));
    const calTxt = S.cal ? '1 px = ' + (S.cal.mpp * 1000).toFixed(2) + ' mm' : 'not calibrated';
    body.append(sec('Object speed', ['calState', calTxt],
      toggleRow('Show object speed', 'Only when the fit is confident. Metres per second need a calibration.', S.speedFxOn, v => { S.speedFxOn = v; }),
      numField({ label: 'Known length', min: 1, max: 500, def: 20, unit: 'cm', get: () => S.calLen, set: v => { S.calLen = v; saveState(); } }),
      h('div', { style: 'display:flex;gap:8px;margin:2px 0 8px;flex-wrap:wrap' },
        h('button', { class: 'btn sm', onclick: () => { needPicture(); setTool('cal'); toast('Draw a line over the known length', 'Drag from one end to the other.', 'acc'); } }, h('span', { html: ic('rule') }), 'Draw on picture'),
        S.cal ? h('button', { class: 'btn sm ghost', onclick: () => { S.cal = null; saveState(); syncPanes(); renderSettings(); toast('Calibration cleared', 'Object speed shows px/s only.', 'warn'); } }, 'Clear') : null),
      h('p', { class: 'hint' }, 'Put a ruler or a doorway of known length in the scene and draw a line over it. Studio turns pixels into metres from that line.')));
  }
  if (SET_TAB === 'layout') {
    const L = S.layout, row = (k, l, sub) => toggleRow(l, sub, L[k], v => { L[k] = v; saveState(); applyLayout(); });
    body.append(sec('Panels', ['layNote', 'saved in this browser'], row('insp', 'Details panel', 'Activity, what is lost, record on motion. Key I.'), row('tl', 'Timeline', 'Play controls and the activity graph'), row('labels', 'Menu labels', 'Names under the icons'), row('status', 'Status bar', 'Shortcuts, disk space, clock'), row('tags', 'Picture labels', 'View, zoom and size on the picture'), row('legend', 'Colour key', 'What the colours on the picture mean'), row('pixhud', 'Pixel details on hover', 'Position and last event under the pointer'),
      h('p', { class: 'hint', style: 'margin-top:6px' }, 'Drag the edge of the Details panel or of the timeline to resize it. Double-click an edge to reset.')));
    body.append(sec('Colours', null, h('div', { class: 'cpick' }, Object.keys(THEMES).map(k => h('button', { class: 'cp', 'aria-pressed': k === S.view.theme, onclick: () => { S.view.theme = k; syncPanes(); saveState(); renderSettings(); } }, h('span', { class: 'sw', style: 'background:' + THEMES[k].on }), h('span', { class: 'sw', style: 'background:' + THEMES[k].off }), h('span', null, THEMES[k].name), h('small', null, THEMES[k].note))))));
    body.append(sec('Appearance', null, segRow('Theme', [['dark', 'Dark'], ['light', 'Light']], S.ui, v => { S.ui = v; saveState(); applyLayout(); }),
      h('div', { style: 'margin:6px 0 12px;display:flex;gap:8px' }, h('button', { class: 'btn sm', onclick: () => { Object.assign(S.layout, { insp: false, tl: true, labels: true, status: false, pixhud: true, tags: false, legend: true, inspW: null, tlH: null }); S.ui = 'dark'; saveState(); applyLayout(); renderSettings(); toast('Layout reset', '', 'ok'); } }, 'Reset layout'))));
  }
}
