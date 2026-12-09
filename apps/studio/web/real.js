/* ===== real.js : the Studio server drives this page =====
   Loaded after the app script. Served by Studio (http or https), it replaces the simulated stream: display frames and
   Representations tiles from the server (8-bit planes, colour table applied here), meters, the replay buffer, recordings,
   snapshots, the motion trigger and the sensor controls. The page's view state V is the user's intent; the server's
   transport is the truth, and the two are reconciled every frame. Opened as a file, nothing here runs and the page stays
   the simulated demo. Parts the server cannot do yet keep the demo's behaviour and carry a SIM mark. */
'use strict';
const REAL = {
  on: location.protocol === 'http:' || location.protocol === 'https:',
  ws: null, connected: false, hello: null, m: null, live: false, frame: null, tiles: null, tinfo: null,
  cmdId: 1, pending: {}, luts: {}, off: null, q: Promise.resolve(), ep: 0, zip: false,
  sync: null, hold: {}, lastSeek: 0, acked: -1, painted: [], fps: 0, tilesShown: -1,
  sent: { render: '', views: '', sensor: '', stc: '', trig: '', ring: '', afk: '' }, dirtyAt: {},
  views: false, viewsPx: 0, listsRev: -1, listTimer: null, lostSeen: null, marked: false, ready: false, wantReplay: true,
  sensor: null, img: {}, sensorBase: null, sensorRev: null, sensorAsk: 0, nzKey: '', tinfoBy: {},
  sensorReq: 0, afkBase: null, genSeen: null, nzFail: '', loopEditAt: 0, trigBase: null,
  notificationDrops: 0, notificationSeen: 0,
  /* Display-only work: one decoder, plus the newest pending main frame and tile bundle. Camera/recording counts are
     owned by the server ledger. These totals survive reconnects and count messages, not camera events. */
  binary: { active: false, pending: { 1: null, 3: null }, lastKind: 3 },
  display: { received: 0, decoded: 0, drawn: 0, tilesDrawn: 0, coalesced: 0, unpainted: 0, obsolete: 0, disconnected: 0, failed: 0 },
  serverDisplayOmitted: 0, serverDisplaySeen: 0, serverTilesOmitted: 0, serverTilesSeen: 0,
  /* per settings group, the server's state as it will be once the writes in flight land */
  proj: { trig: null, sensor: null, afk: null },
  /* writes per setting group: the newest request number, and how many are still waiting for their answer */
  req: { sensor: 0, stc: 0, afk: 0, trig: 0 }, inflight: { sensor: 0, stc: 0, afk: 0, trig: 0 },
  /* a frame or tiles of a newer source than the transport this page has: held until that transport arrives */
  ahead: null, aheadTiles: null,
  BUSY: 'Studio is busy. Try again in a moment.',
  /* the calm page (the default) or the classic layout */
  calm: typeof v3Init === 'function',
  w(classic, calm) { return this.calm ? calm : classic; },

  camName(src) { return (src && src.sensor && src.sensor.name) || (src && src.name) || 'GenX320'; },
  camText(src) {
    const s = src && src.sensor, fmt = f => f === 'EVT21' ? 'EVT 2.1' : f === 'EVT3' ? 'EVT 3' : f, g = (src && src.geometry) || [320, 320];
    if (!s) return g[0] + ' × ' + g[1] + ' · EVT 2.1 · camera';
    return s.geometry[0] + ' × ' + s.geometry[1] + ' · ' + fmt(s.format) + ' · camera, shown ' + s.shown[0] + ' × ' + s.shown[1] + (s.bin > 1 ? ' (' + s.bin + '×' + s.bin + ' bins)' : '');
  },

  /* ---------- connection ---------- */
  start() {
    if (!this.on) return;
    this.install();
    this.connect();
  },
  connect() {
    let ws; try { ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/v1'); } catch (e) { setTimeout(() => this.connect(), 1000); return; }
    ws.binaryType = 'arraybuffer'; this.ws = ws;
    ws.onopen = () => {
      this.connected = true; this.lastMsgAt = performance.now(); this.zip = this.wantZip(); this.send({ t: 'caps', deflate: this.zip, tiles_ack: true });
      this.views = false; this.viewsPx = 0; this.syncViewsSub();
    };
    ws.onmessage = e => { this.lastMsgAt = performance.now(); this.onMsg(e.data); };
    ws.onclose = () => this.dropped();
    /* meters come 10 times a second: an open connection silent for 3 s is one the network stopped carrying (live, one
       lost segment's retries kept being lost while new connections worked); it is dropped and a new one opened */
    if (!this.watch) this.watch = setInterval(() => {
      const w = this.ws;
      if (w && w.readyState === 1 && performance.now() - (this.lastMsgAt || 0) > 3000) { w.onclose = w.onmessage = null; try { w.close(); } catch (e) { /* closing a dead socket */ } this.dropped(); }
      /* the server closes a connection that sends nothing for 10 minutes; a page in a hidden tab acknowledges no
         frame, so it says it is there every 30 s */
      else if (w && w.readyState === 1 && performance.now() - (this.lastSentAt || 0) > 30000) this.send({ t: 'ping', id: 0, c_us: Math.round(performance.now() * 1000) });
    }, 1000);
  },
  dropped() {
    this.ws = null; this.connected = false; this.sync = null; this.ep++;
    for (const k of [1, 3]) { if (this.binary.pending[k]) this.display.disconnected++; this.binary.pending[k] = null; }
    // the server may restart with new generations: nothing of the old connection is kept for painting
    this.m = null; this.frame = null; this.tiles = null; this.genSeen = null; this.tinfoBy = {}; this.ahead = this.aheadTiles = null;
    this.notificationSeen = 0; // the page's total survives; the next connection starts its own counter
    this.serverDisplaySeen = this.serverTilesSeen = 0;
    Object.values(this.pending).forEach(r => r({ ok: false, error: { message: 'The connection to Studio closed.' } })); this.pending = {};
    if (S.sys !== 'disconnected') setSys('disconnected');
    setTimeout(() => this.connect(), 1000);
  },
  /* Loopback may be a slow SSH tunnel. Negotiate compact pictures wherever decoding is supported. */
  wantZip() { return typeof DecompressionStream !== 'undefined' && (!QS.has('zip') || QS.get('zip') === '1'); },
  /* a timeline marker. The timelines show at most the replay buffer (60 s), so a marker more than ten minutes old is on
     none of them, and at most 200 are kept: a page left open for days with recurring losses (one every 100 ms at the
     worst) used to grow its list without end and scan all of it on every draw */
  addMarker(m) {
    const all = Cap.markers; all.push(m);
    const keep = m.t - 600000; let i = 0;
    while (i < all.length - 200 || (i < all.length && all[i].t < keep)) i++;
    if (i) all.splice(0, i);
  },
  send(o) { if (this.ws && this.ws.readyState === 1) { this.lastSentAt = performance.now(); this.ws.send(JSON.stringify(o)); } },
  cmd(op, args) {
    const id = this.cmdId++; this.send({ t: 'cmd', id, op, args: args || {} });
    return new Promise(res => { this.pending[id] = res; setTimeout(() => { if (this.pending[id]) { delete this.pending[id]; res({ ok: false, error: { message: 'Studio did not answer in 8 s.' } }); } }, 8000); });
  },
  inflate(u8) { return new Response(new Blob([u8]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer().then(b => new Uint8Array(b)); },
  onMsg(d) {
    if (typeof d !== 'string') { this.queueBinary(d); return; }
    let m; try { m = JSON.parse(d); } catch (e) { return; }
    if (m.t === 'meters') this.onMeters(m);
    else if (m.t === 'tiles_info') { this.tinfoBy[m.seq] = m.info; const ks = Object.keys(this.tinfoBy); if (ks.length > 16) delete this.tinfoBy[ks[0]]; }
    else if (m.t === 'reply') { const r = this.pending[m.id]; if (r) { delete this.pending[m.id]; r(m); } }
    else if (m.t === 'event') this.onEvent(m);
    else if (m.t === 'hello') this.onHello(m);
  },
  queueBinary(d) {
    if (!(d instanceof ArrayBuffer) || d.byteLength < 40) { this.display.failed++; return; }
    const kind = new DataView(d).getUint8(0); if (kind !== 1 && kind !== 3) return;
    this.display.received++;
    if (this.binary.pending[kind]) this.display.coalesced++;
    this.binary.pending[kind] = { d, ep: this.ep, at: performance.now() };
    if (!this.binary.active) this.q = this.drainBinary();
  },
  async drainBinary() {
    const b = this.binary; b.active = true;
    try {
      while (b.pending[1] || b.pending[3]) {
        /* Alternate when both kinds wait: a stream of main frames cannot starve Representations. */
        const other = b.lastKind === 1 ? 3 : 1, kind = b.pending[other] ? other : b.lastKind;
        const next = b.pending[kind]; b.pending[kind] = null; b.lastKind = kind;
        if (next.ep !== this.ep) { this.display.disconnected++; continue; }
        try { await this.onBin(next.d, next.ep, next.at); }
        catch (e) { this.display.failed++; console.error('frame', e); }
        finally { if (kind === 3 && next.ep === this.ep) this.send({ t: 'ack', seq: this.acked, tiles_seq: new DataView(next.d).getUint32(4, true) }); }
      }
    } finally { b.active = false; }
  },
  /* `ep` is the connection the message came on: work of a connection already dropped is discarded */
  async onBin(d, ep = this.ep) {
    if (ep !== this.ep) { this.display.disconnected++; return; }
    const dv = new DataView(d), kind = dv.getUint8(0), enc = dv.getUint8(3), seq = dv.getUint32(4, true), t = Number(dv.getBigInt64(8, true)), flags = dv.getUint8(36);
    const gen = dv.getUint8(37);
    if (kind === 1) {
      let plane = new Uint8Array(d, 40); if (enc === 1) { plane = await this.inflate(plane); if (ep !== this.ep) { this.display.disconnected++; return; } }
      this.display.decoded++;
      // a frame of a source the server has left is dropped; one of a source whose transport has not arrived waits for it
      const f = { mode: dv.getUint8(2), seq, t, w: dv.getUint16(32, true), h: dv.getUint16(34, true), flags, gen, plane, at: performance.now() }, rel = this.genRel(gen);
      if (rel > 0) { if (this.ahead && S.screen !== 'views') this.display.unpainted++; this.ahead = f; return; }
      if (rel < 0) { this.display.obsolete++; return; }
      this.acceptFrame(f);
      if (this.st() && this.st().mode === 'live') this.offAdd(sceneNow() - t / 1000);
    } else if (kind === 3) {
      const n = dv.getUint8(2), tiles = {}, jobs = []; let o = 40;
      if (n > 8) throw new RangeError('Too many display tiles');
      for (let k = 0; k < n; k++) {
        const id = dv.getUint8(o), mode = dv.getUint8(o + 1), en = dv.getUint8(o + 2), w = dv.getUint16(o + 4, true), hh = dv.getUint16(o + 6, true), len = dv.getUint32(o + 8, true);
        const payload = new Uint8Array(d, o + 12, len); o += 12 + len;
        jobs.push((async () => {
          const p = en === 1 ? await this.inflate(payload) : payload;
          tiles[id] = { mode, w, h: hh, plane: p };
        })());
      }
      /* One bundle is in flight. Its at most eight planes inflate together, avoiding eight serial async hand-offs. */
      const results = await Promise.allSettled(jobs);
      const failure = results.find(r => r.status === 'rejected'); if (failure) throw failure.reason;
      if (ep !== this.ep) { this.display.disconnected++; return; }
      // the metadata of this very bundle (sent before it, by sequence), never a later tick's
      const info = this.tinfoBy[seq] || null; for (const k in this.tinfoBy) if (+k <= seq) delete this.tinfoBy[k];
      const T = { seq, t, tiles, info, gen }, rel = this.genRel(gen);
      this.display.decoded++;
      if (rel > 0) { if (this.aheadTiles && S.screen === 'views') this.display.unpainted++; this.aheadTiles = T; return; }
      if (rel < 0) { this.display.obsolete++; return; }
      if (this.tiles && !this.tiles.drawn && S.screen === 'views') this.display.unpainted++;
      this.tiles = T;
    }
  },
  acceptFrame(f) {
    if (this.frame && !this.frame.blank && !this.frame.drawn && S.screen !== 'views') this.display.unpainted++;
    this.frame = f;
  },
  /* scene time (the page's ms clock) minus sensor time of the live picture */
  offAdd(x) { if (this.off === null || Math.abs(x - this.off) > 400) this.off = x; else this.off += (x - this.off) * 0.05; },
  st() { return this.m ? this.m.transport : this.hello ? this.hello.transport : null; },
  /* the source generation (header byte 37) against the transport's: 0 the same, 1 newer (its transport has not arrived
     yet), -1 older (a source the server has left); the server changes it with every source */
  genRel(g, tr = this.st()) { if (!tr || tr.gen == null || g == null) return 0; const d = (g - (tr.gen & 255)) & 255; return d === 0 ? 0 : d < 128 ? 1 : -1; },
  /* painted only when it is the very source the transport names */
  genOk(g) { return this.genRel(g) === 0; },
  /* a new source: what was drawn for the old one goes (the picture is drawn blank, the tiles cleared, their metadata
     dropped); a frame that came ahead of this transport is taken now */
  srcChanged(tr) {
    if (!tr || tr.gen == null || tr.gen === this.genSeen) return; const first = this.genSeen == null; this.genSeen = tr.gen;
    // against the transport that names the new source (the hello or meters being read now)
    const rel = g => this.genRel(g, tr);
    if (this.frame && rel(this.frame.gen) !== 0) { const was = this.frame; this.frame = first ? null : { mode: was.mode, seq: -1, t: was.t, w: was.w, h: was.h, flags: 0, gen: tr.gen & 255, plane: new Uint8Array(was.plane.length), at: 0, blank: true }; }
    if (this.tiles && rel(this.tiles.gen) !== 0) { this.tiles = null; this.tilesShown = -1; this.clearTiles(); }
    if (this.ahead) { if (rel(this.ahead.gen) === 0) this.acceptFrame(this.ahead); if (rel(this.ahead.gen) <= 0) this.ahead = null; }
    if (this.aheadTiles) { if (rel(this.aheadTiles.gen) === 0) { this.tiles = this.aheadTiles; this.tilesShown = -1; } if (rel(this.aheadTiles.gen) <= 0) this.aheadTiles = null; }
    this.tinfoBy = {};
  },
  clearTiles() { for (const k in (VW.tiles || {})) (VW.tiles[k].cv || []).forEach(c => c.getContext('2d').clearRect(0, 0, c.width, c.height)); },
  /* files use their own API mode; both files and archives use the page's replay controls */
  viewMode(tr) { return tr && tr.mode === 'file' ? 'clip' : tr && tr.mode; },
  sameClip(tr) { return !!(tr && this.viewMode(tr) === 'clip' && tr.clip && V.clip && tr.clip.id === V.clip.id); },
  /* the fading trail is off for windows of 5 ms or less unless the viewer turns it on */
  fadeOn() { return S.view.fade == null ? clamp(S.view.W, 1, 1000) > 5 : !!S.view.fade; },
  /* the corner shows the measured round trip of a picture and the pictures painted per second, and the fade toggle */
  hud() {
    if (typeof document === 'undefined') return;
    let el = document.getElementById('lagHud');
    if (!el) {
      el = document.createElement('div'); el.id = 'lagHud';
      el.style.cssText = 'position:fixed;bottom:8px;left:12px;z-index:79;padding:3px 8px;background:var(--panel);border:1px solid var(--line);color:var(--ink2);font:11.5px/1.4 var(--mono)';
      const t = document.createElement('span'); t.id = 'lagHudT';
      const l = document.createElement('label'); l.style.marginLeft = '10px'; l.title = 'Older events fade out over one picture period instead of going dark';
      const c = document.createElement('input'); c.type = 'checkbox'; c.id = 'fadeTrail'; c.onchange = () => { S.view.fade = c.checked; this.syncRender(); };
      l.append(c, ' fade trail'); el.append(t, l); document.body.append(el);
    }
    const dt = this.displayTransport || {}, c = document.getElementById('fadeTrail');
    if (c) c.checked = this.fadeOn();
    setText('lagHudT', 'round trip ' + (Number.isFinite(dt.ack_ms) && dt.ack_ms > 0 ? Math.round(dt.ack_ms) + ' ms' : '-') + ' \u00b7 ' + this.fps + ' pictures/s');
  },
  observeNotifications(m) {
    if (m.display_transport) this.displayTransport = m.display_transport;
    this.hud();
    const tilesOmitted = m.display_tiles_omitted;
    if (Number.isSafeInteger(tilesOmitted) && tilesOmitted >= 0) {
      this.serverTilesOmitted += tilesOmitted >= this.serverTilesSeen ? tilesOmitted - this.serverTilesSeen : tilesOmitted;
      this.serverTilesSeen = tilesOmitted;
    }
    const omitted = m.display_frames_omitted;
    if (Number.isSafeInteger(omitted) && omitted >= 0) {
      this.serverDisplayOmitted += omitted >= this.serverDisplaySeen ? omitted - this.serverDisplaySeen : omitted;
      this.serverDisplaySeen = omitted;
    }
    const n = m.event_notifications_dropped;
    if (!Number.isSafeInteger(n) || n < 0) return;
    this.notificationDrops += n >= this.notificationSeen ? n - this.notificationSeen : n;
    this.notificationSeen = n;
    this.streamNotice();
  },
  shrinkText() {
    const tr = this.st(), factor = tr && tr.shrink_factor;
    if (!tr || this.viewMode(tr) !== 'clip' || !(factor > 1)) return '';
    return 'Shown shrunk by ' + factor + '×';
  },
  streamNotice() {
    const notice = $('#streamNotice'); if (!notice) return;
    const lines = [this.shrinkText()];
    if (this.displayTransport?.paced) lines.push('Display adapted to this connection: newest pictures, fewer frames');
    if (this.displayTransport?.compact) lines.push('Compact display images');
    if (this.serverDisplayOmitted) lines.push(fmtN(this.serverDisplayOmitted) + ' display frames skipped by Studio before sending');
    if (this.serverTilesOmitted) lines.push(fmtN(this.serverTilesOmitted) + ' view bundles skipped by Studio before sending');
    if (this.display.coalesced) lines.push(fmtN(this.display.coalesced) + ' display messages replaced in this browser before decoding');
    if (this.display.unpainted) lines.push(fmtN(this.display.unpainted) + ' decoded pictures replaced before drawing');
    if (this.serverDisplayOmitted || this.serverTilesOmitted || this.display.coalesced || this.display.unpainted) lines.push('Camera and recording event counts are separate');
    if (this.notificationDrops) lines.push(fmtN(this.notificationDrops) + ' Studio notifications missed on a slow connection. Camera event counts are shown separately.');
    setText(notice, lines.filter(Boolean).join('. ')); notice.hidden = !notice.textContent;
  },
  ledgerChip(state) {
    const chip = $('#lgChip'), gap = this.notificationDrops > 0;
    chip.className = 'stat' + (state === 'lossy' || gap || (state !== 'clean' && state !== 'waiting') ? ' warn' : state === 'clean' ? ' ok' : '');
    chip.lastChild.textContent = state === 'lossy' ? 'Loss recorded' : gap ? 'Notifications missed' : state === 'waiting' ? 'Waiting for data' : state === 'clean' ? this.w('Clean', 'Nothing lost') : 'Counts uncertain';
  },
  ledgerTitle() {
    const m = this.m, tr = m && m.transport, replay = V.mode === 'clip';
    if (this.notificationDrops) return fmtN(this.notificationDrops) + ' Studio notifications were missed on a slow connection. Camera event counts are shown separately. Click for the counts.';
    const L = replay && V.clip && (V.clip.kind !== 'file' || m && m.live) ? (V.clip.meta && V.clip.meta.ledger) || {} : m && m.ledger || {};
    if (L.state === 'waiting' || !m) return 'Waiting for the camera or file to deliver data. Click for the counts.';
    if (L.state === 'lossy') return (L.summary || 'Loss is recorded in the counts.') + ' Click for the counts.';
    if (L.state !== 'clean') return (L.summary || 'The loss counts are not confirmed yet.') + ' Click for the counts.';
    if (replay || !this.live || tr && tr.mode === 'file') return 'The file loss counts come from its SDK ledger. Click for the counts.';
    return (L.summary || 'The SDK acquisition ledger has no confirmed summary yet.') + ' Click for the counts.';
  },

  onHello(m) {
    const first = !this.hello; this.hello = m; this.live = !!m.live;
    this.observeNotifications(m);
    if (S.sys === 'disconnected') setSys('normal');
    const b1 = Math.floor(sceneNow() / BINMS), hs = m.history, n = hs.ev_s.length;
    for (let j = 0; j < n; j++) { const i = Cap.ensure(b1 - (n - j)); Cap.tot[i] = hs.ev_s[j] / 10; Cap.on[i] = hs.on_s[j] / 10; Cap.roi[i] = Cap.tot[i]; }
    this.lastBin = b1 - 1; this.sync = null; this.hold = {};
    this.srcChanged(m.transport);
    this.sensorRev = m.sensor_rev; this.adoptSensor(m.sensor);
    if (m.noise) { this.sent.afk = ''; this.adoptAfk(m.noise.afk, true); }
    if (first) {
      Cap.markers.length = 0; S.speedFxOn = false; M.obj = null;
      this.adoptTrigger(m.trigger); this.adoptViews(m.views);
      if (m.ring) { S.storage.ringSec = Math.round(m.ring.seconds); S.storage.ringMB = Math.round(m.ring.max_mb); }
      this.sent.ring = S.storage.ringSec + '|' + S.storage.ringMB;
      this.markSim(); this.loadLists();
      if (!this.live) { const tg = $('#trigToggle'); if (tg) tg.title = REAL.w('The motion trigger watches the live camera.', 'Recording on motion watches the live camera.'); }
    }
    for (const k of ['render', 'views']) this.sent[k] = '';
    this.syncRender(); this.syncViews();
  },
  adoptTrigger(c) {
    if (!c) return; const T = S.trig;
    T.on = !!c.enabled; T.thr = c.thr_kev_s * 1000; T.cool = Math.round(c.cooldown_s); S.storage.pre = Math.round(c.pre_s); S.storage.post = Math.round(c.post_s);
    T.area = c.area ? { x: Math.round(c.area[0] * SW), y: Math.round(c.area[1] * SH), w: Math.round((c.area[2] - c.area[0]) * SW), h: Math.round((c.area[3] - c.area[1]) * SH) } : null;
    this.sent.trig = this.trigKey(); this.trigBase = this.trigArgs(); this.proj.trig = null; syncPanes();
  },
  /* another page's trigger change is taken while this page has no edit unsent or waiting for its answer */
  followTrigger(c) {
    if (!c || !this.live || this.inflight.trig || this.dirtyAt.trig || this.trigKey() !== this.sent.trig) return;
    const T = S.trig, a = c.area, k = JSON.stringify([Math.round(c.thr_kev_s * 1000), Math.round(c.cooldown_s), Math.round(c.pre_s), Math.round(c.post_s), a ? [Math.round(a[0] * SW), Math.round(a[1] * SH), Math.round((a[2] - a[0]) * SW), Math.round((a[3] - a[1]) * SH)] : null]);
    if (k !== this.sent.trig || !!c.enabled !== !!T.on) this.adoptTrigger(c);
  },
  trigArgs() { const T = S.trig, a = T.area; return { thr_kev_s: Math.max(1, T.thr / 1000), cooldown_s: T.cool, pre_s: S.storage.pre, post_s: S.storage.post, area: a ? [a.x / SW, a.y / SH, (a.x + a.w) / SW, (a.y + a.h) / SH] : null }; },
  /* the driver's current values are adopted at every connection and whenever the server's sensor state changes (another
     page, a camera restart), so opening the page never writes the sensor and a page never sends back stale values */
  adoptSensor(s) {
    this.sensor = s; if (!s || !this.live) return;
    const st = S.settings, was = JSON.stringify([st.bias, st.erc, st.stc]), ctl = n => (s.controls || []).find(c => c.name === n), set = (n, f) => { const c = ctl(n); if (c && c.value != null) f(c.value); };
    set('bias_diff_on', v => st.bias.diff_on = v); set('bias_diff_off', v => st.bias.diff_off = v); set('bias_diff', v => st.bias.diff = v);
    set('bias_fo', v => st.bias.fo = v); set('bias_hpf', v => st.bias.hpf = v); set('bias_refr', v => st.bias.refr = v);
    set('erc_enable', v => st.erc.on = !!v); set('erc_rate', v => st.erc.kev = Math.max(10, Math.round(v / 1000)));
    st.stc.mode = s.stc; st.stc.ms = s.stc_ms;
    this.sensorBase = this.sensorWant(); this.proj.sensor = null; this.sent.sensor = JSON.stringify(this.sensorBase); this.sent.stc = this.stcKey();
    delete this.dirtyAt.sensor; delete this.dirtyAt.stc;
    if (S.screen === 'settings' && JSON.stringify([st.bias, st.erc, st.stc]) !== was) renderSettings();
  },
  /* a changed fingerprint means the sensor state moved on the server: fetch it, unless this page is mid-edit */
  syncSensorRev(rev) {
    if (!this.live || rev == null) return;
    // controls the camera start could not read (a late driver) are asked for again every 5 s; the server looks again
    const missing = !this.sensor || !(this.sensor.controls || []).length, none = !!this.sensor && this.sensor.status === 'unsupported', now = performance.now();
    if (rev === this.sensorRev && !(missing && !none && now - this.sensorAsk > 5000)) return;
    if (this.sensorEditing() || now - this.sensorAsk < (missing ? 5000 : 1000)) return;
    this.sensorAsk = now; const ask = ++this.sensorReq;
    // the reply is adopted only when it is the newest asked and nothing was edited or sent meanwhile
    fetch('/api/v1/sensor', { cache: 'no-store' }).then(r => r.ok ? r.json() : null).then(j => { if (j && ask === this.sensorReq && !this.sensorEditing()) { this.sensorRev = rev; this.adoptSensor(j); } }).catch(() => {});
  },
  stcKey() { const t = S.settings.stc; return t.mode + '|' + t.ms; },
  /* an edit this page has not sent yet, or a write still waiting for its answer, in any sensor field */
  sensorEditing() {
    return this.inflight.sensor > 0 || this.inflight.stc > 0 || !!this.dirtyAt.sensor || !!this.dirtyAt.stc || this.stcKey() !== this.sent.stc || JSON.stringify(this.sensorWant()) !== this.sent.sensor;
  },
  afkArgs() { const a = S.settings.afk; return { on: !!a.on, low_hz: a.low, high_hz: a.high, duty_pct: a.duty, start: a.start, stop: a.stop, band_stop: !!a.bandstop }; },
  adoptAfk(f, force) {
    if (!f || !this.live) return;
    if (!force && (this.inflight.afk > 0 || this.dirtyAt.afk || JSON.stringify(this.afkArgs()) !== this.sent.afk)) return;
    const a = S.settings.afk, was = this.sent.afk;
    Object.assign(a, { on: !!f.on, low: f.low_hz, high: f.high_hz, duty: f.duty_pct, start: f.start, stop: f.stop, bandstop: !!f.band_stop });
    this.afkBase = this.afkArgs(); this.proj.afk = null; this.sent.afk = JSON.stringify(this.afkBase);
    if (this.sent.afk !== was && S.screen === 'settings' && !force) renderSettings();
  },
  adoptViews(v) {
    if (!v) return; const W = S.views;
    W.motion = v.motion_events; W.surface = v.decay_tau_us / 1000; W.count = v.count_window_us / 1000; W.rhythm = v.rhythm_window_us / 1000;
    W.spacetime = v.spacetime_depth_us / 1000; W.voxel = v.voxel_window_us / 1000; W.split = v.split_window_us / 1000;
    if (VW.built) { VW.syncVals(); VW.legends(); }
  },

  onMeters(m) {
    this.m = m; const tr = m.transport, live = m.live, b = Math.floor(sceneNow() / BINMS);
    this.observeNotifications(m);
    this.srcChanged(tr);
    if (m.noise) {
      this.adoptAfk(m.noise.afk);
      // a sensor write that failed is said once, whatever the page shows
      const ns = m.noise.sensor || {}, dead = ns.state === 'not_responding', k = live && (ns.state === 'failed' || dead) ? ns.state + '|' + ns.rev + '|' + ns.cam : '';
      if (k && k !== this.nzFail) toast(dead ? 'Sensor not responding' : 'Sensor mask not written', dead ? 'Studio is restarting the camera. What the sensor holds is not known until it is written again.' : (ns.message || 'The sensor did not take the mask.') + ' What the sensor holds is not known; Studio tries again.', 'bad');
      this.nzFail = k;
    }
    // the driver's controls are found after the camera starts, and other pages change them: follow the server's state
    this.syncSensorRev(m.sensor_rev);
    if (this.lastBin == null || b - this.lastBin > 600) this.lastBin = b - 1;
    const ev = live ? m.stats.ev_s : tr.ev_s, on = live ? m.stats.on_s : tr.on_s;
    for (let k = this.lastBin + 1; k <= b; k++) { const i = Cap.ensure(k); Cap.tot[i] = ev / 10; Cap.on[i] = on / 10; Cap.roi[i] = Cap.tot[i]; }
    this.lastBin = b;
    if (live && m.stats.t_display_us && tr.mode !== 'live') this.offAdd(sceneNow() - m.stats.t_display_us / 1000);
    const st = m.source.state, bad = live && (st === 'camera_missing' || st === 'camera_lost' || st === 'error');
    if (bad && S.sys !== 'nocamera') setSys('nocamera');
    else if (!bad && (S.sys === 'nocamera' || S.sys === 'disconnected')) setSys('normal');
    const sto = m.storage || {}, low = sto.free_bytes != null && sto.floor_bytes != null && sto.free_bytes < sto.floor_bytes;
    if (low && S.sys === 'normal') setSys('diskfull'); else if (!low && S.sys === 'diskfull') setSys('normal');
    if (m.lists_rev !== this.listsRev) { this.listsRev = m.lists_rev; clearTimeout(this.listTimer); this.listTimer = setTimeout(() => this.loadLists(), 250); }
    /* losses: a marker on the timeline where the count went up */
    const L = m.ledger, lost = (L.lost_frames || 0) + (L.coverage_gaps || 0) + (L.source_lost || 0) + (L.starved || 0) + (L.oversize || 0) + (L.rec_unwritten || 0);
    if (this.lostSeen !== null && lost > this.lostSeen) this.addMarker({ t: sceneNow(), kind: 'loss', n: lost - this.lostSeen, dur: 12 });
    this.lostSeen = lost; S.led.lost = live ? lost : L.events_lost || 0; S.led.frames = L.lost_frames || 0;
    const rec = (m.rec || []).find(r => r.kind === 'manual');
    if (!!rec !== S.rec.on) { S.rec = rec ? { on: true, t0: sceneNow() - rec.elapsed_ms, wall: Date.now() - rec.elapsed_ms, bytes: rec.bytes, id: rec.clip_id } : { on: false, t0: 0, wall: 0, bytes: 0 }; this.recUI(!!rec); }
    else if (rec) S.rec.bytes = rec.bytes;
    if (m.trigger) { const tg = m.trigger; S.trig.state = tg.state === 'recording' ? 'triggered' : tg.state; S.trig.rate = tg.rate_ev_s; S.trig.bg = tg.background_ev_s; this.followTrigger(tg.cfg); }
    if (!this.ready && this.hello) { this.ready = true; document.body.dataset.real = '1'; }
  },
  onEvent(e) {
    this.observeNotifications(e);
    // Disk metadata failures arrive as clip_meta; the server does not emit the old disk_error code.
    const T = { clip_saved: REAL.w('Clip saved', 'Recording saved'), motion_start: 'Motion detected', motion_end: 'Motion ended', motion_skipped: REAL.w('Motion not recorded', 'Motion recording skipped'), record_cancelled: 'Nothing saved',
      clip_meta: 'Recording metadata not saved', slow_connection: 'Studio notifications missed', back_to_live: 'Back at live', rotation: 'Disk kept under its limit', file_error: 'Cannot open', noise_learned: 'Noise learned' };
    if (e.code === 'record_start') return;
    if (e.code === 'motion_start') this.addMarker({ t: sceneNow(), kind: 'trig' });
    const kind = e.level === 'error' ? 'bad' : e.level === 'warn' ? 'warn' : e.code === 'clip_saved' ? 'ok' : 'acc', id = e.ref && e.ref.clip;
    const act = e.code === 'clip_saved' && id ? { label: 'Open', fn: () => this.openId(id) } : null;
    toast(T[e.code] || 'Studio', e.message, kind, act, { motion: e.code.startsWith('motion') });
    if (e.code === 'clip_saved' || e.code === 'rotation') this.loadLists();
  },

  /* ---------- lists ---------- */
  clipFrom(m) {
    const ev = (m.rate && m.rate.ev_s) || [], trace = Float32Array.from(ev.length ? ev : [0]);
    let peak = m.peak_ev_s || 0; for (const v of trace) if (v > peak) peak = v;
    const kind = m.kind === 'motion' ? 'auto' : m.kind;
    return { id: m.id, kind, name: m.name, wall: m.wall_ms || Date.parse(m.created_utc) || Date.now(), t0: 0, t0_us: m.t0_us || 0, dur: Math.max(1, (m.dur_us || 0) / 1000), trace,
      binMs: m.rate ? m.rate.bin_us / 1000 : 100, peak: Math.max(1, peak), peakT: (m.peak_at_us || 0) / 1000, events: m.events || 0, size: m.bytes || 0,
      thumb: '/api/v1/clips/' + m.id + '/thumb.png', snapId: m.snap_id || null, gaps: null, real: true, meta: m, status: m.status };
  },
  snapFrom(sd) {
    const r = sd.render || {}, mode = r.mode === 'time_surface' ? 'surface' : r.mode === 'polarity' ? (r.polarity === 'on' ? 'on' : r.polarity === 'off' ? 'off' : 'polarity') : (r.mode || 'views');
    return { id: sd.id, name: sd.name || sd.id, wall: Date.parse(sd.time_utc) || Date.now(), url: '/api/v1/snapshots/' + sd.id + '.png', auto: sd.kind === 'motion', events: sd.events_in_frame || 0, rate: sd.rate_ev_s || 0,
      tSim: 0, mode, theme: r.theme, W: (r.window_us || 0) / 1000, tau: (r.decay_tau_us || 0) / 1000, preset: '', trigger: null, clipId: sd.clip_id || null, real: true, side: sd };
  },
  loadLists() {
    // Clip lists are cached on the server. Retry a transient busy reply for compatibility with older servers.
    const again = () => { clearTimeout(this.listTimer); this.listTimer = setTimeout(() => this.loadLists(), 1000); };
    fetch('/api/v1/clips', { cache: 'no-store' }).then(r => r.status === 409 ? (again(), null) : r.json()).then(j => {
      if (!j || !j.clips) return;
      S.clips = j.clips.filter(c => c.status !== 'recording').map(c => this.clipFrom(c));
      if (V.clip && V.clip.real) { const c = S.clips.find(x => x.id === V.clip.id); if (c) Object.assign(V.clip, { trace: c.trace, peak: c.peak, peakT: c.peakT, events: c.events, snapId: c.snapId, meta: c.meta }); }
      renderClips(); updateCounts();
    }).catch(() => { });
    // the newest page of snapshots; older ones come a page at a time
    fetch('/api/v1/snapshots?limit=200', { cache: 'no-store' }).then(r => r.json()).then(j => { S.snaps = j.snapshots.map(s => this.snapFrom(s)); this.snapNext = j.next || null; renderSnaps(); updateCounts(); }).catch(() => { });
  },
  moreSnaps() {
    if (!this.snapNext || this.snapLoading) return;
    this.snapLoading = true;
    fetch('/api/v1/snapshots?limit=200&before=' + encodeURIComponent(this.snapNext), { cache: 'no-store' }).then(r => r.ok ? r.json() : Promise.reject(r.status)).then(j => {
      const have = new Set(S.snaps.map(s => s.id));
      S.snaps.push(...j.snapshots.filter(s => !have.has(s.id)).map(s => this.snapFrom(s)));
      this.snapNext = j.next || null; renderSnaps(); updateCounts();
    }).catch(() => toast('Cannot load older snapshots', 'Try again in a moment.', 'warn')).finally(() => { this.snapLoading = false; });
  },
  openId(id) { const c = clipById(id); if (c) { closeModal(); openClip(c); } else { this.loadLists(); setTimeout(() => { const c2 = clipById(id); if (c2) openClip(c2); }, 600); } },
  clipFor(meta) {
    const c = S.clips.find(c => c.id === meta.id) || this.clipFrom(meta);
    // The active player's SDK counts are newer than the library's cached metadata.
    if (meta.kind === 'file' && meta.ledger) c.meta = { ...c.meta, ledger: meta.ledger };
    return c;
  },
  kindLabel(k) { return k === 'auto' ? this.w('Motion trigger', 'Motion recording') : k === 'last' ? this.w('Instant replay', 'Replay buffer') : k === 'file' ? 'File' : this.w('Manual record', 'Manual recording'); },

  /* ---------- transport: V (intent) and the server (truth) ---------- */
  toUs(vt) { if (V.mode === 'clip') { const tr = this.st(); return Math.round((this.sameClip(tr) ? tr.t0_us : (V.clip.t0_us || 0)) + vt * 1000); } return Math.round((vt - (this.off || 0)) * 1000); },
  fromUs(t) { if (V.mode === 'clip') { const tr = this.st(); return (t - (this.sameClip(tr) ? tr.t0_us : (V.clip.t0_us || 0))) / 1000; } return t / 1000 + (this.off || 0); },
  snapV() { return { mode: V.mode, clipId: V.mode === 'clip' && V.clip ? V.clip.id : null, t: V.t, playing: V.playing, speed: V.speed, loopKey: V.loop + '|' + V.A + '|' + V.B }; },
  held(k) { return (this.hold[k] || 0) > performance.now(); },
  pushV() {
    if (!this.connected || !this.hello) return;
    const now = performance.now(); let s = this.sync;
    if (!s) { this.sync = this.snapV(); return; }
    const clipId = V.mode === 'clip' && V.clip ? V.clip.id : null;
    if (!this.live && V.mode !== 'clip' && s.mode === 'clip') { V.mode = 'clip'; V.clip = clipById(s.clipId) || V.clip; syncTransport(); return; }
    if (V.mode !== s.mode || clipId !== s.clipId) {
      if (V.mode === 'clip' && clipId) this.cmd('player.open', { id: clipId }).then(r => { if (!r.ok) { toast('Cannot open the recording', r.error.message, 'bad'); this.hold.mode = 0; } });
      else if (V.mode === 'live') this.cmd(this.live ? 'live.back' : 'player.close');
      else if (V.mode === 'ring') this.cmd('live.replay', { behind_ms: Math.max(0, liveNow() - V.t), speed: V.speed, play: V.playing });
      this.sync = this.snapV(); this.hold.mode = now + 2000; this.hold.t = now + 600; this.hold.play = now + 2000; this.hold.speed = now + 2000; this.hold.loop = now + 2000;
      return;
    }
    if (V.mode === 'live') return;
    /* on the replay buffer a step or scrub moves from the sensor time last adopted: the page clock's offset drifts while
       paused, so converting the new page time back would miss a 10 ms step by a millisecond or two */
    if (V.t !== s.t && now - this.lastSeek > 33) {
      const tu = V.mode === 'ring' && s.tUs != null ? Math.round(s.tUs + (V.t - s.t) * 1000) : this.toUs(V.t);
      this.cmd('player.seek', { t_us: tu }); this.lastSeek = now; s.t = V.t; s.tUs = tu; this.hold.t = now + 350;
    }
    else if (V.t !== s.t) this.hold.t = now + 350;
    if (V.playing !== s.playing) { this.cmd(V.playing ? 'player.play' : 'player.pause'); s.playing = V.playing; this.hold.play = now + 1200; }
    if (V.speed !== s.speed) { this.cmd('player.speed', { x: V.speed }).then(r => { if (!r.ok) toast('Speed not changed', r.error.message, 'warn'); }); s.speed = V.speed; this.hold.speed = now + 1200; }
    const lk = V.loop + '|' + V.A + '|' + V.B;
    if (lk !== s.loopKey) {
      s.loopKey = lk; this.hold.loop = now + 1500; this.loopEditAt = now; const ok = V.A != null && V.B != null && V.B > V.A;
      this.cmd('player.loop', ok ? { on: !!V.loop, a_us: this.toUs(V.A), b_us: this.toUs(V.B) } : { on: false });
    }
  },
  pullV() {
    const tr = this.st(), s = this.sync; if (!tr || !s) return;
    const mode = this.viewMode(tr);
    if (!this.held('mode')) {
      const want = mode === 'clip' && tr.clip ? tr.clip.id : null;
      if (mode !== V.mode || (mode === 'clip' && (!V.clip || V.clip.id !== want))) {
        if (mode === 'live') { V.mode = 'live'; V.playing = true; V.A = V.B = null; V.loop = false; setSpeed(1); }
        else if (mode === 'ring') { V.mode = 'ring'; }
        else if (mode === 'clip' && tr.clip) {
          V.mode = 'clip'; V.clip = this.clipFor(tr.clip); V.A = V.B = null; V.loop = false;
          if (this.wantReplay && S.screen !== 'views') { this.wantReplay = false; go('replay'); }
        }
        syncTransport(); Object.assign(s, this.snapV());
      }
    }
    if (V.mode !== mode || V.mode === 'live') return;
    // while the server still plays the clip this page left, nothing of it is adopted (origin, time, loop, speed)
    if (V.mode === 'clip' && !this.sameClip(tr)) return;
    if (V.mode === 'clip' && tr.mode === 'file' && tr.clip.ledger) V.clip.meta = { ...V.clip.meta, ledger: tr.clip.ledger };
    if (V.mode === 'clip') { V.clip.dur = Math.max(1, (tr.t1_us - tr.t0_us) / 1000); V.clip.t0_us = tr.t0_us; }
    if (!this.held('play') && tr.playing !== V.playing) { V.playing = tr.playing; s.playing = V.playing; syncTransport(); }
    if (!this.held('speed') && Math.abs(tr.speed - V.speed) > 1e-6) { setSpeed(tr.speed); s.speed = V.speed; }
    if (!this.held('t')) {
      // a recent frame gives the smoothest time, but only one drawn for this source (its owner generation, header byte 37)
      const f = this.frame, t = f && performance.now() - f.at < 250 && tr.gen != null && f.gen === (tr.gen & 255) && f.t >= tr.t0_us && f.t <= tr.t1_us ? f.t : tr.t_us;
      V.t = this.fromUs(t); s.t = V.t; s.tUs = t;
    }
    if (!this.held('loop')) {
      // the server's loop is the truth: a loop it plays is shown, a loop it does not play is shown off
      // endpoints and the switch are adopted on their own; a half-made selection (A without B) stays while this page
      // is making it (an endpoint set in the last 15 s), and is cleared like any other once it is stale
      const ab = tr.loop_ab, same = (x, y) => (x == null && y == null) || (x != null && y != null && Math.abs(x - y) < 0.5);
      const A = ab ? this.fromUs(ab[0]) : null, B = ab ? this.fromUs(ab[1]) : null, on = !!(tr.looping && ab);
      const half = !ab && (V.A == null) !== (V.B == null) && performance.now() - this.loopEditAt < 15000;
      if (!half && (V.loop !== on || !same(V.A, A) || !same(V.B, B))) { V.loop = on; V.A = A; V.B = B; s.loopKey = V.loop + '|' + V.A + '|' + V.B; syncTransport(); }
    }
  },

  /* ---------- painting ---------- */
  lut(th, mode) {
    const o = new Uint32Array(256), bg = hexRGB(th.bg), on = hexRGB(th.on), off = hexRGB(th.off), heat = th.heat.map(hexRGB), n = heat.length - 1;
    const mix = (a, b, f, d) => a.map((x, i) => Math.floor((x * (d - f) + b[i] * f + (d >> 1)) / d));
    const hc = m => { const pos = Math.floor((m - 1) * n * 127 / 126), i = Math.floor(pos / 127), f = pos % 127; return i >= n ? heat[n] : mix(heat[i], heat[i + 1], f, 127); };
    const bsum = bg[0] + bg[1] + bg[2], ink = bsum > 480 ? [0x14, 0x14, 0x16] : [0xEC, 0xEC, 0xEC];
    for (let b = 0; b < 256; b++) {
      const m = b & 127; let c;
      if (mode === 5) c = b === 0 ? bg : b <= 32 ? mix(bg, ink, 3 * (b - 1), 310) : b >= 129 ? hc(b - 128) : bg;
      else if (!m) c = bg; else if (mode === 2) c = hc(m); else c = mix(bg, (b >> 7) ? on : off, m, 127);
      o[b] = packRGB(c[0], c[1], c[2]);
    }
    return o;
  },
  lutFor(mode) { const k = S.view.theme + '|' + mode; return this.luts[k] || (this.luts[k] = this.lut(THEMES[S.view.theme], mode)); },
  imgFor(key, w, h) { let b = this.img[key]; if (!b || b.w !== w || b.h !== h) { const cv = document.createElement('canvas'); cv.width = w; cv.height = h; const x = cv.getContext('2d'), im = x.createImageData(w, h); b = this.img[key] = { w, h, cv, x, im, u: new Uint32Array(im.data.buffer) }; } return b; },
  /* a Bresenham line into a Uint32 picture; under = only over the background (the guides behind the events) */
  line(out, n, x0, y0, x1, y1, col, under, bg) {
    x0 = Math.round(x0); y0 = Math.round(y0); x1 = Math.round(x1); y1 = Math.round(y1);
    const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1; let err = dx + dy;
    for (let k = 0; k < 4 * n; k++) { if (x0 >= 0 && y0 >= 0 && x0 < n && y0 < n) { const i = y0 * n + x0; if (!under || out[i] === bg) out[i] = col; } if (x0 === x1 && y0 === y1) break; const e2 = 2 * err; if (e2 >= dy) { err += dy; x0 += sx; } if (e2 <= dx) { err += dx; y0 += sy; } }
  },
  guides(out, n, pal) {
    const G = stGeo(n), sq = a => [G.Fx + G.D * a, G.Fy - G.D * a, G.s * (1 - (1 - G.k) * a)], g = pal.guide, bg = pal.bg;
    const box = (q, under) => { const [x, y, d] = q; this.line(out, n, x, y, x + d, y, g, under, bg); this.line(out, n, x + d, y, x + d, y + d, g, under, bg); this.line(out, n, x + d, y + d, x, y + d, g, under, bg); this.line(out, n, x, y + d, x, y, g, under, bg); };
    const F = sq(0), B = sq(1); box(B, true);
    [[0, 0], [1, 0], [1, 1], [0, 1]].forEach(([u, v]) => this.line(out, n, F[0] + u * F[2], F[1] + v * F[2], B[0] + u * B[2], B[1] + v * B[2], g, true, bg));
    box(F, false);
  },
  paint(pane) {
    const f = this.frame; if (!f || !this.genOk(f.gen)) return;
    const o = orientOf(pane), key = S.view.theme + '|' + f.mode + '|' + pane.iso + '|' + o.fx + o.fy + o.rot + '|' + pane.surround;
    if (pane._rseq === f.seq && pane._rkey === key) return;
    const L = this.lutFor(f.mode), p = f.plane, pal = pane.pal;
    if (f.mode === 6) {
      const n = f.w, b = this.imgFor('st', n, n); for (let i = 0; i < n * n; i++) b.u[i] = L[p[i]];
      this.guides(b.u, n, pal); b.x.putImageData(b.im, 0, 0); pane.xsrc = b.cv; pane.xS = n;
    } else if (f.mode === 7) {
      const bw = f.w, bh = f.h >> 2, n = 2 * SW + VOX_GUT, X = this.imgFor('vxo', n, n);
      X.x.fillStyle = pane.surround; X.x.fillRect(0, 0, n, n); X.x.imageSmoothingEnabled = false;
      for (let bn = 0; bn < VOX_B; bn++) { const b = this.imgFor('vx' + bn, bw, bh); for (let i = 0; i < bw * bh; i++) b.u[i] = L[p[bn * bw * bh + i]]; b.x.putImageData(b.im, 0, 0); drawOriented(X.x, b.cv, (bn & 1) * (SW + VOX_GUT), (bn >> 1) * (SW + VOX_GUT), SW, SW, o); }
      pane.xsrc = X.cv; pane.xS = n;
    } else if (f.w === SW && f.h === SH) {
      const i32 = pane.i32; for (let i = 0; i < NPIX; i++) i32[i] = L[p[i]];
      pane.sctx.putImageData(pane.img, 0, 0);
    }
    pane.T = f.t / 1000; pane.cmax = S.view.mode === 'count' ? Math.round(clamp(S.view.W / 5, 2, 64)) : pane.cmax;
    if (pane._rseq !== f.seq && pane === paneA) { const now = performance.now(); this.painted.push(now); while (this.painted.length && now - this.painted[0] > 1000) this.painted.shift(); this.fps = this.painted.length; }
    pane._rseq = f.seq; pane._rkey = key;
  },
  paintTiles() {
    const T = this.tiles; if (!T || !this.genOk(T.gen) || !VW.built || !VW.sz) return;
    VW.made = (VW.made || 0) + (T.seq !== this.tilesSeen ? 1 : 0); this.tilesSeen = T.seq;
    const o = orientOf(paneA), key = T.seq + '|' + S.view.theme + '|' + o.fx + o.fy + o.rot + '|' + VW.sz.dev; if (key === this.tilesShown) return; this.tilesShown = key;
    const pal = makePal(S.view.theme), dev = VW.sz.dev, dpr = VW.sz.dpr, where = { 0: ['motion', 0], 1: ['surface', 0], 2: ['count', 0], 3: ['rhythm', 0], 4: ['spacetime', 0], 5: ['voxel', 0], 6: ['split', 0], 7: ['split', 1] };
    VW.orient(o);
    for (const id in T.tiles) {
      const w = where[id]; if (!w) continue; const tl = VW.tiles[w[0]]; if (!tl) continue;
      const cv = tl.cv[w[1]], c = cv.getContext('2d'), P = T.tiles[id], L = this.lutFor(P.mode), p = P.plane;
      if (P.mode === 6) {
        const n = P.w, b = this.imgFor('t_st', n, n); for (let i = 0; i < n * n; i++) b.u[i] = L[p[i]]; this.guides(b.u, n, pal); b.x.putImageData(b.im, 0, 0);
        if (cv.width !== dev) cv.width = cv.height = dev;
        c.imageSmoothingEnabled = false; c.drawImage(b.cv, 0, 0, dev, dev);
        if (dev >= 190) {
          const G = stGeo(n), k = dev / n; c.font = '500 ' + Math.round(11 * dpr) + 'px ' + VW.cols.mono; c.fillStyle = pal.light ? 'rgba(24,24,26,.8)' : 'rgba(236,236,236,.72)'; c.textBaseline = 'alphabetic';
          c.textAlign = 'left'; c.fillText('now', G.Fx * k, (G.Fy + G.s) * k + 12 * dpr);
          c.textAlign = 'right'; c.fillText('−' + fmtMs(S.views.spacetime), (G.Fx + G.D) * k - 5 * dpr, (G.Fy - G.D) * k + 4 * dpr);
        }
      } else if (P.mode === 7) {
        const bw = P.w, bh = P.h >> 2, gp = Math.round(4 * dpr), sl = (dev - gp) / 2;
        if (cv.width !== dev) cv.width = cv.height = dev;
        c.fillStyle = VW.cols.panel; c.fillRect(0, 0, dev, dev); c.imageSmoothingEnabled = false;
        for (let bn = 0; bn < VOX_B; bn++) { const b = this.imgFor('t_vx' + bn, bw, bh); for (let i = 0; i < bw * bh; i++) b.u[i] = L[p[bn * bw * bh + i]]; b.x.putImageData(b.im, 0, 0); drawOriented(c, b.cv, (bn & 1) * (sl + gp), (bn >> 1) * (sl + gp), sl, sl, o); }
      } else {
        if (cv.width !== P.w || cv.height !== P.h) { cv.width = P.w; cv.height = P.h; }
        const b = this.imgFor('t' + id, P.w, P.h); for (let i = 0; i < P.w * P.h; i++) b.u[i] = L[p[i]]; c.putImageData(b.im, 0, 0);
      }
    }
    VW.drawn = (VW.drawn || 0) + 1;
    const I = T.info || {}; VW.info = {
      motion: { spanMs: I.motion_span_ms || 0 }, rhythm: I.rhythm ? { hz: I.rhythm.peak_hz } : null, st: I.spacetime ? { step: I.spacetime.step } : null,
      cmax: I.count_max, on: I.on_events, off: I.off_events,
    };
    if (!T.drawn) { T.drawn = true; this.display.tilesDrawn++; }
  },
  pixelInfo(x, y) { const f = this.frame; if (!f || f.w !== SW || x >= f.w || y >= f.h) return { x, y, real: true, b: 0, mode: 0 }; return { x, y, real: true, b: f.plane[y * f.w + x], mode: f.mode }; },
  hudHtml(info, th) {
    const b = info.b, m = b & 127, pol = b >> 7, col = pol ? th.on : th.off; let v;
    if (info.mode === 5) v = b >= 129 ? 'steady beat' : b ? 'recent event' : 'no event';
    else if (!m) v = 'no event in view';
    else if (info.mode === 1) { const age = S.view.tau * Math.log(127 / Math.max(1, m)); /* inverse of the server's 127 exp(-age / tau) */ v = `<span style="color:${col}">${pol ? 'ON' : 'OFF'}</span>, about ${age < 10 ? age.toFixed(1) : Math.round(age)} ms ago`; }
    else if (info.mode === 2) v = 'about ' + Math.max(1, Math.round(m * clamp(S.view.W / 5, 2, 64) / 127)) + ' events in window';
    else v = `<span style="color:${col}">${pol ? 'ON' : 'OFF'}</span>` + (info.mode === 0 ? (m === 127 ? ', within ' + fmtMs(S.view.W) : ', fading') : '');
    return `<dt>Pixel</dt><dd>${info.x}, ${info.y}</dd><dt>Last event</dt><dd>${v}</dd><dt>Byte</dt><dd>${b}</dd>`;
  },

  /* ---------- settings the server keeps ---------- */
  renderArgs() {
    const vm = S.view.mode, mm = { polarity: ['polarity', 'both'], surface: ['time_surface', 'both'], count: ['count', 'both'], on: ['polarity', 'on'], off: ['polarity', 'off'], motion: ['motion', 'both'], rhythm: ['rhythm', 'both'], spacetime: ['spacetime', 'both'], voxel: ['voxel', 'both'] }[vm] || ['polarity', 'both'];
    const W = clamp(S.view.W, 1, 1000), xp = S.view.xp, o = orientOf(paneA);
    return { mode: mm[0], polarity: mm[1], window_us: Math.round(W * 1000), decay_tau_us: Math.round(clamp(S.view.tau, 1, 1000) * 1000), count_max: Math.round(clamp(W / 5, 2, 64)),
      motion_events: Math.round(clamp(xp.motion, 500, 200000)), rhythm_window_us: Math.round(clamp(xp.rhythm, 250, 4000) * 1000), spacetime_depth_us: Math.round(clamp(xp.spacetime, 20, 2000) * 1000),
      voxel_window_us: Math.round(clamp(xp.voxel, 4, 1000) * 1000), afterglow: this.fadeOn(), orient: { fx: o.fx, fy: o.fy, rot: o.rot } };
  },
  syncRender() { if (!this.hello || !this.connected) return; const a = this.renderArgs(), k = JSON.stringify(a); if (k === this.sent.render) return; this.sent.render = k; this.cmd('render.set', a).then(r => { if (!r.ok) { this.sent.render = ''; console.warn('render.set', r.error.message); } }); },
  syncViews() {
    if (!this.hello || !this.connected) return; const W = S.views;
    const a = { motion_events: W.motion, decay_tau_us: W.surface * 1000, count_window_us: W.count * 1000, rhythm_window_us: W.rhythm * 1000, spacetime_depth_us: W.spacetime * 1000, voxel_window_us: W.voxel * 1000, split_window_us: W.split * 1000 };
    const k = JSON.stringify(a); if (k === this.sent.views) return; this.sent.views = k; this.cmd('views.set', a);
  },
  syncViewsSub() {
    const on = this.connected && S.screen === 'views' && !document.hidden, px = VW.sz ? VW.sz.dev : 320;
    if (on === this.views && (!on || px === this.viewsPx)) return; this.views = on; this.viewsPx = px; this.cmd('views.subscribe', { on, px });
  },
  /* a value is sent once it has rested 250 ms, so a slider drag is one write */
  settle(k, val, fn) {
    if (val === this.sent[k]) { delete this.dirtyAt[k]; return; }
    const now = performance.now(), d = this.dirtyAt[k];
    if (!d || d.val !== val) { this.dirtyAt[k] = { val, at: now }; return; }
    if (now - d.at < 250) return;
    this.sent[k] = val; delete this.dirtyAt[k]; fn();
  },
  sensorWant() {
    const s = this.sensor, st = S.settings, b = st.bias, have = n => s && (s.controls || []).some(c => c.name === n), o = {};
    const put = (n, v) => { if (have(n)) o[n] = v; };
    put('bias_diff_on', b.diff_on); put('bias_diff_off', b.diff_off); put('bias_diff', b.diff); put('bias_fo', b.fo); put('bias_hpf', b.hpf); put('bias_refr', b.refr);
    put('erc_enable', st.erc.on ? 1 : 0); put('erc_rate', Math.round(st.erc.kev * 1000));
    return o;
  },
  trigKey() { const T = S.trig, a = T.area; return JSON.stringify([Math.round(T.thr), T.cool, S.storage.pre, S.storage.post, a ? [a.x, a.y, a.w, a.h] : null]); },
  syncSettings() {
    if (!this.hello || !this.connected) return;
    this.syncRender(); this.syncViews(); this.syncViewsSub();
    this.settle('ring', S.storage.ringSec + '|' + S.storage.ringMB, () => this.cmd('ring.set', { seconds: S.storage.ringSec, max_mb: S.storage.ringMB }));
    if (!this.live) return;
    this.settle('trig', this.trigKey(), () => {
      // only the fields this page changed: another page's change to the others stays
      // against the state the writes in flight leave, so an edit back to the confirmed value is still sent
      const want = this.trigArgs(), base = this.proj.trig || this.trigBase || {}, c = {};
      for (const k in want) if (JSON.stringify(want[k]) !== JSON.stringify(base[k])) c[k] = want[k];
      if (!Object.keys(c).length) return;
      this.proj.trig = Object.assign({}, base, c);
      const n = ++this.req.trig; this.inflight.trig++;
      this.cmd('trigger.set', c).then(r => {
        this.inflight.trig--;
        if (r.ok) this.trigBase = Object.assign({}, this.trigBase, c); else this.proj.trig = null;
        if (n !== this.req.trig) return;
        if (!r.ok) toast('Trigger setting refused', r.error.message, 'bad');
      });
    });
    this.settle('sensor', JSON.stringify(this.sensorWant()), () => {
      const want = this.sensorWant(), base = this.proj.sensor || this.sensorBase || {}, c = {};
      for (const k in want) if (want[k] !== base[k]) c[k] = want[k];
      if (!Object.keys(c).length) return;
      this.proj.sensor = Object.assign({}, base, c);
      const n = ++this.req.sensor; this.inflight.sensor++;
      this.cmd('sensor.set', { controls: c }).then(r => {
        this.inflight.sensor--;
        // every write that held moves the confirmed state, in the order the server answered
        if (r.ok) this.sensorBase = Object.assign({}, this.sensorBase, c); else this.proj.sensor = null;
        if (n !== this.req.sensor) return; /* a newer write of this group answers for both */
        if (r.ok) { this.sensor = r.result; setText('sensStatus', 'On the sensor ' + clockHMS(new Date())); }
        else { toast('Sensor setting not applied', r.error.message, 'bad'); this.sent.sensor = ''; }
      });
    });
    this.settle('afk', JSON.stringify(this.afkArgs()), () => {
      const a = this.afkArgs(); if (a.low_hz > a.high_hz) { this.sent.afk = ''; return; }
      const base = this.proj.afk || this.afkBase || {}, c = {}; for (const k in a) if (a[k] !== base[k]) c[k] = a[k];
      if (!Object.keys(c).length) return;
      this.proj.afk = Object.assign({}, base, c);
      const n = ++this.req.afk; this.inflight.afk++;
      this.cmd('sensor.set', { afk: c }).then(r => {
        this.inflight.afk--;
        if (r.ok) this.afkBase = Object.assign({}, this.afkBase, c); else this.proj.afk = null;
        if (n !== this.req.afk) return;
        if (!r.ok) { toast('Anti-flicker not applied', r.error.message, 'bad'); const n = this.nz(); if (n) this.adoptAfk(n.afk, true); return; }
        toast(a.on ? 'Anti-flicker on' : 'Anti-flicker off', a.on ? a.low_hz + ' to ' + a.high_hz + ' Hz ' + (a.band_stop ? 'removed' : 'kept') + ', on the sensor.' : 'The sensor passes every flicker again.', 'ok');
      });
    });
    const t = S.settings.stc;
    this.settle('stc', this.stcKey(), () => {
      const n = ++this.req.stc; this.inflight.stc++;
      this.cmd('sensor.set', { stc: t.mode, stc_ms: t.ms }).then(r => {
        this.inflight.stc--;
        if (n !== this.req.stc) return;
        if (r.ok) toast('Sensor filter applied', (t.mode === 'off' ? 'STC off' : t.mode.replace(/_/g, ' ') + ', ' + t.ms + ' ms') + '. Sensor reply: ' + (r.result.status || 'pending'), 'ok');
        else { toast('Sensor filter not applied', r.error.message, 'bad'); this.sensorRev = null; }
      });
    });
  },

  /* ---------- actions ---------- */
  recUI(on) { $('#recChip').hidden = !on; $('#btnRec').classList.toggle('on', on); setText('recLbl', on ? 'Stop' : 'Record'); },
  needLive(what) { if (this.live) return true; toast(what + ' needs the live camera', 'Studio is playing a file. Start it without a file name to use the camera.', 'warn'); return false; },
  snapshot() {
    if (isFrozen() && V.mode !== 'clip') return toast('No frame to save', 'The camera is not delivering pictures.', 'bad');
    if (S.screen === 'views' && VW.built) return this.sheetUpload();
    if (!this.frame) return toast('No frame to save', 'Studio has not sent a picture yet.', 'bad');
    const th = THEMES[S.view.theme]; flashView();
    this.cmd('snapshot', { seq: paneA._rseq, theme: { id: S.view.theme, bg: th.bg, on: th.on, off: th.off, heat: th.heat }, scale: 3 }).then(r => {
      if (!r.ok) return toast('Snapshot not saved', r.error.message, 'bad');
      const s = this.snapFrom(r.result); S.snaps = S.snaps.filter(x => x.id !== s.id); S.snaps.unshift(s); renderSnaps(); updateCounts(); fly(s.url);
      this.addMarker({ t: sceneNow(), kind: 'snap' });
      toast('Snapshot saved', s.name + '.png and .json' + (r.result.substituted ? ' (the newest frame)' : ''), 'ok', { label: 'Open', fn: () => openSnap(s.id) });
    });
  },
  sheetUpload() {
    const url = VW.sheet(), rect = $('#vwGrid').getBoundingClientRect(); flashView();
    const src = this.m ? this.m.source : {}, meta = { kind: 'manual', render: { mode: 'views', theme: S.view.theme, tiles: S.views }, source: { kind: src.kind, name: src.name }, drawn_from: V.mode, sensor_t_us: this.tiles ? this.tiles.t : null };
    fetch(url).then(r => r.blob()).then(b => fetch('/api/v1/snapshots', { method: 'POST', headers: { 'Content-Type': 'image/png', 'X-Studio-Meta': JSON.stringify(meta) }, body: b })).then(r => r.json()).then(j => {
      if (!j.ok) return toast('Sheet not saved', j.error.message, 'bad');
      const s = this.snapFrom(j.result); S.snaps.unshift(s); renderSnaps(); updateCounts(); fly(s.url, rect);
      toast('Sheet saved', s.name + '.png, all views', 'ok', { label: 'Open', fn: () => openSnap(s.id) });
    }).catch(e => toast('Sheet not saved', String(e), 'bad'));
  },
  confirm(title, text, verb, fn) {
    const body = h('div', { class: 'dlg', role: 'dialog', 'aria-label': title }, h('header', null, h('h3', null, title), h('span', { class: 'spacer' }), h('button', { class: 'ibtn', 'aria-label': 'Close', html: ic('x'), onclick: closeModal })),
      h('div', { class: 'dbody' }, h('p', { style: 'margin:0' }, text)),
      h('footer', null, h('button', { class: 'btn', onclick: closeModal }, 'Cancel'), h('button', { class: 'btn pri', 'data-confirm': '1', onclick: () => { closeModal(); fn(); } }, verb)));
    modal(body);
  },
  delSnap(s) {
    this.confirm('Delete snapshot', s.name + '.png and its sidecar are removed from the ' + (this.live ? 'camera computer' : 'server') + "'s disk. This cannot be undone.", 'Delete', () =>
      fetch('/api/v1/snapshots/' + s.id, { method: 'DELETE' }).then(r => {
        if (!r.ok && r.status !== 404) return toast('Not deleted', 'Studio refused: ' + r.status, 'bad');
        S.snaps = S.snaps.filter(x => x.id !== s.id); renderSnaps(); updateCounts(); toast('Snapshot deleted', s.name, 'warn');
      }));
  },
  delClip(c) {
    if (c.kind === 'file') return toast('Files stay on the disk', 'Studio lists RAW files but does not delete them.', 'warn');
    this.confirm(this.w('Delete clip', 'Delete recording'), c.name + ' (' + fmtBytes(c.size) + ', ' + fmtDur(c.dur) + ') is removed from the disk with its thumbnail. This cannot be undone.', 'Delete', () =>
      fetch('/api/v1/clips/' + c.id, { method: 'DELETE' }).then(r => r.ok ? null : r.json()).then(j => {
        if (j) return toast('Not deleted', (j.error && j.error.message) || 'Studio refused.', 'bad');
        S.clips = S.clips.filter(x => x.id !== c.id); selClips.delete(c.id); renderClips(); updateCounts();
        if (V.mode === 'clip' && V.clip && V.clip.id === c.id) go('recordings');
        toast(this.w('Clip deleted', 'Recording deleted'), c.name, 'warn');
      }));
  },
  download(url) { const a = document.createElement('a'); a.href = url; a.download = ''; document.body.append(a); a.click(); a.remove(); },
  exportMenu(anchor, c) {
    c = c || V.clip; if (!c) return;
    const items = [{ head: 'Export ' + c.name }];
    if (c.kind === 'file') items.push({ label: 'RAW file, as recorded', small: fmtBytes(c.size), fn: () => { this.download('/api/v1/clips/' + c.id + '/download'); toast('Downloading', c.name, 'ok'); } });
    else {
      const parts = (c.meta && c.meta.parts) || [];
      items.push({ label: this.w('SDK archive, lossless', 'Lossless archive'), small: fmtBytes(c.size) + (parts.length > 1 ? ', ' + parts.length + ' parts' : ''), fn: () => { parts.forEach((p, i) => setTimeout(() => this.download('/api/v1/clips/' + c.id + '/download?part=' + p.n), i * 600)); toast('Downloading', c.name + (parts.length > 1 ? ', ' + parts.length + ' parts' : '') + ', MCAP', 'ok'); } });
      items.push({ label: this.w('Metadata and ledger', 'Metadata and counts'), small: 'JSON', fn: () => this.download('/api/v1/clips/' + c.id + '/download?part=meta') });
      items.push({ label: 'Check the archive', small: 'read back, compare', fn: () => this.verify(c) });
    }
    items.push({ sep: true }, { head: 'Not in this version' });
    EX_FORMATS.filter(f => f.id === 'mp4' || f.id === 'gif' || f.id === 'png' || (f.id === 'raw' && c.kind !== 'file')).forEach(f => items.push({ label: f.name + ' (SIM)', small: f.ext, fn: () => exportDialog(c, f.id) }));
    menu(anchor, items);
  },
  verify(c) {
    toast('Checking the archive', 'Reading ' + c.name + ' back from the disk.', 'acc');
    this.cmd('clip.verify', { id: c.id }).then(r => {
      if (!r.ok) return toast('Check failed', r.error.message, 'bad');
      const v = r.result; toast(v.match ? this.w('Archive matches its ledger', 'Archive matches its counts') : 'Archive does NOT match', fmtN(v.read_back.events) + ' events, ' + fmtN(v.read_back.packets) + this.w(' packets, hash ', ' data chunks, fingerprint ') + v.read_back.hash + (v.match ? ', same as when recorded' : ', recorded ' + v.stored.hash), v.match ? 'ok' : 'bad');
    });
  },
  pickFile() {
    const i = h('input', { type: 'file', style: 'display:none' }); document.body.append(i);
    i.onchange = () => { const f = i.files[0]; i.remove(); if (f) this.upload(f); }; i.click();
  },
  upload(f) {
    toast('Sending the file', f.name + ', ' + fmtBytes(f.size) + ' to Studio', 'acc');
    fetch('/api/v1/imports?name=' + encodeURIComponent(f.name), { method: 'POST', body: f }).then(r => r.json()).then(j => {
      if (!j.ok) return toast('File not opened', j.error.message, 'bad');
      const c = this.clipFrom(j.clip); S.clips = S.clips.filter(x => x.id !== c.id); S.clips.push(c); renderClips(); updateCounts();
      toast('File added to Recordings', c.name + ', ' + fmtDur(c.dur), 'ok', { label: 'Open', fn: () => openClip(c) });
    }).catch(e => toast('File not sent', String(e), 'bad'));
  },

  /* ---------- marks on what is still simulated ---------- */
  simk(el, txt, why) { if (!el || el.querySelector(':scope > .simk')) return; const s = document.createElement('span'); s.className = 'simk'; s.textContent = txt || 'SIM'; s.title = why || 'Not real yet: this part is still the simulation.'; el.append(s); },
  markSim() {
    if (this.marked) return; this.marked = true;
    ['#revTop', '#revBtn'].forEach(q => { const e = $(q); if (e) e.hidden = true; });
    this.simk($('#btnCompare'), 'SIM', 'Comparing two pictures side by side is not in this version.');
    const lab = q => { const e = $(q); return e && e.closest('.m') && e.closest('.m').querySelector('.lab'); };
    this.simk(lab('#mObjV'), 'SIM', 'Object speed is not measured yet.');
    if (!this.live) {
      this.simk($('#cTrig header .lab'), 'camera only', this.w('The motion trigger watches the live camera.', 'Recording on motion watches the live camera.'));
      ['#btnSave', '#btnRec'].forEach(q => { const b = $(q); if (b) { b.disabled = true; b.title = 'Needs the live camera; Studio is playing a file.'; } });
    }
    const tA = $('#tagATr'); if (tA) tA.classList.remove('sim'); const vs = $('#vwSim'); if (vs) vs.classList.remove('sim');
  },
  markSettings() {
    const realLive = this.w(['Biases', 'Event rate control', 'STC and trail', 'Anti-flicker', 'Instant replay', 'Motion clips'], ['Sensitivity', 'Sensor values', 'Data rate limit', 'Sensor noise filter (STC)', 'Light flicker', 'Replay buffer', 'Motion recordings']),
      always = this.w(['Presets', 'Profile file', 'Panels', 'Appearance', 'Noise filter'], ['Saved setups', 'Setup file', 'Panels', 'Colours', 'Appearance', 'Noise in the picture', 'Muted pixels', 'Camera chip filters']);
    this.noiseSettings();
    $$('#spanel .sec > header h4').forEach(h4 => {
      const t = h4.firstChild ? h4.firstChild.textContent : h4.textContent;
      if (always.includes(t)) return;
      if (realLive.includes(t)) { if (!this.live) this.simk(h4, 'camera only', 'Needs the live camera; Studio is playing a file.'); return; }
      this.simk(h4, 'SIM', t === 'Storage' || t === 'Disk space' ? 'Studio keeps a fixed library cap (40 GB or half the disk) and free floor (5 GB or 10%) in this version.'
        : t === 'Neighbour filter' ? 'The NOISE menu sets this filter: Clean needs one neighbour, Max clean two, and the window follows the scene. These rows do not reach Studio in this version.'
        : 'Not real yet: this setting does not reach the camera.');
    });
    if (this.live && this.sensor && this.sensor.subdev) { const e = $('#sensStatus'); if (e && !this.dirtyAt.sensor) e.title = 'Driver controls on ' + this.sensor.subdev; }
    if (!this.live) { const e = $('#sensStatus'); if (e) setText(e, ''); } /* nothing is applied to a camera while a file plays */
  },

  /* ---------- the noise chain: what the picture hides, the muted pixels, Learn noise ---------- */
  nz() { return (this.m && this.m.noise) || (this.hello && this.hello.noise) || null; },
  /* after the page draws its settings: the Filters tab gets the real noise section, the ROI section a muted-pixel line */
  noiseSettings() {
    const n = this.nz(); if (!n) return;
    const old = $$('#spanel .sec').find(x => { const t = $('header h4', x); return t && t.firstChild && t.firstChild.textContent === 'Noise filter'; });
    if (old) {
      const sec = h('div', { class: 'sec', id: 'nzSec' },
        h('header', null, h('h4', null, 'Noise filter'), h('span', { class: 'lab', id: 'nzLine' }, '')),
        segRow('Picture', (n.modes || []).map(m => [m.id, m.label]), n.mode, v => this.cmd('noise.set', { mode: v }).then(r => { if (!r.ok) toast('Filter not changed', r.error.message, 'bad'); })),
        h('p', { class: 'hint', id: 'nzHint' }, ''),
        this.muteRow(n),
        h('div', { class: 'tg' }, h('span', { class: 'tl' }, 'Muted pixels', h('small', { id: 'nzMask' }, '')), h('span', { id: 'nzActs', style: 'display:flex;gap:6px;flex:none' })),
        h('div', { id: 'nzLearn', style: 'margin:6px 0 12px' }));
      old.replaceWith(sec);
    }
    const mrow = $$('#spanel .tg').find(x => { const t = $('.tl', x); return t && t.firstChild && t.firstChild.textContent === 'Mask hot pixels'; });
    if (mrow) mrow.replaceWith(h('div', { class: 'tg' }, h('span', { class: 'tl' }, 'Muted pixels', h('small', { id: 'nzRoi' }, this.maskTxt(n))),
      h('button', { class: 'btn sm', onclick: () => { SET_TAB = 'filters'; renderSettings(); } }, 'Noise filter')));
    this.nzKey = ''; this.noiseUI();
  },
  /* "Mute stuck pixels": the saved pixels off at the sensor or not; the only switch besides Learn noise, Undo and Forget
     that changes what the sensor sends and what recordings hold (the noise choice never does) */
  muteRow(n) {
    const row = toggleRow('Mute stuck pixels', this.live ? 'The sensor stops sending the muted pixels: recordings skip them and list them. Off: every pixel sends.' : 'A camera setting: a file has no sensor.', !!n.mute, v => {
      this.cmd('noise.mute', { on: v }).then(r => { if (!r.ok) toast('Not changed', r.error.message, 'bad'); this.nzKey = ''; this.noiseUI(); });
    });
    const b = $('.tgl', row); if (b) { b.id = 'nzMute'; if (!this.live) b.disabled = true; }
    return row;
  },
  /* the sensor's own state is said whatever is wanted: a failed or unconfirmed write is never hidden by the choice
     it was meant to apply (Forget, Cancel, Mute stuck pixels off) */
  maskTxt(n) {
    const mk = n.mask, ss = n.sensor || {}, st = this.live ? ss.state : 'none', held = ss.held && ss.held.mask, on = !!n.mute && !n.learn;
    const from = mk && (mk.info && mk.info.learned_utc ? 'learned ' + clockHMS(new Date(mk.info.learned_utc)) : mk.info && mk.info.imported_utc ? 'from the old viewer' : mk.file);
    const want = mk ? fmtN(mk.pixels) + ' pixels, ' + from : 'None';
    if (st === 'not_responding') return want + '. The sensor is not responding; Studio is restarting the camera, so what the sensor holds is not known.';
    if (st === 'failed') return want + '. The sensor write failed' + (ss.message ? ' (' + String(ss.message).replace(/\.$/, '') + ')' : '') + ', so what the sensor holds is not known. Studio tries again.';
    if (st === 'writing') return want + (on && mk ? ', being written to the sensor.' : ', every pixel being switched on at the sensor.');
    if (st === 'waiting') return want + (mk && on ? ', off at the sensor when the camera starts.' : '. The camera is not streaming.');
    if (!mk) return 'None. Learn noise finds the pixels that fire in a still scene.';
    if (st === 'none') return want + ', hidden in the picture by Clean and Max clean (a file has no sensor).';
    if (st === 'cleared') return want + (n.learn ? ', on at the sensor while Learn noise counts.' : ', not muted at the sensor (Mute stuck pixels is off): recordings hold every pixel.');
    // only a write the sensor confirmed is claimed
    if (st === 'applied') return fmtN(held ? held.pixels : mk.pixels) + ' pixels off at the sensor (' + from + '). Recordings skip them and list them.';
    return want + '. What the sensor holds is not confirmed yet.';
  },
  noiseUI() {
    const n = this.nz(); if (!n) return;
    const sec = $('#nzSec'), rm = $('#nzRoi'); if (rm) setText(rm, this.maskTxt(n));
    const an = $('#afkNote'), as = n.afk_state || {};
    if (an) { setText(an, !this.live ? 'camera only' : as.state === 'on' ? 'On, read back from the sensor' : as.state === 'off' ? 'Off' : as.state === 'failed' ? 'Not applied' : as.state === 'waiting' ? 'At the next camera start' : as.state === 'not_responding' ? 'Sensor not responding' : as.state === 'writing' ? 'Being written' : 'Mains lights'); an.title = as.message || ''; }
    if (!sec) return;
    const v = n.view || {}, L = n.learn, sh = v.hidden_share;
    setText('nzLine', n.mode === 'all' ? 'off' : sh != null && v.mode === n.mode ? 'hides ' + (sh * 100).toFixed(sh < 0.1 ? 1 : 0) + ' %' + (v.dt_ms ? ', window ' + v.dt_ms.toFixed(1) + ' ms' : '') : n.label);
    $$('.seg button', sec).forEach((b, i) => b.setAttribute('aria-pressed', String(!!n.modes[i] && n.modes[i].id === n.mode)));
    setText('nzHint', (n.mode === 'clean' ? 'Hides lone events in the picture: an event shows when a neighbour fired within the window, which follows the scene. Recordings keep them.'
      : n.mode === 'max' ? 'Needs two neighbours: the quietest picture, and faint motion fades too. Recordings keep what it hides.'
      : 'Every event the sensor sends, drawn in the picture. Picture only: the sensor and recordings stay as they are.')
      + (this.live && n.mute && n.mask ? ' Stuck pixels are muted at the sensor (the switch below): recordings skip them, and each recording lists them.' : ''));
    const mt = $('#nzMute'); if (mt) mt.setAttribute('aria-checked', String(!!n.mute));
    setText('nzMask', this.maskTxt(n));
    const src = this.m && this.m.source, streaming = this.live && src && src.state === 'streaming';
    const key = JSON.stringify([n.mode, n.mute, n.mask && n.mask.hash, n.undo, L && L.phase, L && Math.round(L.left_s), n.result && n.result.message, streaming, n.sensor && n.sensor.state]);
    if (key === this.nzKey) return; this.nzKey = key;
    const acts = $('#nzActs'), box = $('#nzLearn'); acts.innerHTML = ''; box.innerHTML = '';
    const op = (o, label) => this.cmd(o).then(r => { if (!r.ok) toast(label + ' not done', r.error.message, 'bad'); });
    if (!L && n.undo) acts.append(h('button', { class: 'btn sm', onclick: () => op('noise.undo', 'Undo') }, 'Undo'));
    if (!L && n.mask) acts.append(h('button', { class: 'btn sm ghost', onclick: () => op('noise.forget', 'Forget') }, 'Forget'));
    if (L) {
      const pct = Math.round((L.progress || 0) * 100), txt = L.phase === 'clearing' ? 'Switching the sensor mask off.' : L.phase === 'computing' ? 'Working out the noisy pixels.' : pct === 0 ? 'Starting in a moment.' : 'Counting, ' + Math.max(0, Math.ceil(L.left_s)) + ' s left.';
      box.append(h('p', { class: 'hint', style: 'color:var(--ink);font-weight:600' }, 'Keep the scene still for ' + L.seconds + ' s.'),
        h('div', { style: 'height:6px;background:var(--line);margin:0 0 6px' }, h('i', { style: 'display:block;height:100%;width:' + pct + '%;background:var(--acc,var(--ink))' })),
        h('div', { style: 'display:flex;gap:8px;align-items:center' }, h('span', { class: 'hint', style: 'margin:0;flex:1' }, txt), h('button', { class: 'btn sm', onclick: () => op('noise.cancel', 'Cancel') }, 'Cancel')));
      return;
    }
    if (n.result && n.result.message) box.append(h('p', { class: 'hint', style: n.result.ok ? 'color:var(--ink)' : 'color:var(--warn,var(--bad))' }, n.result.message));
    const b = h('button', { class: 'btn sm pri', onclick: () => { if (!this.needLive('Learn noise')) return; this.cmd('noise.learn').then(r => { if (!r.ok) toast('Learn noise did not start', r.error.message, 'bad'); }); } }, n.mask ? 'Learn again' : 'Learn noise');
    if (!streaming) { b.disabled = true; b.title = this.live ? 'Needs the camera streaming.' : 'Needs the live camera; Studio is playing a file.'; }
    box.append(h('div', { style: 'display:flex;gap:8px;align-items:center' }, b, h('span', { class: 'hint', style: 'margin:0' }, n.mask
      ? 'Adds the pixels above ' + n.learn_rate_ev_s + ' events/s in a still scene to the muted ones. Undo goes back one step; Forget clears them all.'
      : 'Pixels above ' + n.learn_rate_ev_s + ' events/s in a still scene are muted.')));
  },

  /* ---------- meters ---------- */
  meters(now) {
    const m = this.m, frozen = isFrozen() && V.mode !== 'clip', clip = V.mode === 'clip', tr = m && m.transport;
    $$('#cMeters .m').forEach(e => e.classList.toggle('off', frozen && e.id !== 'mDisk'));
    if (!m) return;
    const sto = m.storage || {}, free = sto.free_bytes != null ? sto.free_bytes / 1e9 : null, floor = sto.floor_bytes != null ? sto.floor_bytes / 1e9 : S.storage.floorGB;
    $('#mDisk').className = 'num' + (free == null ? '' : free < floor + 0.01 ? ' bad' : free < floor * 3 ? ' warn' : '');
    setText('mDisk', free == null ? 'n/a' : free.toFixed(1));
    const lossless = sto.lossless_ev_s, wr = sto.write && sto.write.write_bytes_s;
    setText('mDiskSub', 'GB' + (wr ? ', ' + (wr / 1e6).toFixed(0) + ' MB/s' : ''));
    const md = $('#mDisk').closest('.m'); if (md) md.title = (wr ? 'Measured sustained write rate of this disk: ' + (wr / 1e6).toFixed(1) + ' MB/s (' + (sto.write.probe_bytes / 1048576) + ' MiB synced test, ' + sto.write.measured_utc + ').' + (lossless ? ' Lossless recording holds up to about ' + fmtRateS(lossless) + ' sustained.' : '') : 'Write rate not measured yet.') + (floor ? ' Recording is refused under ' + floor.toFixed(1) + ' GB free.' : '');
    this.ledger(m, frozen, clip); updateChips(); if (S.screen === 'settings') this.noiseUI();
    const insp = $('#insp'); insp.classList.toggle('more', insp.scrollHeight - insp.clientHeight - insp.scrollTop > 6);
    if (frozen) {
      setText('rateBig', '—'); setText('rateUnit', this.w('ev/s', 'events/s')); ['valOn', 'valOff', 'mBw', 'mPeak', 'mFps', 'mFrames'].forEach(i => setText(i, '—')); setText('topRate', 'No data'); $('#rateB').hidden = true;
      $('#barOn').style.width = '0'; $('#barOff').style.width = '0'; setText('mPeakSub', 'no data'); setText('rateSrc', 'Offline');
    } else {
      const atHead = V.mode !== 'live', tot = atHead ? tr.ev_s : m.stats.ev_s, on = atHead ? tr.on_s : m.stats.on_s, off = Math.max(0, tot - on);
      M.rA = tot; const [big, unit] = fmtRate(tot); setText('rateBig', big); setText('rateUnit', unit); setText('topRate', big + ' ' + unit);
      const m1 = Math.max(tot, 1); $('#barOn').style.width = (on / m1 * 100).toFixed(1) + '%'; $('#barOff').style.width = (off / m1 * 100).toFixed(1) + '%';
      setText('valOn', fmtRateS(on)); setText('valOff', fmtRateS(off)); setText('rateSrc', clip ? 'Replay at playhead' : V.mode === 'ring' ? 'Replay buffer at playhead' : 'Live'); $('#rateB').hidden = true;
      const bw = (atHead ? tr.bw_mbps : m.stats.bw_mbps) / 8; setText('mBw', bw.toFixed(bw < 10 ? 2 : 1));
      const pk = clip && V.clip ? V.clip.peak : Cap.peak(now, 60), pr = fmtRate(pk); if (this.calm) { setText('mPeak', pr[0]); setText('mPeakSub', pr[1]); } else { setText('mPeak', pr[0] + ' ' + pr[1].replace('ev/s', '').trim()); setText('mPeakSub', 'ev/s'); }
      setText('mPeakLab', clip ? this.w('Peak, clip', 'Busiest, recording') : this.w('Peak, 60 s', 'Busiest, last minute'));
      setText('mFps', String(this.fps)); $('#mFps').className = 'num' + (this.fps < 50 && V.playing ? ' warn' : ''); setText('mFpsSub', this.w('fps, server ', 'frames/s, server ') + m.fps);
      setText('mFrames', clip ? '—' : fmtN(m.stats.packets)); const fs = $('#mFrames') && $('#mFrames').nextElementSibling; if (fs) setText(fs, this.w('packets', 'received'));
      const fl = $('#mFrames') && $('#mFrames').closest('.m') && $('#mFrames').closest('.m').querySelector('.lab'); if (fl) setText(fl, this.w('Received', 'Data chunks'));
    }
    const p = m.process || {}; setText('mCpu', p.cpu_pct_all == null ? 'n/a' : p.cpu_pct_all.toFixed(1)); const cs = $('#mCpu') && $('#mCpu').nextElementSibling; if (cs) setText(cs, '% of ' + p.cores + ' cores');
    setText('mMem', p.rss_mb == null ? 'n/a' : p.rss_mb.toFixed(1)); setText('mMemSub', 'MB, ' + (p.rss_trend || ''));
    setText('mObjV', '—'); setText('mObjSub', this.w('px/s, not measured', 'pixels/s, not measured')); $('#mObjCal').hidden = true; $('#mObj').style.visibility = 'visible';
  },
  ledger(m, frozen, clip) {
    const L = clip && V.clip && V.clip.kind === 'file' && m.live ? (V.clip.meta && V.clip.meta.ledger) || { state: 'waiting', summary: 'Waiting for file loss counts.' } : m.ledger, chip = $('#lgChip');
    this.streamNotice();
    const rg = m.ring || {}; RING.sec = this.live ? Math.max(1, rg.seconds || 0) : S.storage.ringSec; /* a file has no replay buffer: the button names the length it would keep */ RING.bytes = rg.bytes || 0; RING.capped = !!rg.max_bytes && rg.bytes > rg.max_bytes * 0.97;
    const rt = this.live ? ringTxt() : 'camera only', free = m.storage && m.storage.free_bytes != null ? (m.storage.free_bytes / 1e9).toFixed(1) + ' GB free' : 'n/a';
    setText('stDisk', 'Disk ' + free); setText('stRing', this.w('Ring ', 'Replay buffer ') + rt); setText('ringMB', fmtBytes(RING.bytes)); setText('ringSec', String(Math.round(RING.sec))); setText('ringNow', this.live ? this.w('ring now ', 'holds ') + rt : '');
    if (S.rec.on) { setText('recTime', fmtDur(sceneNow() - S.rec.t0).replace(/\.\d$/, '')); setText('recSize', fmtBytes(S.rec.bytes)); }
    if (clip && V.clip && V.clip.kind !== 'file') {
      const cl = (V.clip.meta && V.clip.meta.ledger) || {};
      this.ledgerChip(cl.state);
      setText('lgCap', fmtN(V.clip.events) + ' events in the ' + (V.clip.kind === 'file' ? 'file' : 'archive'));
      setText('lgRecv', cl.lost_seqs != null ? (this.calm && !cl.lost_seqs ? 'none' : fmtN(cl.lost_seqs) + this.w(' packets missing', ' data chunks missing')) : '—');
      setText('lgRec', cl.packets != null ? (this.calm ? (cl.dropped_packets ? fmtN(cl.dropped_packets) + ' data chunks not written' : 'all written') : fmtN(cl.packets) + ' packets written, ' + fmtN(cl.dropped_packets || 0) + ' dropped') : 'not an archive');
      const bad = (m.transport && m.transport.unreadable) || [];
      if (bad.length) { chip.className = 'stat warn'; chip.lastChild.textContent = 'Part unreadable'; }
      const nz = this.nz(), me = V.clip.meta || {}, sm = me.sensor, nch = (me.sensor_changes || []).length;
      setText('lgDisp', L.replay_line || (nz && nz.mode !== 'all' ? nz.label + ' on the picture only' : 'nothing hidden')); setText('lgErc', 'not reported'); $('#lgGap').hidden = true;
      const sens = !sm ? '' : sm.mask ? ' ' + fmtN(sm.mask.pixels) + ' muted pixels were off at the sensor; the metadata lists them.' : sm.mask_state === 'cleared' ? ' Every pixel was on at the sensor.' : sm.mask_state === 'unknown' || sm.mask_state === 'failed' || sm.mask_state === 'writing' ? ' The sensor mask during it is not confirmed.' : '';
      setText('lgNote', (bad.length ? 'Not readable: ' + bad.join(', ') + '. ' : '') + (cl.summary || '') + (cl.hash ? this.w(' Hash ', ' Fingerprint ') + cl.hash + '.' : '') + (cl.end === 'camera_lost' || me.end === 'camera_lost' ? ' Ended because the camera was lost.' : '') + sens + (nch ? ' The sensor settings changed ' + nch + (nch === 1 ? ' time' : ' times') + ' during it.' : ''));
      return;
    }
    this.ledgerChip(L.state);
    const file = !this.live || clip && V.clip && V.clip.kind === 'file' || m.transport && m.transport.mode === 'file';
    if (!file) {
      setText('lgCap', this.calm ? fmtN(m.stats.events_total) + ' received, ' + (L.source_lost ? fmtN(L.source_lost) + ' data chunks lost' : 'none lost') : fmtN(m.stats.events_total) + ' decoded, ' + fmtN(L.source_lost) + ' packets lost');
      const rv = $('#lgRecv'); if (rv) { setText(rv, this.calm && !L.lost_frames ? 'none' : fmtN(L.lost_frames) + (L.lost_frames === 1 ? ' frame' : ' frames') + ' missing'); rv.className = L.lost_frames ? 'warn' : ''; }
      setText('lgRec', !(m.rec || []).length ? 'not recording' : this.calm ? (L.rec_unwritten ? fmtN(L.rec_unwritten) + ' not written' : 'all written') : fmtN(L.rec_written) + ' written, ' + fmtN(L.rec_unwritten) + ' unwritten');
      setText('lgDisp', V.mode === 'ring' && L.replay_line ? L.replay_line : fmtN(L.filtered_display || 0) + ' hidden by the noise filter, ' + (this.calm ? (L.view_thinned_packets ? fmtN(L.view_thinned_packets) + ' data chunks thinned, recording unaffected' : 'nothing skipped') : fmtN(L.view_thinned_packets) + ' packets thinned'));
    } else {
      const n = L.events_lost || 0, bound = L.events_lost_hi == null || L.events_lost_hi > n;
      setText('lgCap', clip && V.clip ? fmtN(V.clip.events) + ' events in the file' : 'read from the file');
      setText('lgRecv', L.state === 'waiting' ? 'waiting for file data' : n ? (bound ? 'at least ' : '') + fmtN(n) + ' lost events' : L.state === 'clean' ? 'none lost' : 'loss count uncertain');
      setText('lgRec', 'not recording'); setText('lgDisp', fmtN(L.filtered_display || 0) + ' hidden by the noise filter');
    }
    setText('lgErc', 'not reported by the driver'); $('#lgGap').hidden = true;
    setText('lgNote', L.summary + (L.display_line ? ' ' + L.display_line : '') + (!file ? this.w(' Counters from the SDK session.', ' Counted since Studio connected.') : ''));
  },
  trigUI() {
    const m = this.m, tg = m && m.trigger; if (!tg) return;
    const T = S.trig, st = tg.state, on = tg.cfg.enabled; T.on = on;
    const label = !this.live ? 'Camera only' : st === 'off' ? 'Off' : st === 'waiting' ? 'Waiting' : st === 'learning' ? 'Learning ' + Math.ceil(tg.learn_left_s) + ' s' : st === 'armed' ? this.w('Armed', 'Watching') : st === 'recording' ? this.w('Triggered', 'Recording') : this.w('Cooldown', 'Resting');
    const cls = st === 'off' || !this.live ? 'stat' : st === 'armed' ? 'stat acc' : st === 'recording' ? 'stat warn' : 'stat';
    const ts = $('#trigState'); ts.className = cls; setText(ts.lastChild, label);
    setText('trigDetail', tg.message ? tg.message : !this.live ? 'needs the live camera' : st === 'off' ? this.w('disarmed', 'off') : st === 'waiting' ? 'no camera data' : st === 'learning' ? 'learning the background' : st === 'armed' ? 'waiting for motion' : st === 'recording' ? this.w('recording a motion clip', 'recording') : 'resting before the next');
    $('#trigToggle').setAttribute('aria-checked', on);
    const fire = tg.fire_level_ev_s || (tg.background_ev_s + T.thr), rate = tg.rate_ev_s, mx = Math.max(fire * 1.5, rate * 1.1, 1);
    $('#tBg').style.width = (tg.background_ev_s / mx * 100) + '%'; $('#tFill').style.width = clamp(rate / mx * 100, 0, 100) + '%'; $('#tThr').style.left = clamp(fire / mx * 100, 0, 100) + '%';
    $('#tbar').classList.toggle('hot', st === 'recording'); $('#tbar').classList.toggle('cool', st === 'cooldown');
    setText('tNow', fmtRateS(rate)); setText('tNowL', 'Now'); setText('tBgv', fmtRateS(tg.background_ev_s)); setText('tFire', fmtRateS(fire)); setText('gMax', fmtRateS(mx));
    const sl = $('#thrSl'), p = Math.log(T.thr / 5e3) / Math.log(600); sl.style.setProperty('--p', clamp(p, 0, 1)); if (document.activeElement !== $('input', sl)) $('input', sl).value = Math.round(clamp(p, 0, 1) * 1000); setText('thrVal', '+' + fmtRateS(T.thr));
    const cd = $('#cdSl'); cd.style.setProperty('--p', (T.cool - 1) / 59); if (document.activeElement !== $('input', cd)) $('input', cd).value = T.cool; setText('cdVal', T.cool + ' s');
    setText('preVal', S.storage.pre + ' s'); setText('postVal', S.storage.post + ' s');
    $$('#areaSeg button').forEach(b => b.setAttribute('aria-pressed', (b.dataset.a === 'area') === !!T.area)); setText('areaTxt', T.area ? 'Area ' + T.area.w + '×' + T.area.h : 'Draw area');
  },
  tags() {
    const t = $('#tagATr'), tr = this.st(), src = tr && tr.mode === 'file' && tr.clip ? { ...tr.clip, kind: 'file' } : this.m ? this.m.source : null; if (!t) return;
    this.streamNotice();
    t.hidden = !S.layout.tags;
    setText(t, V.mode === 'clip' && V.clip ? (V.clip.kind === 'file' ? 'File' : 'Recording') + ', ' + V.clip.name : V.mode === 'ring' ? 'Camera, replay buffer' : src ? (src.kind === 'live' ? 'Camera, live' : src.name) : 'Connecting');
    if (this.frame && this.frame.flags & 16) { const st = $('#tagABr'); if (st && !st.hidden && !/decimated|reduced/.test(st.textContent)) setText(st, st.textContent + this.w(', display decimated', ', display reduced')); }
    if (this.frame && this.frame.flags & 32) { const st = $('#tagABr'); if (st && !/cut short/.test(st.textContent)) { setText(st, st.hidden || !st.textContent ? 'Window cut short' : st.textContent + ', window cut short'); st.hidden = false; st.title = 'More events than the view holds fall in this window: its oldest part is not drawn.'; } }
    if (this.frame && this.frame.flags & 128) { const st = $('#tagABr'); if (st && !/gap/.test(st.textContent)) { setText(st, st.hidden || !st.textContent ? 'Gap: picture restarted' : st.textContent + ', gap: picture restarted'); st.hidden = false; st.title = 'Studio skipped packets it could not draw in time; the picture starts again from the events after the gap.'; } }
    const vs = $('#vwSim'); if (vs) setText(vs, V.mode === 'clip' ? V.clip && V.clip.kind === 'file' ? 'File' : 'Recording' : this.live ? 'Camera' : 'File');
    if (src) {
      const shrink = this.shrinkText();
      setText('srcName', (src.kind === 'live' ? REAL.camName(src) + ', ' + (src.state === 'streaming' ? 'live' : src.state.replace(/_/g, ' ')) : src.name) + (shrink ? ' · ' + shrink : ''));
      const g = src.geometry || [320, 320]; setText('stSrc', (src.kind === 'live' ? REAL.camText(src) : g[0] + ' × ' + g[1] + ' · file ' + src.name) + (shrink ? ' · ' + shrink : ''));
    }
  },

  /* ---------- the main loop ---------- */
  loop(ts) {
    const dt = M._lt ? Math.min(100, ts - M._lt) : 16.7; M._lt = ts; M.fps += ((1000 / dt) - M.fps) * 0.05;
    const now = liveNow();
    this.pushV(); this.pullV();
    const onViews = S.screen === 'views'; paneA.speedFx = null;
    if (onViews) this.paintTiles();
    else { this.paint(paneA); paneA.trigHot = S.trig.state === 'triggered'; paneA.draw(); if (!paneB.el.hidden) paneB.draw(); }
    if (!onViews && this.frame && !this.frame.blank && !this.frame.drawn && paneA._rseq === this.frame.seq && this.genOk(this.frame.gen)) { this.frame.drawn = true; this.display.drawn++; }
    const f = this.frame; if (f && f.seq !== this.acked) { this.acked = f.seq; this.send({ t: 'ack', seq: f.seq }); }
    if (ts - M.lastMeter > 100) {
      M.lastMeter = ts; this.syncSettings(); updateMeters(now); updatePanes(); updateTransportText(); updateTrigUI(now); layoutDock(); VW.tick(); this.tags();
    }
    if (ts - M.lastTl > 33) { M.lastTl = ts; drawTimeline(now); drawRateGraph(now); }
  },

  /* ---------- the page functions this file takes over ---------- */
  install() {
    const R = this, O = {};
    this.ledgerChip('waiting'); setText('lgRec', 'not recording');
    /* the classic layout links back to the calm page, in the place of the demo's States button */
    if (!this.calm) { const rt = $('#revTop'); if (rt) rt.after(h('a', { class: 'btn sm ghost', href: '/', title: 'The calm page, the default layout' }, 'New layout')); }
    /* the noise choice keeps its three words on a phone: label above, buttons across the width */
    const css = document.createElement('style'); css.textContent = '@media (max-width:600px){#nzSec .fld.nov{grid-template-columns:1fr}#nzSec .seg{display:flex;width:100%}#nzSec .seg button{flex:1;padding:0 6px}}'; document.head.append(css);
    const take = (name, fn) => { O[name] = window[name]; window[name] = fn; };
    /* the server's noise choice is the only filter on the picture: the page's own speck filter stays off on both
       pages, and the classic Hide specks button and N key choose the server's Clean or Show everything */
    const isoOff = () => { if (S.view.iso) Object.keys(S.view.iso).forEach(k => { S.view.iso[k] = false; }); };
    isoOff();
    const sp0 = window.syncPanes;
    window.syncPanes = function (...a) {
      isoOff(); const r = sp0.apply(this, a);
      if (!R.calm) { const ib = $('#isoBtn'), n = R.nz(); if (ib) { ib.disabled = false; ib.setAttribute('aria-pressed', String(!!n && n.mode !== 'all')); ib.title = 'Hide lone dots in the picture (the server\'s Clean); recordings keep every event (N)'; } }
      return r;
    };
    if (!this.calm) {
      /* a toggle pressed before the meters report the last one toggles from what this page just chose, not from stale meters */
      const specks = () => { const n = R.nz(), p = R.spk && Date.now() - R.spk.at < 4000 && !(n && n.mode === R.spk.mode) ? R.spk.mode : null, cur = p || (n && n.mode);
        const to = cur && cur !== 'all' ? 'all' : (R.lastClean || 'clean'); if (cur && cur !== 'all') R.lastClean = cur; R.spk = { mode: to, at: Date.now() };
        R.cmd('noise.set', { mode: to }).then(r => { if (!r.ok) { R.spk = null; toast('Filter not changed', r.error.message, 'bad'); } }); };
      const ib = $('#isoBtn'); if (ib) ib.onclick = specks;
      document.addEventListener('keydown', e => {
        const tg = e.target, typing = tg && (tg.tagName === 'TEXTAREA' || tg.tagName === 'SELECT' || (tg.tagName === 'INPUT' && tg.type !== 'range'));
        if ((e.key === 'n' || e.key === 'N') && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) { e.stopImmediatePropagation(); e.preventDefault(); specks(); }
      }, true);
    }
    take('frame', function (ts) { R.loop(ts); requestAnimationFrame(frame); });
    take('updateMeters', now => R.meters(now));
    take('toast', (title, sub, kind, ...rest) => sub === R.BUSY ? O.toast('Busy, try again', sub, 'warn', ...rest) : O.toast(title, sub, kind, ...rest));
    take('updateTrigUI', () => R.trigUI());
    take('trigTick', () => { });
    take('seedData', () => { S.clips = []; S.snaps = []; S.led.since = ''; renderClips(); renderSnaps(); updateCounts(); });
    take('applyQS', () => { const scr = QS.get('screen'); if (scr && scr !== 'replay') go(scr); if (QS.get('tab')) SET_TAB = QS.get('tab'); if (QS.get('help')) openHelp(); if (QS.get('insp')) openInsp(); });
    take('updateRing', () => { });
    take('takeSnapshot', o => { o = o || {}; if (o.auto || o.seed) return O.takeSnapshot(o); R.snapshot(); return null; });
    take('sidecar', s => s.real ? s.side : O.sidecar(s));
    /* the gallery holds the pages loaded so far: older ones on request, and a snapshot not loaded yet (a clip's peak
       snapshot) is read by its id */
    take('renderSnaps', () => {
      O.renderSnaps();
      if (!R.snapNext) return;
      setText('snapCount', S.snaps.length + '+ saved');
      const g = $('#snapGal'); if (g) g.append(h('button', { class: 'btn sm', onclick: () => R.moreSnaps() }, 'Load older snapshots'));
    });
    take('openSnap', id => {
      if (snapById(id)) return O.openSnap(id);
      fetch('/api/v1/snapshots/' + encodeURIComponent(id), { cache: 'no-store' }).then(r => r.ok ? r.json() : Promise.reject(r.status)).then(sd => {
        if (!snapById(sd.id)) S.snaps.push(R.snapFrom(sd));
        O.openSnap(sd.id);
      }).catch(() => toast('Snapshot not found', 'It may have been deleted.', 'warn'));
    });
    take('dlSnap', (s, kind) => { if (!s.real) return O.dlSnap(s, kind); R.download('/api/v1/snapshots/' + s.id + '.' + kind + '?download=1'); toast('Downloaded', s.name + '.' + kind, 'ok'); });
    take('delSnap', id => { const s = snapById(id); if (s && s.real) { closeModal(); return R.delSnap(s); } return O.delSnap(id); });
    take('deleteClip', id => { const c = clipById(id); if (c && c.real) return R.delClip(c); return O.deleteClip(id); });
    take('exportMenu', (a, c) => R.exportMenu(a, c));
    take('compareMenu', () => toast('Compare is not in this version', 'Replay, recording, snapshots and the archive download are real.', 'warn'));
    take('toggleRecord', () => {
      if (!R.needLive('Recording')) return;
      if (!S.rec.on && isFrozen()) return toast('Cannot record', 'No camera data. Fix the connection first.', 'bad');
      if (!S.rec.on) R.cmd('record.start').then(r => { if (!r.ok) return toast('Recording refused', r.error.message, 'bad'); S.rec = { on: true, t0: sceneNow(), wall: Date.now(), bytes: 0, id: r.result.clip_id }; R.recUI(true); toast('Recording', 'Lossless, to the disk, from the picture on screen.', 'bad'); });
      else R.cmd('record.stop').then(r => { if (!r.ok) return toast('Not stopped', r.error.message, 'bad'); S.rec.on = false; R.recUI(false); toast('Stopping', REAL.w('The clip is being written and checked.', 'The recording is being written and checked.'), 'acc'); });
    });
    take('saveLast', () => {
      if (!R.needLive('Save last')) return;
      if (isFrozen()) return toast('Nothing to save', 'The replay buffer stopped filling when the camera went away.', 'bad');
      R.cmd('clip.save_last', { seconds: clamp(Math.round(RING.sec), 1, 60) }).then(r => {
        if (!r.ok) return toast('Not saved', r.error.message, 'bad');
        const b = $('#btnSave'); b.classList.add('ok'); setTimeout(() => b.classList.remove('ok'), 900);
        toast('Saving the last ' + r.result.seconds.toFixed(1) + ' s', 'Written from the replay buffer; it appears in Recordings in a moment.', 'acc');
      });
    });
    take('toggleTrigger', () => {
      if (!R.needLive(R.w('The motion trigger', 'Recording on motion'))) return;
      const on = !S.trig.on; R.cmd('trigger.set', { enabled: on }).then(r => { if (!r.ok) return toast('Trigger not changed', r.error.message, 'bad'); S.trig.on = r.result.enabled; toast(on ? R.w('Motion trigger on', 'Recording on motion: on') : R.w('Motion trigger off', 'Recording on motion: off'), on ? 'It learns the background for ' + r.result.learn_s + ' s first.' : '', on ? 'acc' : 'warn'); });
    });
    take('togglePlay', () => { if (V.mode === 'clip') { if (V.playing) V.playing = false; else { const [lo, hi] = bounds(); if (V.t >= hi - 1) V.t = (V.loop && V.A != null) ? V.A : lo; V.playing = true; } syncTransport(); return; } return O.togglePlay(); });
    take('sourceMenu', a => {
      const src = R.m ? R.m.source : { kind: R.live ? 'live' : 'file', name: '' }, files = S.clips.filter(c => c.kind === 'file');
      const show = list => menu(a, [{ head: 'Source' }, R.live ? { label: REAL.camName(src) + ' camera', small: 'live', checked: V.mode !== 'clip', fn: () => { if (V.mode === 'clip') { V.mode = 'live'; go('live'); } else goLive(); } } : { label: src.name, small: 'file', checked: true, fn: () => { } },
        { sep: true }, { head: 'Open a file' }, { label: 'Send a RAW file…', small: 'EVT 2, 2.1, 3', fn: () => R.pickFile() },
        ...files.slice(0, 8).map(f => ({ label: f.name, small: fmtDur(f.dur), checked: V.mode === 'clip' && V.clip && V.clip.id === f.id, fn: () => openClip(f) })),
        ...(list.length ? [{ sep: true }, { head: 'Sources this Studio opens' }] : []),
        ...list.map(s => ({ label: s.scheme + ':', small: (s.live ? 'live' : 'finite') + (s.available ? '' : ', unavailable'), fn: () => toast(s.scheme + ':', s.available ? s.description + '. Start Studio with --source ' + s.example + ' to show it.' : s.why_not, s.available ? 'acc' : 'warn') }))]);
      if (R.sources) return show(R.sources);
      fetch('/api/v1/sources', { cache: 'no-store' }).then(r => r.ok ? r.json() : { sources: [] }).then(j => { R.sources = j.sources; show(R.sources); }).catch(() => show([]));
    });
    take('renderVCard', () => {
      const c = $('#vcard'), n = S.sys; if (n !== 'disconnected' && n !== 'nocamera') { c.hidden = true; return; }
      c.hidden = false;
      if (n === 'disconnected') { const k = 'd'; if (c.dataset.k === k) return; c.dataset.k = k; c.innerHTML = '<h3>Connection lost</h3><p></p>'; $('p', c).textContent = 'This page cannot reach Studio at ' + location.host + '. Recording and the replay buffer go on there. The page reconnects by itself every second.'; return; }
      const msg = (R.m && R.m.source && R.m.source.message) || 'Studio keeps looking for the camera.', k = 'n' + msg; if (c.dataset.k === k) return; c.dataset.k = k;
      c.innerHTML = '<h3>No camera</h3><p></p><ol><li>Check the ribbon cable and the power.</li><li>If another program holds the camera, stop it first (the old viewer: sudo systemctl stop genx-view).</li><li>Recordings and snapshots stay available.</li></ol><div class="row"></div>';
      $('p', c).textContent = msg; $('.row', c).append(h('button', { class: 'btn', onclick: () => go('recordings') }, 'Open recordings'));
    });
    take('renderClips', () => R.renderClips());
    const wrap = (name, after) => { const f = window[name]; window[name] = function (...a) { const r = f.apply(this, a); after.apply(this, a); return r; }; };
    wrap('go', screen => { R.syncViewsSub(); if (screen === 'replay' && V.clip && V.clip.real) { const c = V.clip; $('#rMeta').innerHTML = ''; $('#rMeta').append(R.kindLabel(c.kind) + ' · ' + fmtDur(c.dur) + ' · ' + (c.events / 1e6).toFixed(1) + ' M events', h('span', { class: 'pk' }, c.peak > 1 ? R.w(' · peak ', ' · busiest ') + fmtRateS(c.peak) : '')); } });
    wrap('renderSettings', () => R.markSettings());
    wrap('applySys', () => {
      if (S.sys === 'diskfull') { const s = R.m && R.m.storage, bn = $('#vbanner'); if (s && bn) { bn.innerHTML = ''; bn.append(h('b', null, 'Disk almost full'), h('span', null, (s.free_bytes / 1e9).toFixed(1) + ' GB free, under the ' + (s.floor_bytes / 1e9).toFixed(1) + ' GB floor. Recording is refused. ' + R.w('Delete clips to continue.', 'Delete recordings to continue.')), h('button', { class: 'btn sm', onclick: () => go('recordings') }, 'Open recordings')); } }
      if (R.m) R.tags();
    });
    wrap('updateChips', () => { const sc = $('#sysChip'); if (S.led.lost > 0 && S.sys === 'normal' && sc.lastChild) sc.lastChild.textContent = 'Loss recorded'; });
    wrap('syncTransport', () => { if (V.mode === 'clip') $('#tPlay').disabled = false; });
    /* the Representations page: tiles come from the server, no worker */
    VW.start = function () { this.how = 'real'; };
    VW.render = function () { };
    const fit = VW.fit; VW.fit = function () { fit.call(this); R.syncViewsSub(); };
    const vtick = VW.tick; VW.tick = function () { vtick.call(this); const e = $('#vwSim'); if (e) e.classList.remove('sim'); };
    VW.sheet = function () {
      const T = 320, G = 14, L = 30, Wd = 4 * T + 5 * G, Hd = 2 * (T + L) + 3 * G + 22, cv = document.createElement('canvas'); cv.width = Wd; cv.height = Hd;
      const c = cv.getContext('2d'), cs = getComputedStyle(document.documentElement), ink = cs.getPropertyValue('--ink').trim(), ink2 = cs.getPropertyValue('--ink2').trim(), font = cs.getPropertyValue('--font').trim(), o = orientOf(paneA);
      c.fillStyle = cs.getPropertyValue('--bg').trim(); c.fillRect(0, 0, Wd, Hd); c.imageSmoothingEnabled = false;
      [['motion', 0, 0], ['surface', 1, 0], ['count', 2, 0], ['rhythm', 3, 0], ['spacetime', 0, 1], ['voxel', 1, 1], ['split', 2, 1]].forEach(([k, col, row]) => {
        const t = this.tiles[k], d = t.d, x = G + col * (T + G), y = G + row * (T + L + G);
        c.font = '600 14px ' + font; c.fillStyle = ink; c.textBaseline = 'alphabetic'; c.fillText(d.name, x, y + 19);
        const w = c.measureText(d.name).width; c.font = '500 12px ' + this.cols.mono; c.fillStyle = ink2; c.fillText(d.key.toLowerCase() + ' ' + d.fmt(S.views[k]) + (k === 'motion' ? ' events' : ''), x + w + 10, y + 19);
        t.cv.forEach((tc, i) => t.plain ? drawOriented(c, tc, x + i * (T + G), y + L, T, T, o) : c.drawImage(tc, x + i * (T + G), y + L, T, T));
      });
      const src = R.m ? R.m.source : {}; c.font = '500 12px ' + this.cols.mono; c.fillStyle = ink2; c.textAlign = 'right';
      c.fillText('Studio · ' + (V.mode === 'clip' && V.clip ? V.clip.name : src.kind === 'live' ? REAL.camName(src) + ' camera' : (src.name || '')) + ' · ' + clockHMS(new Date()) + ' ' + zoneName(new Date()), Wd - G, Hd - 9);
      return cv.toDataURL('image/png');
    };
    /* handlers bound to the old functions at start */
    $('#btnSave').onclick = saveLast; $('#btnRec').onclick = toggleRecord; $('#btnSaveHere').onclick = saveLast; $('#trigToggle').onclick = toggleTrigger; $('#tPlay').onclick = togglePlay;
    document.addEventListener('visibilitychange', () => R.syncViewsSub());
    window.addEventListener('drop', e => { e.preventDefault(); e.stopImmediatePropagation(); const f = e.dataTransfer.files[0]; if (f) R.upload(f); }, true);
    /* the pixel readout reads the server's plane */
    const showHud0 = showHud; window.showHud = function () {
      const hud = $('#pixhud'), pane = S.hoverPane, hv = pane && pane.hover;
      if (!hv || !S.layout.pixhud || pane.projected || pane !== paneA || (S.screen !== 'live' && S.screen !== 'replay' && S.screen !== 'settings')) return showHud0();
      const info = R.pixelInfo(hv.x, hv.y), th = THEMES[S.view.theme]; hud.hidden = false; $('dl', hud).innerHTML = R.hudHtml(info, th);
      const cv = $('canvas', hud), ctx = cv.getContext('2d'), id = ctx.createImageData(9, 9), u = new Uint32Array(id.data.buffer); u.set(pane.patchColors(hv.x, hv.y, 9)); ctx.putImageData(id, 0, 0);
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1; ctx.strokeRect(3.5, 3.5, 2, 2);
      const vs = $('#vstage').getBoundingClientRect(), pr = pane.el.getBoundingClientRect(), w = hud.offsetWidth, hh = hud.offsetHeight;
      let x = pr.left - vs.left + hv.sx + 20, y = pr.top - vs.top + hv.sy + 20; if (x + w > vs.width - 6) x = pr.left - vs.left + hv.sx - w - 16; if (y + hh > vs.height - 6) y = pr.top - vs.top + hv.sy - hh - 16;
      hud.style.left = Math.max(4, x) + 'px'; hud.style.top = Math.max(4, y) + 'px';
    };
  },
  /* the clip library with the server's files: real thumbnails, sizes, kinds and a confirmed delete */
  renderClips() {
    const L = $('#recList'); L.innerHTML = ''; const arch = S.clips.filter(c => c.kind !== 'file');
    setText('recCount', arch.length + this.w(' clips, ', ' recordings, ') + fmtBytes(arch.reduce((a, c) => a + c.size, 0)) + (S.clips.length > arch.length ? ' · ' + (S.clips.length - arch.length) + (S.clips.length - arch.length === 1 ? ' file' : ' files') : ''));
    const sto = this.m && this.m.storage, st = $('#recStore');
    if (sto && sto.total_bytes) {
      const tot = sto.total_bytes / 1e9, used = tot - sto.free_bytes / 1e9, pct = used / tot * 100, fl = sto.floor_bytes / 1e9;
      st.innerHTML = `<span>${used.toFixed(1)} GB used of ${tot.toFixed(0)} GB</span><span class="meter" title="${this.w('Motion clips are deleted oldest first beyond', 'Motion recordings are deleted oldest first beyond')} ${(sto.cap_bytes / 1e9).toFixed(0)} GB of ${this.w('clips', 'recordings')}. Red mark: the ${fl.toFixed(1)} GB free floor."><i style="width:${pct.toFixed(1)}%"></i><u style="left:${(100 - fl / tot * 100).toFixed(1)}%"></u></span>`;
    } else st.innerHTML = '<span>Disk size not reported here</span>';
    if (!S.clips.length) L.append(h('div', { class: 'empty' }, this.live ? this.w('No clips yet.', 'No recordings yet.') + ' Press R to record, or Save last ' + Math.round(RING.sec) + ' s.' : 'No recordings. Send a RAW file from the Source menu.'));
    S.clips.forEach(c => {
      const d = new Date(c.wall), sel = selClips.has(c.id), led = c.meta && c.meta.ledger;
      const row = h('div', { class: 'clip' + (sel ? ' sel' : ''), 'data-id': c.id },
        h('button', { class: 'cb', role: 'checkbox', 'aria-checked': sel, 'aria-label': 'Select ' + c.name, onclick: e => { e.stopPropagation(); sel ? selClips.delete(c.id) : selClips.add(c.id); this.renderClips(); } }),
        h('div', { class: 'th', onclick: () => openClip(c), title: 'Replay ' + c.name }, h('img', { src: c.thumb, alt: '', onerror: e => { e.target.style.visibility = 'hidden'; } })),
        h('div', { style: 'min-width:0' }, h('div', { class: 'nm' }, c.name),
          h('div', { class: 'meta' }, clockHMS(d) + ' ' + zoneName(d) + ' · ' + this.kindLabel(c.kind) + (led && led.state === 'lossy' ? ' · loss recorded' : '') + (c.meta && c.meta.end === 'camera_lost' ? ' · camera lost' : '') + (c.status === 'recovered' ? ' · recovered' : '') + (c.status === 'indexing' ? ' · reading the file' : ''), h('span', { class: 'mdur' }, c.status === 'indexing' ? '' : ' · ' + fmtDur(c.dur))),
          c.snapId ? h('div', { class: 'meta' }, h('button', { class: 'lnk', title: this.w('Open the snapshot taken at the peak of this clip', 'Open the snapshot taken at the busiest moment of this recording'), onclick: () => openSnap(c.snapId) }, this.w('Peak snapshot', 'Busiest moment'))) : null,
          h('canvas', { class: 'sp', 'data-id': c.id })),
        h('div', { class: 'cell cd' }, h('span', { class: 'num' }, fmtDur(c.dur))),
        h('div', { class: 'cell ce' }, h('span', { class: 'num' }, c.events >= 1e6 ? (c.events / 1e6).toFixed(1) + ' M' : Math.round(c.events / 1e3) + ' k')),
        h('div', { class: 'cell cp' }, h('span', { class: 'num' }, fmtRateS(c.peak))),
        h('div', { class: 'cell cs' }, h('span', { class: 'num' }, fmtBytes(c.size))),
        h('div', { class: 'acts' }, h('button', { class: 'btn sm pri', onclick: () => openClip(c) }, 'Replay'),
          h('button', { class: 'ibtn', title: 'Export', 'aria-label': 'Export ' + c.name, html: ic('export'), onclick: e => exportMenu(e.currentTarget, c) }),
          c.kind !== 'file' ? h('button', { class: 'ibtn', title: 'Delete', 'aria-label': 'Delete ' + c.name, html: ic('trash'), onclick: () => deleteClip(c.id) }) : null));
      L.append(row);
    });
    $$('canvas.sp', L).forEach(cv => { const c = S.clips.find(x => x.id === cv.dataset.id); if (c) sparkInto(cv, c); });
    $('#btnCmpSel').disabled = true; $('#btnCmpSel').title = 'Compare is not in this version';
    const bs = $('#btnSaveHere'); if (bs) { bs.disabled = !this.live; bs.lastChild.textContent = 'Save last ' + Math.round(RING.sec) + ' s'; }
  },
};
REAL.start();
