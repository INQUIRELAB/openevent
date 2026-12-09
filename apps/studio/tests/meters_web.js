'use strict';
// Execute production page code against a small DOM, without a browser dependency.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const web = path.join(__dirname, '..', 'web');
const realSource = fs.readFileSync(path.join(web, 'real.js'), 'utf8');
function harness(calm = true) {
  const nodes = new Map();
  function node(id) {
    if (!nodes.has(id)) {
      const n = { id, textContent: '', className: '', hidden: false, title: '', style: {}, dataset: {},
        lastChild: { textContent: '' }, nextElementSibling: null,
        append(...children) { this.children = [...(this.children || []), ...children]; },
        closest() { return null; }, querySelector() { return null; },
        setAttribute() {}, getAttribute() { return null; } };
      n.classList = { contains: c => n.className.split(' ').includes(c),
        toggle(c, on) { const a = n.className.split(' ').filter(x => x && x !== c); if (on) a.push(c); n.className = a.join(' '); },
        remove(c) { this.toggle(c, false); }, add(c) { this.toggle(c, true); } };
      Object.defineProperty(n, 'textContent', { get() { return this._text || this.lastChild.textContent; }, set(v) { this._text = String(v); } });
      nodes.set(id, n);
    }
    return nodes.get(id);
  }
  const S = { sys: 'normal', screen: 'live', rec: { on: false, t0: 0, bytes: 0 }, led: {}, clips: [],
    storage: { ringSec: 30 }, settings: { erc: { on: false } }, layout: { tags: true }, view: { scale: 'log', theme: 'okabe' } };
  const V = { mode: 'live', clip: null, t: 0, playing: true, speed: 1, loop: false, A: null, B: null };
  const toasts = [], commands = [];
  const ctx = { location: { protocol: 'file:', hostname: 'localhost' }, performance: { now: () => 1000 },
    console, S, V, RING: {}, BINMS: 100,
    $: v => typeof v === 'string' ? node(v.replace(/^#/, '')) : v,
    $$: () => [], setText: (id, v) => { (typeof id === 'string' ? node(id) : id).textContent = v; },
    fmtN: n => Number(n || 0).toLocaleString('en-US'), fmtK: n => String(n), fmtBytes: n => String(n), fmtDur: n => String(n),
    ringTxt: () => '30 s', sceneNow: () => 1000, liveNow: () => 1000,
    setSpeed: n => { V.speed = n; }, syncTransport() {}, go: s => { S.screen = s; }, clipById: id => S.clips.find(c => c.id === id),
    setSys: s => { S.sys = s; }, toast: (...a) => toasts.push(a),
    Cap: { ensure: () => 0, tot: [], on: [], roi: [], markers: [], ercDrops: 0 },
    setTimeout: () => 1, clearTimeout() {}, document: { body: { dataset: {} } },
    NOISE: {}, isFrozen: () => false, refreshNoise() {}, noiseBtnSync() {}, loopUI() {},
    SCALE_NAME: {}, THEMES: { okabe: { on: '#fff', off: '#000' } },
    window: {}, fetch() { throw Error('unexpected fetch'); } };
  vm.createContext(ctx);
  vm.runInContext(realSource + '\nglobalThis.R = REAL;', ctx, { filename: 'real.js' });
  ctx.REAL = ctx.R;
  ctx.R.calm = calm;
  ctx.R.cmd = (op, args) => { commands.push([op, args]); return Promise.resolve({ ok: true }); };
  ctx.R.syncSensorRev = () => {};
  ctx.R.recUI = () => {};
  ctx.R.loadLists = () => {};
  return { ctx, R: ctx.R, S, V, node, nodes, toasts, commands };
}
function meters(overrides = {}) {
  return Object.assign({ live: true, source: { state: 'streaming', kind: 'live', geometry: [320, 320], name: 'camera' },
    transport: { mode: 'live', gen: 0, ev_s: 0, on_s: 0 },
    stats: { events_total: 12, ev_s: 0, on_s: 0 },
    ledger: { state: 'clean', summary: 'Every delivered event is accounted for.', source_lost: 0, lost_frames: 0,
      rec_written: 0, rec_unwritten: 0, decoder: { holes: 0 } }, rec: [], ring: {}, lists_rev: 0,
    event_notifications_dropped: 0 }, overrides);
}
function fileTransport() {
  return { mode: 'file', gen: 1, clip: { id: 'raw', kind: 'file', name: 'sample.raw', events: 32 },
    t0_us: 100000, t1_us: 200000, t_us: 125000, speed: 0.5, playing: false, looping: false,
    geometry: [320, 180], shrink_factor: 4 };
}
const cases = {
  calm_tooltip_requires_open_recording() {
    const h = harness();
    const src = fs.readFileSync(path.join(web, 'calm', 'parts', 'v3.js'), 'utf8').replace(/\r\n/g, '\n');
    const start = src.indexOf('function v3Mirror()');
    assert(start >= 0);
    const end = src.indexOf('\n}\n', start) + 2;
    vm.runInContext(src.slice(start, end), h.ctx);
    h.node('lgChip').className = 'stat ok'; h.node('lgChip').lastChild.textContent = 'Nothing lost';
    h.R.on = true; h.R.live = true; h.R.m = meters();
    h.ctx.v3Mirror();
    assert(!/written/i.test(h.node('hnLoss').title), 'idle live tooltip must not claim disk writes');
    h.S.rec.on = true; h.R.m.rec = [{ kind: 'manual' }];
    h.ctx.v3Mirror();
    assert(h.node('hnLoss').title.startsWith(h.R.m.ledger.summary), 'open recording tooltip must preserve the SDK ledger scope');
    h.R.live = false; h.V.mode = 'clip'; h.V.clip = { kind: 'file' }; h.R.m = meters({ live: false, rec: [] });
    h.ctx.v3Mirror();
    assert(!/camera sent|written/i.test(h.node('hnLoss').title), 'RAW file tooltip must describe file counts');
  },
  live_ledger_waits_for_first_delivery() {
    for (const calm of [true, false]) {
      const h = harness(calm); h.R.live = true;
      const m = meters({ ledger: { state: 'waiting', summary: 'Waiting for camera to start and deliver data.', decoder: {} }, stats: { events_total: 0 } });
      h.R.ledger(m, false, false);
      assert.match(h.node('lgChip').lastChild.textContent, /waiting/i);
      assert(!/\bok\b/.test(h.node('lgChip').className), 'waiting must not be green');
      assert(!/all written/.test(h.node('lgRec').textContent), 'idle camera has no recording');
    }
  },
  raw_file_ledger_uses_sdk_event_loss() {
    for (const calm of [true, false]) {
      const h = harness(calm); h.R.live = false; h.V.mode = 'clip';
      h.V.clip = { id: 'raw', kind: 'file', events: 32, meta: {} };
      const m = meters({ live: false, transport: fileTransport(), ledger: { state: 'lossy', events_lost: 5, events_lost_hi: null,
        summary: 'The file marks at least 5 lost events; the upper bound is unknown.', decoder: { holes: 0 } } });
      h.R.m = m; h.R.ledger(m, false, true);
      assert.equal(h.node('lgChip').lastChild.textContent, 'Loss recorded');
      assert.match(h.node('lgCap').textContent + h.node('lgRecv').textContent + h.node('lgNote').textContent, /5.*lost/i);
      assert.match(h.node('lgNote').textContent, /upper bound is unknown/);
      assert(!/written/.test(h.node('lgRec').textContent));
    }
  },
  file_transport_preserves_playback_time_and_controls() {
    const h = harness(); h.R.connected = true; h.R.hello = {};
    h.R.m = meters({ live: false, transport: fileTransport() });
    h.R.sync = h.R.snapV(); h.R.pullV();
    assert.equal(h.V.mode, 'clip', 'file transport must enter page replay state');
    assert.equal(h.V.clip.id, 'raw'); assert.equal(h.V.t, 25); assert.equal(h.V.speed, 0.5); assert.equal(h.V.playing, false);
    assert.equal(h.R.sameClip(h.R.st()), true);
    h.V.t = 35; h.V.playing = true; h.R.pushV();
    assert(h.commands.some(([op, args]) => op === 'player.seek' && args.t_us === 135000));
    assert(h.commands.some(([op]) => op === 'player.play'));
    assert(!h.commands.some(([op]) => op === 'player.open'), 'unchanged file identity must not be reopened every frame');
  },
  scaled_file_reports_shrink_factor() {
    const h = harness(); h.R.m = meters({ live: false, source: { kind: 'file', name: 'large.raw', geometry: [1280, 720] }, transport: fileTransport() });
    h.R.tags();
    assert.match(h.node('srcName').textContent + h.node('stSrc').textContent + h.node('tagATr').textContent, /shrunk.*4|4.*shrunk/i);
    h.R.m.transport.shrink_factor = 1; h.R.tags();
    assert(!/shrunk/.test(h.node('srcName').textContent + h.node('stSrc').textContent));
  },
  notification_gaps_remain_visible_and_not_clean() {
    for (const calm of [true, false]) {
      const h = harness(calm); h.R.live = true; h.R.listsRev = 0;
      const m = meters({ event_notifications_dropped: 9 });
      h.R.onMeters(m); h.R.ledger(m, false, false);
      const text = () => [...h.nodes.values()].map(n => n.textContent).join(' ');
      assert.match(text(), /9.*Studio notifications|Studio notifications.*9/i);
      assert.match(h.node('lgChip').lastChild.textContent, /notification/i);
      assert(!/\bok\b/.test(h.node('lgChip').className));
      const next = meters({ event_notifications_dropped: 0 }); h.R.onMeters(next); h.R.ledger(next, false, false);
      assert.match(text(), /9.*Studio notifications|Studio notifications.*9/i, 'counter must survive a reconnect reset');
    }
  },
  basic_reports_file_loss_shrink_and_notification_gaps() {
    const h = harness();
    const source = fs.readFileSync(path.join(web, 'basic.html'), 'utf8').split('<script>')[1].split('</script>')[0];
    const elements = new Map();
    function el(id) { if (!elements.has(id)) elements.set(id, { id, textContent: '', innerHTML: '', append() {}, querySelectorAll: () => [],
      getContext: () => ({ createImageData: (width, height) => ({ width, height, data: new Uint8ClampedArray(width * height * 4) }) }) }); return elements.get(id); }
    let socket;
    h.ctx.location.host = 'localhost'; h.ctx.document = { getElementById: el, createElement: () => ({ dataset: {}, setAttribute() {} }) };
    h.ctx.WebSocket = function () { socket = this; this.readyState = 1; this.send = () => {}; };
    vm.runInContext(source, h.ctx, { filename: 'basic.html' });
    const m = meters({ live: false, source: { kind: 'file', name: 'large.raw', geometry: [1280, 720], state: 'playing' }, transport: fileTransport(),
      render: { mode: 'polarity', polarity: 'both', window_us: 10000 }, ev_s: 0, on_s: 0, off_s: 0,
      bw_mbps: 0, event_notifications_dropped: 7, ledger: { summary: 'At least 5 lost events.', state: 'lossy', view_thinned_packets: 0 } });
    m.t = 'meters'; socket.onmessage({ data: JSON.stringify(m) });
    assert.match(el('src').textContent, /shrunk.*4|4.*shrunk/i);
    assert.match(el('m').innerHTML, /5 lost events/);
    assert.match(el('m').innerHTML, /Studio notifications.*7/i);
    m.event_notifications_dropped = 0; socket.onmessage({ data: JSON.stringify(m) });
    assert.match(el('m').innerHTML, /Studio notifications.*7/i);
  },
  basic_accepts_the_server_meter_schema() {
    const h = harness();
    const source = fs.readFileSync(path.join(web, 'basic.html'), 'utf8').split('<script>')[1].split('</script>')[0];
    const packet = JSON.parse(fs.readFileSync(path.join(__dirname, 'meters_fixture.json'), 'utf8'));
    assert.equal(packet.t, 'meters');
    assert.equal(packet.render, undefined, 'recorded wire meters do not contain render config');
    assert.equal(packet.ev_s, undefined, 'recorded rates are nested, not flat');
    const elements = new Map(), sent = [];
    function el(id) { if (!elements.has(id)) elements.set(id, { id, textContent: '', innerHTML: '', append() {}, querySelectorAll: () => [],
      getContext: () => ({ createImageData: (width, height) => ({ width, height, data: new Uint8ClampedArray(width * height * 4) }) }) }); return elements.get(id); }
    let socket;
    h.ctx.location.host = 'localhost'; h.ctx.document = { getElementById: el, createElement: () => ({ dataset: {}, setAttribute() {} }) };
    h.ctx.WebSocket = function () { socket = this; this.readyState = 1; this.send = value => sent.push(JSON.parse(value)); };
    vm.runInContext(source, h.ctx, { filename: 'basic.html' });
    const receive = m => socket.onmessage({ data: JSON.stringify(m) });
    receive({ t: 'hello', live: packet.live, render: { mode: 'polarity', polarity: 'both', window_us: 10000 }, transport: packet.transport });
    assert.doesNotThrow(() => receive(packet), 'the actual meter must not crash at missing render.mode');
    assert.match(el('src').textContent, new RegExp(packet.source.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
    assert(el('m').innerHTML.includes(packet.ledger.summary));
    assert.match(el('m').innerHTML, /5 lost events/);
    const row = name => {
      const match = el('m').innerHTML.match(new RegExp('<dt>' + name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '</dt><dd>([^<]*)</dd>'));
      assert(match, 'missing meter row: ' + name); return match[1];
    };
    assert.equal(row('events/s'), packet.transport.ev_s.toLocaleString());
    assert.equal(row('ON/s'), packet.transport.on_s.toLocaleString());
    assert.equal(row('OFF/s'), (packet.transport.ev_s - packet.transport.on_s).toLocaleString());
    assert.equal(row('MB/s'), (packet.transport.bw_mbps / 8).toFixed(2));
    assert.equal(row('render fps (server)'), packet.fps.toLocaleString());
    assert.equal(row('RSS MB'), packet.process.rss_mb.toFixed(1));
    assert.equal(row('CPU % of all cores'), 'n/a');
    assert.equal(el('wv').textContent, '10 ms', 'meter packets must preserve the hello render config');
    assert.equal(el('pause').textContent, packet.transport.playing ? 'Pause' : 'Resume');
    assert(!/undefined|NaN/.test(el('m').innerHTML));
    const scaled = JSON.parse(JSON.stringify(packet));
    scaled.transport.shrink_factor = 4; scaled.transport.playing = false; scaled.event_notifications_dropped = 7;
    receive(scaled);
    assert.match(el('src').textContent, /shrunk by 4/);
    assert.match(el('notifications').textContent, /7 Studio notifications/);
    assert.equal(el('pause').textContent, 'Resume'); el('pause').onclick();
    assert.equal(sent.at(-1).op, 'live.play');
    assert.doesNotThrow(() => receive({ t: 'meters', source: { kind: 'file', name: 'unknown.raw' },
      transport: { mode: 'file', playing: false }, ledger: { summary: 'Waiting for file data.' } }));
    assert.equal(row('MB/s'), 'n/a'); assert.equal(row('RSS MB'), 'n/a');
    assert(!/undefined|NaN/.test(el('m').innerHTML));
  },
  hidden_page_pings_so_the_server_does_not_drop_it_as_idle() {
    const h = harness();
    let tick, now = 1000, socket;
    const sent = [];
    h.ctx.performance.now = () => now;
    h.ctx.QS = new URLSearchParams('');
    h.ctx.setInterval = f => { tick = f; return 1; };
    h.ctx.WebSocket = function () { socket = this; this.readyState = 1; this.send = value => sent.push(JSON.parse(value)); };
    h.R.syncViewsSub = () => {};
    h.R.connect(); socket.onopen();
    const pings = () => sent.filter(m => m.t === 'ping').length;
    // the server's meters arrive every second here; the page itself sends nothing (a hidden tab acknowledges no frame)
    const seconds = n => { for (let i = 0; i < n; i++) { now += 1000; socket.onmessage({ data: '{"t":"pong"}' }); tick(); } };
    seconds(25);
    assert.equal(pings(), 0, 'no ping while the page sent something less than 30 s ago');
    seconds(10);
    assert.equal(pings(), 1, 'a page silent for 30 s says it is there');
    seconds(25);
    assert.equal(pings(), 1);
    seconds(10);
    assert.equal(pings(), 2, 'and again 30 s later');
  },
  loss_markers_stay_bounded_for_a_page_left_open() {
    const h = harness();
    let now = 1000;
    h.ctx.sceneNow = () => now;
    h.ctx.Cap.markers = [];
    const lose = lost => h.R.onMeters(meters({ ledger: { state: 'lossy', summary: 'Lost.', source_lost: 0, lost_frames: lost, rec_written: 0, rec_unwritten: 0, decoder: { holes: 0 } } }));
    lose(0);
    // a loss every second for a day: the list holds the recent ones only
    for (let k = 1; k <= 86400; k++) { now += 1000; lose(k); }
    const n = h.ctx.Cap.markers.length;
    assert(n > 0 && n <= 200, 'a day of recurring losses left ' + n + ' markers');
    assert(h.ctx.Cap.markers.every(m => m.t >= now - 600000), 'markers older than ten minutes are off every timeline');
    assert.equal(h.ctx.Cap.markers.at(-1).t, now, 'the newest loss is kept');
    // snapshot and motion markers share the bound
    for (let k = 0; k < 500; k++) { now += 10; h.R.addMarker({ t: now, kind: 'snap' }); }
    assert(h.ctx.Cap.markers.length <= 200, 'snapshot markers are bounded too');
  },
  comments_match_list_and_disk_event_behavior() {
    assert(!/clip list is heavy work/.test(realSource), 'cached list should not be described as heavy server work');
    assert(!/disk_error:\s*['"]/.test(realSource), 'server never emits the obsolete disk_error event');
    const h = harness();
    h.R.onEvent({ code: 'clip_meta', level: 'error', message: 'Metadata could not be written.' });
    assert.match(h.toasts[0][0], /metadata/i, 'actual disk metadata failure needs a useful title');
  },
};
const name = process.argv[2];
assert(Object.hasOwn(cases, name), 'unknown web test ' + name);
cases[name]();
console.log('PASS ' + name);
