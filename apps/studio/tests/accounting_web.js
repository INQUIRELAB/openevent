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

const publication=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const h=harness();
h.R.live=true; h.R.on=true; h.R.m=meters({ledger:publication});
h.R.ledgerChip(publication.state);
assert.equal(h.node('lgChip').className,'stat warn','LIVE_UNKNOWN_BROWSER_MUST_NOT_RENDER_GREEN');
assert.match(h.node('lgChip').textContent,/uncertain/i,'LIVE_UNKNOWN_BROWSER_MUST_KEEP_UNCERTAINTY');
assert(!/nothing lost/i.test(h.R.ledgerTitle()),'LIVE_UNKNOWN_BROWSER_MUST_NOT_CLAIM_CLEAN');
assert(h.R.ledgerTitle().startsWith(publication.summary),'LIVE_BROWSER_MUST_KEEP_AUTHORITATIVE_SUMMARY');
h.R.m.ledger={...publication,state:'clean',summary:'SDK prefix complete through packet 42 of camera generation 7.'};
h.R.m.rec=[{kind:'manual'}];
assert(h.R.ledgerTitle().startsWith(h.R.m.ledger.summary),'LIVE_CLEAN_BROWSER_MUST_KEEP_PREFIX_SCOPE');
assert(!/every event the camera sent|written to the open recording/i.test(h.R.ledgerTitle()),'LIVE_BROWSER_MUST_NOT_INVENT_GLOBAL_CLEAN_PROOF');
console.log('LIVE_ACCOUNTING_BROWSER_OK');

for (const layout of ['index.html','classic.html']) {
  assert(fs.readFileSync(path.join(web,layout),'utf8').replace(/\r\n/g,'\n').includes(realSource.replace(/\r\n/g,'\n').trim()),'LIVE_BUILT_PAGE_MUST_KEEP_ACCOUNTING_SCOPE: '+layout);
}
