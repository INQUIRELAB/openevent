'use strict';
// Deterministic browser backlog regression: real onMsg/onBin, with inflation held while input arrives.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(process.argv[3] || path.join(__dirname, '../web/real.js'), 'utf8');
const flush = async () => { for (let n = 0; n < 12; n++) await Promise.resolve(); };
function message(kind, seq, gen = 0, tileCount = 1) {
  const d = new ArrayBuffer(kind === 1 ? 41 : 40 + 13 * tileCount), v = new DataView(d);
  v.setUint8(0, kind); v.setUint8(2, kind === 1 ? 0 : tileCount); v.setUint8(3, 1);
  v.setUint32(4, seq, true); v.setBigInt64(8, BigInt(seq * 1000), true); v.setUint8(37, gen);
  v.setUint16(32, 1, true); v.setUint16(34, 1, true);
  if (kind === 3) for (let k = 0; k < tileCount; k++) { const o = 40 + 13 * k; v.setUint8(o, k); v.setUint8(o + 1, 2); v.setUint8(o + 2, 1); v.setUint16(o + 4, 1, true); v.setUint16(o + 6, 1, true); v.setUint32(o + 8, 1, true); }
  return d;
}
function harness() {
  const nodes = new Map(), node = id => { if (!nodes.has(id)) nodes.set(id, { textContent: '', hidden: false }); return nodes.get(id); };
  const errors = [];
  const ctx = { location: { protocol: 'file:' }, performance: { now: () => 1000 }, console: { ...console, error: (...args) => errors.push(args) }, ArrayBuffer,
    setTimeout: () => 1, S: { sys: 'normal' }, V: {}, sceneNow: () => 1000, window: {}, VW: { tiles: {} },
    setSys() {}, $: node, fmtN: String, setText: (el, text) => { el.textContent = text; } };
  vm.createContext(ctx); vm.runInContext(source + '\nglobalThis.R = REAL;', ctx, { filename: 'real.js' });
  const R = ctx.R, gates = [], calls = []; let active = 0, maxActive = 0;
  R.hello = { transport: { mode: 'live', gen: 0 } };
  R.inflate = async () => { active++; maxActive = Math.max(active, maxActive); try { await new Promise((resolve, reject) => { resolve.reject = reject; gates.push(resolve); }); return new Uint8Array([255]); } finally { active--; } };
  const onBin = R.onBin;
  R.onBin = function(d, ep, ...rest) { const v = new DataView(d); calls.push([v.getUint8(0), v.getUint32(4, true), ep]); return onBin.call(this, d, ep, ...rest); };
  async function drain() { for (let n = 0; n < 1000; n++) { await flush(); if (!gates.length) return; gates.shift()(); } throw Error('decode did not drain'); }
  return { R, calls, gates, drain, node, errors, maxActive: () => maxActive };
}
const cases = {
  async browser_binary_work_stays_bounded() {
    const h = harness(); h.R.onMsg(message(1, 1)); await flush();
    assert.equal(h.calls.length, 1, 'the real onBin path entered inflation');
    for (let seq = 2; seq <= 201; seq++) { h.R.onMsg(message(1, seq)); h.R.onMsg(message(3, seq)); }
    const coalesced = h.R.display ? h.R.display.coalesced : 0;
    assert(401 - h.calls.length - coalesced <= 2, 'binary decode backlog grew beyond two pending messages');
    await h.drain();
    assert.equal(h.maxActive(), 1, 'one inflation may run at a time');
    assert.deepEqual(h.calls.map(x => x[0]), [1, 3, 1], 'a pending tile bundle gets its turn before the next main frame');
    assert.equal(h.R.frame.seq, 201); assert.equal(h.R.tiles.seq, 201);
    assert.equal(h.R.display.received, 401); assert.equal(h.R.display.decoded, 3);
    assert.equal(h.R.display.coalesced, 398, 'every replacement before decoding is counted');
    assert.equal(h.R.display.unpainted, 1, 'a decoded main frame overwritten before drawing is counted separately');
  },
  async browser_binary_epoch_and_ahead_generation_are_preserved() {
    const h = harness(); h.R.onMsg(message(1, 1)); await flush();
    h.R.onMsg(message(1, 2)); h.R.onMsg(message(3, 2)); h.R.dropped();
    h.R.hello = { transport: { mode: 'live', gen: 0 } };
    h.R.onMsg(message(1, 50)); await flush();
    assert.equal(h.calls.length, 1, 'reconnect must wait for an old inflation to finish');
    h.gates.shift()(); await flush();
    assert.equal(h.R.frame, null, 'old connection must not publish while the new frame is still inflating');
    assert.equal(h.calls.length, 2, 'current connection starts only after old work exits');
    await h.drain();
    assert.equal(h.maxActive(), 1); assert.equal(h.R.frame.seq, 50, 'old connection must not paint after reconnect');
    assert.equal(h.R.tiles, null); assert.equal(h.R.display.disconnected, 3, 'two pending and one in-flight old messages counted');
    h.R.onMsg(message(1, 60, 1)); h.R.onMsg(message(3, 60, 1)); await h.drain();
    assert.equal(h.R.frame.seq, 50); assert.equal(h.R.ahead.seq, 60); assert.equal(h.R.aheadTiles.seq, 60);
    h.R.srcChanged({ mode: 'live', gen: 1 });
    assert.equal(h.R.frame.seq, 60); assert.equal(h.R.tiles.seq, 60, 'ahead bundles become visible with their transport');
    h.R.m = { transport: { mode: 'live', gen: 1 } };
    h.R.onMsg(message(1, 70, 0)); await h.drain();
    assert.equal(h.R.frame.seq, 60, 'older generation never replaces current source');
    assert.equal(h.R.display.obsolete, 1);
  },
  async browser_tiles_inflate_together_and_settle_before_next_message() {
    const h = harness(); h.R.onMsg(message(3, 1, 0, 8)); await flush();
    assert.equal(h.gates.length, 8, 'all eight planes begin without serial inflation waits');
    h.R.onMsg(message(1, 2));
    h.gates.shift().reject(Error('test tile decode failure')); await flush();
    assert.equal(h.calls.length, 1, 'a failed plane must wait for sibling inflation before starting another message');
    await h.drain();
    assert.equal(h.R.display.failed, 1); assert.equal(h.R.frame.seq, 2);
    assert.equal(h.errors.length, 1, 'the injected decode failure is reported');
    assert.equal(h.maxActive(), 8, 'at most the eight planes of one bundle inflate together');
  },
  async browser_display_drops_are_separate_from_camera_counts() {
    const h = harness();
    h.R.display.coalesced = 4; h.R.display.unpainted = 2;
    h.R.observeNotifications({ event_notifications_dropped: 0, display_frames_omitted: 7 });
    const text = h.node('#streamNotice').textContent;
    assert.match(text, /7 display frames skipped by Studio before sending/);
    assert.match(text, /4 display messages replaced in this browser before decoding/);
    assert.match(text, /2 decoded pictures replaced before drawing/);
    assert.match(text, /Camera and recording event counts are separate/);
    assert.equal(h.R.notificationDrops, 0, 'display skips are not notification loss');
    h.R.observeNotifications({ event_notifications_dropped: 0, display_frames_omitted: 9 });
    assert.equal(h.R.serverDisplayOmitted, 9, 'cumulative server counters are not summed repeatedly');
  },
};
(async () => {
  const names = process.argv[2] === 'all' ? Object.keys(cases) : [process.argv[2]];
  for (const name of names) { assert(Object.hasOwn(cases, name), 'unknown case ' + name); await cases[name](); console.log('PASS ' + name); }
})().catch(e => { console.error(e.stack); process.exitCode = 1; });
