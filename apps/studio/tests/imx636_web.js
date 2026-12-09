'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const web = path.join(__dirname, '..', 'web');
const realSource = fs.readFileSync(path.join(web, 'real.js'), 'utf8');

function harness() {
  const clock = { ms: 0 }, fetches = [];
  const S = { sys: 'normal', screen: 'live', settings: { bias: {}, erc: { on: false, kev: 10 }, stc: { mode: 'off', ms: 0 }, afk: {} }, storage: {}, trig: {} };
  const ctx = { location: { protocol: 'file:', hostname: 'localhost' }, performance: { now: () => clock.ms }, console, S, V: { mode: 'live' },
    BINMS: 100, $: () => null, $$: () => [], setText() {}, setTimeout: () => 1, clearTimeout() {}, document: { body: { dataset: {} } }, window: {},
    renderSettings() {}, toast() {} };
  vm.createContext(ctx);
  vm.runInContext(realSource + '\nglobalThis.R = REAL;', ctx, { filename: 'real.js' });
  const R = ctx.R;
  R.live = true;
  return { R, clock, fetches, ctx };
}

async function polls(answer, revOf) {
  const { R, clock, fetches, ctx } = harness();
  ctx.fetch = url => { fetches.push(clock.ms); return Promise.resolve({ ok: true, json: () => Promise.resolve(answer) }); };
  R.sensorRev = revOf(0); R.adoptSensor(answer);
  for (let tick = 1; tick <= 100; tick++) {
    clock.ms = tick * 100;
    R.syncSensorRev(revOf(tick));
    for (let k = 0; k < 4; k++) await Promise.resolve();
  }
  return fetches;
}

const tests = {
  async an_idle_sensor_without_controls_is_asked_at_most_once_per_5_s() {
    const idle = { controls: [], effective: null, status: 'idle', stc: 'off', stc_ms: 0 };
    const fetches = await polls(idle, tick => tick);
    assert.ok(fetches.length <= 3, 'SENSOR_POLL_MUST_BE_BOUNDED_TO_ONE_PER_5_S: ' + fetches.length + ' requests in 10 s at ' + fetches.join(', ') + ' ms');
    for (let i = 1; i < fetches.length; i++) assert.ok(fetches[i] - fetches[i - 1] >= 5000, 'requests ' + fetches.join(', '));
  },
  async a_sensor_studio_has_no_controls_for_is_not_asked_again() {
    const none = { controls: [], effective: null, status: 'unsupported', stc: 'off', stc_ms: 0, message: 'no controls' };
    const fetches = await polls(none, () => 7);
    assert.equal(fetches.length, 0, 'SENSOR_WITHOUT_CONTROLS_MUST_NOT_BE_POLLED: ' + fetches.join(', '));
  },
  async the_live_label_names_the_sensor_and_its_geometry() {
    const { R } = harness();
    const imx = { kind: 'live', name: 'IMX636', state: 'streaming', geometry: [320, 320], sensor: { name: 'IMX636', format: 'EVT3', geometry: [1280, 720], bin: 4, shown: [320, 180] } };
    assert.equal(R.camName(imx), 'IMX636', 'LIVE_LABEL_MUST_NAME_THE_SENSOR');
    assert.equal(R.camText(imx), '1280 × 720 · EVT 3 · camera, shown 320 × 180 (4×4 bins)');
    const genx = { kind: 'live', name: 'GenX320', state: 'streaming', geometry: [320, 320] };
    assert.equal(R.camName(genx), 'GenX320');
    assert.equal(R.camText(genx), '320 × 320 · EVT 2.1 · camera');
    assert.ok(!/'GenX320, '|'GenX320 camera'/.test(realSource), 'no live label names the GenX320 whatever the source');
  },
};

(async () => {
  const name = process.argv[2], run = name ? [name] : Object.keys(tests);
  for (const n of run) {
    if (!tests[n]) throw new Error('no test ' + n);
    await tests[n]();
    console.log('ok ' + n);
  }
})().catch(e => { console.error(e); process.exit(1); });
