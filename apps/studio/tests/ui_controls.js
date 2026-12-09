'use strict';
// Execute the handlers embedded in each production page; the browser suite checks visibility.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const web = process.argv[3] || path.join(__dirname, '..', 'web');

function functionSource(source, name, required = true) {
  const start = source.search(new RegExp('^function ' + name + '\\(', 'm'));
  if (start < 0) {
    assert(!required, 'production page needs the ' + name + ' handler');
    return '';
  }
  const lineEnd = source.indexOf('\n', start);
  const end = source.slice(start, lineEnd).endsWith('}') ? lineEnd : source.indexOf('\n}', start) + 2;
  assert(end > start, 'handler ends: ' + name);
  return source.slice(start, end);
}

function harness(page) {
  const source = fs.readFileSync(path.join(web, page), 'utf8').replace(/\r\n/g, '\n');
  const nodes = new Map();
  function node(id) {
    if (!nodes.has(id)) nodes.set(id, {
      id, dataset: {}, children: [], hidden: false, innerHTML: '',
      setAttribute() {}, removeAttribute() {},
      append(...children) { this.children.push(...children); },
      classList: { toggle() {}, remove() {} },
    });
    return nodes.get(id);
  }
  const rails = ['live', 'views', 'recordings', 'snapshots', 'settings'].map(screen => Object.assign(node('rail-' + screen), { dataset: { screen } }));
  const S = { screen: 'replay', view: { mode: 'off', tool: 'pan' } };
  const clip = { id: 'fixture', name: 'file.raw', kind: 'file', dur: 10000, events: 100, peak: 3, snapId: null };
  const V = { mode: 'clip', playing: true, clip, cmp: null, A: null, B: null, loop: false, speed: 0.5, t: 20 };
  const noop = () => {};
  const ctx = {
    S, V, console, document: { body: node('body') },
    $: selector => node(selector), $$: selector => selector === '#rail .ri' ? rails : [],
    isProjected: mode => ['spacetime', 'voxel'].includes(mode),
    syncPanes: noop, syncTools: noop, saveState: noop, closeMenu: noop, v3Close: noop, syncInspBtn: noop,
    renderSettings: noop, renderClips: noop, renderSnaps: noop, syncTransport: noop,
    requestAnimationFrame: fn => fn(), paneA: { resize: noop }, paneB: { resize: noop }, layoutDock: noop,
    VW: { enter: noop }, setText: noop, kindLabel: x => x, fmtDur: x => x, fmtRateS: x => x,
    setSpeed: speed => { V.speed = speed; }, setCompareUI: noop,
    h: (tag, attrs, ...children) => Object.assign({ tag, children }, attrs), ic: x => x,
  };
  vm.createContext(ctx);
  for (const name of ['go', 'setMode', 'defaultView', 'closeSettings']) {
    vm.runInContext(functionSource(source, name, name === 'go' || name === 'setMode'), ctx);
  }
  const railBinding = source.split('\n').find(line => line.includes("$$('#rail .ri').forEach(b => b.onclick"));
  assert(railBinding, 'production rail callbacks are present');
  vm.runInContext(railBinding, ctx);
  return { source, ctx, S, V, node, rails, clip };
}

function preserved(h, before) {
  assert.equal(h.V.playing, before.playing, 'closing a panel must not change Play/Pause');
  assert.equal(h.V.mode, before.mode, 'closing a panel must keep the current source');
  assert.equal(h.V.clip, before.clip, 'the same file remains open');
  assert.equal(h.V.speed, before.speed, 'the selected playback speed remains');
  assert.equal(h.V.t, before.t, 'the panel action does not seek');
}

const cases = {
  default_view() {
    for (const page of ['index.html', 'classic.html']) {
      const h = harness(page);
      assert(/id="defaultView"/.test(h.source), page + ': direct return control in the main picture');
      assert(/id="vwDefaultView"/.test(h.source), page + ': direct return control in All views');
      const binding = h.source.split('\n').find(line => line.includes("$('#defaultView').onclick"));
      assert(binding, page + ': the visible controls have real click callbacks');
      vm.runInContext(binding, h.ctx);
      for (const source of ['live', 'ring', 'clip']) for (const playing of [false, true]) {
        for (const mode of ['polarity', 'surface', 'count', 'on', 'off', 'motion', 'rhythm', 'spacetime', 'voxel']) {
          for (const id of ['#defaultView', '#vwDefaultView']) {
            h.V.mode = source; h.V.playing = playing; h.V.clip = source === 'clip' ? h.clip : null;
            h.S.screen = id === '#vwDefaultView' ? 'views' : source === 'clip' ? 'replay' : 'live';
            h.S.view.mode = mode;
            const before = { ...h.V };
            h.node(id).onclick();
            assert.equal(h.S.view.mode, 'polarity', page + ': default uses both polarities');
            assert.equal(h.S.screen, source === 'clip' ? 'replay' : 'live', page + ': returns to the source picture');
            preserved(h, before);
          }
        }
      }
    }
  },
  settings_close() {
    for (const page of ['index.html', 'classic.html']) {
      const h = harness(page);
      for (const source of ['live', 'ring', 'clip']) for (const playing of [false, true]) {
        h.V.mode = source; h.V.playing = playing; h.V.clip = source === 'clip' ? h.clip : null;
        h.S.screen = source === 'clip' ? 'replay' : 'live';
        const before = { ...h.V };
        const settings = h.rails.find(b => b.dataset.screen === 'settings');
        settings.onclick();
        assert.equal(h.S.screen, 'settings', page + ': first rail click opens Settings');
        preserved(h, before);
        settings.onclick();
        assert.equal(h.S.screen, source === 'clip' ? 'replay' : 'live', page + ': second rail click closes Settings');
        preserved(h, before);

        settings.onclick();
        const header = h.source.split('\n').find(line => line.includes("class: 'settings-head'"));
        assert(header, page + ': Settings offers a close control');
        h.ctx.sp = { append: value => { h.ctx.header = value; } };
        vm.runInContext(header, h.ctx);
        const close = h.ctx.header.children.find(child => child && child['aria-label'] === 'Close settings');
        assert(close && typeof close.onclick === 'function', page + ': Close settings has a click callback');
        close.onclick();
        assert.equal(h.S.screen, source === 'clip' ? 'replay' : 'live', page + ': Close settings returns to the picture');
        preserved(h, before);
      }
    }
  },
};

const selected = process.argv[2];
assert(cases[selected], 'name a UI behavior check: ' + Object.keys(cases).join(', '));
cases[selected]();
console.log('PASS ' + selected);
