'use strict';
// Execute the production LUT and generated page legend, using each page's real themes.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const web = path.join(__dirname, '..', 'web');
const realSource = fs.readFileSync(path.join(web, 'real.js'), 'utf8');

function section(source, start, end) {
  const a = source.indexOf(start), b = source.indexOf(end, a + start.length);
  assert(a >= 0 && b > a, `production section is missing: ${start}`);
  return source.slice(a, b);
}

let themesChecked = 0;
for (const page of ['index.html', 'classic.html']) {
  const source = fs.readFileSync(path.join(web, page), 'utf8');
  const legend = { innerHTML: '', hidden: false };
  const ctx = {
    location: { protocol: 'file:' }, console, window: {},
    S: { view: { theme: '', mode: 'polarity', W: 1, xp: {} }, layout: { legend: true, tags: true } },
    V: {}, paneA: {}, $: name => { assert.equal(name, '#legendA'); return legend; },
  };
  vm.createContext(ctx);
  const palette = section(source, 'function hexRGB(', 'const SURF_K');
  const legendSource = section(source, 'let legendKey =', '/* ---------- docks:');
  vm.runInContext(palette + '\nglobalThis.themes = THEMES;', ctx, { filename: page });
  vm.runInContext(realSource + '\nglobalThis.real = REAL;', ctx, { filename: 'real.js' });
  vm.runInContext(legendSource, ctx, { filename: page + ':renderLegend' });
  for (const [key, theme] of Object.entries(ctx.themes)) {
    ctx.S.view.theme = key;
    const expected = color => {
      const h = color.replace('#', '');
      const [r, g, b] = [0, 2, 4].map(i => Number.parseInt(h.slice(i, i + 2), 16));
      return ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
    };
    for (const mode of [0, 1, 4, 6, 7]) {
      const lut = ctx.real.lutFor(mode);
      assert.equal(lut[255], expected(theme.on), `POLARITY_LUT_ON ${page}/${key}/mode${mode}`);
      assert.equal(lut[127], expected(theme.off), `POLARITY_LUT_OFF ${page}/${key}/mode${mode}`);
      assert.equal(lut[0], expected(theme.bg), `POLARITY_LUT_BG ${page}/${key}/mode${mode}`);
    }
    vm.runInContext('renderLegend();', ctx);
    const rows = [...legend.innerHTML.matchAll(/style="background:([^";]+)"[^>]*><\/span><span>([^<]+)<\/span>/g)];
    assert.equal(rows.length, 2, `POLARITY_LEGEND_ROWS ${page}/${key}`);
    assert.equal(rows[0][1], theme.on, `POLARITY_LEGEND_ON_COLOR ${page}/${key}`);
    assert.match(rows[0][2], /^ON\b/, `POLARITY_LEGEND_ON_LABEL ${page}/${key}`);
    assert.equal(rows[1][1], theme.off, `POLARITY_LEGEND_OFF_COLOR ${page}/${key}`);
    assert.match(rows[1][2], /^OFF\b/, `POLARITY_LEGEND_OFF_LABEL ${page}/${key}`);
    if (page === 'index.html') {
      assert.match(rows[0][2], /brighter/, `POLARITY_LEGEND_BRIGHTER ${key}`);
      assert.match(rows[1][2], /darker/, `POLARITY_LEGEND_DARKER ${key}`);
    } else {
      assert(rows[0][2].includes(theme.onName), `POLARITY_LEGEND_ON_NAME ${key}`);
      assert(rows[1][2].includes(theme.offName), `POLARITY_LEGEND_OFF_NAME ${key}`);
    }
    themesChecked++;
  }
}
console.log(`POLARITY_THEME_LUT_AND_LEGENDS_OK ${themesChecked} page/theme combinations`);
