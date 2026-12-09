'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(process.argv[2] || path.join(__dirname, '../web/real.js'), 'utf8');
function choice(host, query = '', supported = true) {
  const ctx = { location: { protocol: 'file:', hostname: host }, QS: new URLSearchParams(query) };
  if (supported) ctx.DecompressionStream = function() {};
  vm.createContext(ctx);
  vm.runInContext(source + '\nglobalThis.choice = REAL.wantZip();', ctx);
  return ctx.choice;
}
for (const host of ['localhost', '127.0.0.1', '[::1]', 'pi.local']) {
  assert.equal(choice(host), true, 'SSH tunnel loopback must negotiate compact image planes: ' + host);
  assert.equal(choice(host, '', false), false, 'unsupported browsers retain raw image planes');
  assert.equal(choice(host, 'zip=0'), false, 'explicit diagnostic override is preserved');
  assert.equal(choice(host, 'zip=1'), true);
  assert.equal(choice(host, 'zip=1', false), false);
}
console.log('PASS automatic image compression through loopback tunnels');
