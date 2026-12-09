"""State/event barriers for the real-browser smoke suites.

Timeouts bound a missing event; elapsed time and arrival rate never decide success.
The application clocks and browser scheduling run normally.
"""
import os
import time

from playwright.sync_api import TimeoutError as BrowserTimeout


def launch_browser(playwright):
    engine = os.environ.get('STUDIO_BROWSER', 'chromium')
    if engine not in ('chromium', 'firefox', 'webkit'):
        raise ValueError(f'unknown STUDIO_BROWSER: {engine}')
    return getattr(playwright, engine).launch(headless=True)


INSTR = """(() => {
  window.__observed = { meters: 0, frames: 0, deflated: [], fetches: 0, cmds: 0, settled: -1 };
  const send = WebSocket.prototype.send;
  WebSocket.prototype.send = function (...args) {
    if (!this.__observed) {
      this.__observed = true;
      this.addEventListener('message', e => {
        const o = window.__observed;
        if (typeof e.data === 'string') {
          try { if (JSON.parse(e.data).t === 'meters') o.meters++; } catch (_) {}
        } else if (e.data instanceof ArrayBuffer && e.data.byteLength >= 40) {
          const d = new DataView(e.data);
          if (d.getUint8(0) === 1) {
            o.frames++;
            if (d.getUint8(3) === 1) o.deflated.push({ seq: d.getUint32(4, true), bytes: e.data.byteLength });
          }
        }
      });
    }
    try { if (JSON.parse(args[0]).t === 'cmd') window.__observed.cmds++; } catch (_) {}
    return send.apply(this, args);
  };
  const fetch = window.fetch;
  window.fetch = function (...args) {
    window.__observed.fetches++;
    return fetch.apply(this, args).then(async r => {
      try { await r.clone().arrayBuffer(); } finally { window.__observed.fetches--; }
      return r;
    }, e => { window.__observed.fetches--; throw e; });
  };
})()"""


def until(page, expression, timeout=30000, arg=None):
    """Return the actual satisfying value, or false for an assertion to report."""
    try:
        value = page.wait_for_function(expression, arg=arg, timeout=timeout)
        return value.json_value()
    except BrowserTimeout:
        return False


def settle(page, lists=False):
    """Run UI intent on RAF, await command replies, then observe fresh meters.

    A fresh meters message after replies is the server observation barrier. Lists
    are reloaded explicitly when the caller observes a library, bypassing only
    the page's refresh debounce, and all HTTP bodies finish before the next RAF.
    """
    tick = page.evaluate("() => M.lastMeter")
    page.evaluate("async () => { await new Promise(requestAnimationFrame); await new Promise(requestAnimationFrame); }")
    # syncSettings is driven by the application's meter RAF, while slider writes
    # have their own debounce. Observe both crossing their real completion seam.
    page.wait_for_function("n => M.lastMeter !== n", arg=tick, timeout=30000)
    page.wait_for_function("() => Object.keys(REAL.dirtyAt).length === 0", timeout=30000)
    page.wait_for_function("() => typeof REAL !== 'undefined' && REAL.connected && Object.keys(REAL.pending).length === 0", timeout=30000)
    mark, changed = page.evaluate("() => { const o = window.__observed; return [o.meters, o.cmds !== o.settled]; }")
    if changed:
        page.wait_for_function("n => window.__observed.meters > n", arg=mark, timeout=30000)
        page.evaluate("() => window.__observed.settled = window.__observed.cmds")
    if lists and page.evaluate("() => ['recordings', 'snapshots'].includes(S.screen)"):
        page.evaluate("() => { clearTimeout(REAL.listTimer); REAL.loadLists(); }")
    page.wait_for_function("() => window.__observed.fetches === 0", timeout=30000)
    page.evaluate("async () => { await REAL.q; await new Promise(requestAnimationFrame); await new Promise(requestAnimationFrame); }")


def next_frame(page, seq=None):
    if seq is None:
        seq = page.evaluate("() => REAL.frame && REAL.frame.seq")
    page.wait_for_function("n => REAL.frame && REAL.frame.seq !== n && paneA._rseq === REAL.frame.seq", arg=seq, timeout=30000)
    return page.evaluate("() => REAL.frame.seq")


def wait_value(read, predicate, timeout=60):
    """Poll an HTTP-only state with a monotonic hang bound, returning its value."""
    end = time.monotonic() + timeout
    value = read()
    while not predicate(value):
        if time.monotonic() >= end:
            raise AssertionError(f'state did not reach the requested condition: {value!r}')
        time.sleep(0.05)
        value = read()
    return value
