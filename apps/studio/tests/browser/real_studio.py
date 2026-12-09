"""Browser suite for the real Studio (plus the noise filter checks): the page served by the Studio server, file mode or live camera.

usage: python real_studio.py BASE_URL OUT_DIR file|live [--classic] [--shots] [--quick]
The calm page at / by default; --classic runs the same checks on the classic layout at /classic.
Prints PASS/FAIL lines, writes OUT_DIR/results.json, and with --shots the screenshots of every page at 1920, 1280, 390.
The live run changes sensor biases for a few seconds and restores them, records a short clip, saves the last 5 s, and
deletes the clips it made.
"""
import json, sys, time, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
from observations import INSTR as OBSERVE, launch_browser, settle, until, next_frame, wait_value

BASE, OUT, MODE = sys.argv[1].rstrip('/'), Path(sys.argv[2]), sys.argv[3]
SHOTS, QUICK = '--shots' in sys.argv, '--quick' in sys.argv
CALM = '--classic' not in sys.argv
PATH = '/' if CALM else '/classic'
TAG = MODE + ('' if CALM else '_classic')
OUT.mkdir(parents=True, exist_ok=True)
LIVE = MODE == 'live'
res, logs = [], []


# a live failure dumps the page's command log (each command's send and reply times, frame arrival gaps) for diagnosis
INSTR = """(() => { const L = window.__cl = { cmds: [], gaps: [], last: 0 }, s0 = WebSocket.prototype.send;
  WebSocket.prototype.send = function (d) { if (!this.__cl) { this.__cl = 1; this.addEventListener('message', e => { const t = performance.now();
      if (typeof e.data === 'string') { if (e.data.indexOf('"t":"reply"') > 0) { try { const m = JSON.parse(e.data), c = L.cmds.find(c => c.id === m.id && c.rep == null); if (c) { c.rep = Math.round(t - c.sent); c.ok = m.ok; c.err = m.ok ? undefined : (m.error || {}).message; } } catch (x) {} } }
      else { if (L.last && t - L.last > 400) L.gaps.push([Math.round(L.last), Math.round(t - L.last)]); L.last = t; } }); }
    if (typeof d === 'string' && d.indexOf('"t":"cmd"') > 0) { try { const m = JSON.parse(d); L.cmds.push({ id: m.id, op: m.op, args: JSON.stringify(m.args).slice(0, 120), sent: Math.round(performance.now()) }); if (L.cmds.length > 400) L.cmds.shift(); } catch (x) {} }
    return s0.call(this, d); }; })()"""
fails = [0]


def dump_cmdlog():
    q = globals().get('pg')
    if not LIVE or q is None or fails[0] > 6:
        return
    fails[0] += 1
    try:
        (OUT / f'cmdlog_{TAG}.json').write_text(json.dumps(q.evaluate('() => window.__cl'), indent=0))
    except Exception as e:
        print('cmdlog: ' + str(e)[:200], flush=True)


def ok(name, cond, detail=''):
    if not cond:
        dump_cmdlog()
    res.append({'test': name, 'pass': bool(cond), 'detail': detail if isinstance(detail, (int, float, str, bool, type(None))) else json.dumps(detail)[:400]})
    print(('PASS ' if cond else 'FAIL ') + name + ('  ' + str(detail)[:300] if detail != '' else ''), flush=True)


def api(path, body=None, method=None):
    r = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method=method)
    try:
        return json.load(urllib.request.urlopen(r, timeout=60))
    except urllib.error.HTTPError as e:
        try:
            return json.load(e)
        except Exception:
            return {'status': e.code}


def state():
    return api('/api/v1/state')


def tr():
    return state()['meters']['transport']


def reach(read, predicate, timeout=10):
    # The first reading that meets the requirement, or the last one read: a rate needs time to settle, never forever.
    end = time.monotonic() + timeout
    value = read()
    while not predicate(value) and time.monotonic() < end:
        time.sleep(0.1)
        value = read()
    return value


def page(b, w=1920, h=1080, q=''):
    pg = b.new_page(viewport={'width': w, 'height': h})
    pg.add_init_script(INSTR + ';\n' + OBSERVE)
    pg.on('console', lambda m: logs.append((m.type, m.text)) if m.type in ('error',) else None)
    pg.on('pageerror', lambda e: logs.append(('pageerror', str(e))))
    pg.goto(BASE + PATH + ('?' + q if q else ''))
    pg.wait_for_selector('body[data-real="1"]', timeout=20000)
    settle(pg, lists=True)
    pg.wait_for_function("() => REAL.frame && paneA._rseq === REAL.frame.seq", timeout=30000)
    return pg


LIT = """sel => { const c = document.querySelector(sel); if (!c || !c.width) return -1; const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; const r0 = d[0], g0 = d[1], b0 = d[2];
  for (let i = 0; i < d.length; i += 4) if (Math.abs(d[i] - r0) + Math.abs(d[i + 1] - g0) + Math.abs(d[i + 2] - b0) > 40) n++; return n / (d.length / 4); }"""
TILE_LITS = """() => Object.fromEntries(Object.entries(VW.tiles).map(([k, t]) => [k, t.cv.map(c => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 90) n++; return +(n / (d.length / 4)).toFixed(4); })]))"""


def lit_picture(pg):
    return until(pg, "sel => { const v = (" + LIT + ")(sel); return v > 0.001 ? v : null; }", arg='#paneA canvas')


def btn(pg, sel):
    # the calm page keeps speed and loop buttons in small panels: the button itself is pressed, the panels are checked by calm_checks.py
    if CALM:
        pg.evaluate('s => document.querySelector(s).click()', sel)
    else:
        pg.click(sel)


def wait_until(pg, js, t=30000):
    return until(pg, js, t)


def observed_seek(pg, after_id):
    # A reply precedes some meter updates; observe this gesture's wire goal.
    pg.wait_for_function("""after => {
        const seek = window.__cl.cmds.find(c => c.id > after && c.op === 'player.seek');
        if (!seek || seek.ok !== true) return false;
        const goal = JSON.parse(seek.args).t_us, actual = REAL.st();
        return Number.isSafeInteger(goal) && !actual.playing && actual.t_us === goal;
    }""", arg=after_id, timeout=30000)


def align_cursor(pg):
    pg.wait_for_function("() => !REAL.held('t') && !REAL.st().playing && Math.abs(REAL.toUs(V.t) - REAL.st().t_us) < 1", timeout=30000)


def step_keys(pg, *keys):
    for key in keys:
        pg.keyboard.press(key)
        settle(pg, lists=True)
        align_cursor(pg)


def interior_cursor(pg):
    # Step-distance checks need room before the end; where a playing file was
    # paused depends on scheduling. Set up an interior point through UI intent.
    pg.evaluate("() => { V.t = V.clip.dur / 2; }")
    settle(pg, lists=True)
    align_cursor(pg)


def clips():
    # the list is heavy work: while a recording is finalized or a clip opens, Studio answers busy at once
    for _ in range(40):
        r = api('/api/v1/clips')
        if 'clips' in r:
            return r['clips']
        time.sleep(0.5)
    raise RuntimeError(f'the clip list stayed unavailable: {r}')


def wait_clip(cid, t=60):
    end = time.monotonic() + t
    while time.monotonic() < end:
        c = [x for x in clips() if x['id'] == cid and x.get('status') == 'complete']
        if c:
            return c[0]
        time.sleep(1)
    return None


if LIVE:
    # Observe stream state; no startup duration is a performance requirement.
    wait_value(state, lambda s: s['meters']['source']['state'] == 'streaming', 90)
    ok('the camera streams', state()['meters']['source']['state'] == 'streaming', state()['meters']['source'])

with sync_playwright() as p:
    b = launch_browser(p)
    pg = page(b)
    html = pg.evaluate('() => document.documentElement.outerHTML')
    ok('page carries no internal distribution name', 'event_vision_sdk' not in html.lower())
    ok('connected to the server', pg.evaluate('() => REAL.connected && REAL.on'))
    s0 = pg.evaluate('() => REAL.frame && REAL.frame.seq'); s1 = next_frame(pg, s0)
    ok('display frames keep coming', s0 is not None and s1 != s0, [s0, s1])
    st = reach(state, lambda s: s['meters']['fps'] >= 55)
    ok('server renders at 60 fps', st['meters']['fps'] >= 55, st['meters']['fps'])
    if not LIVE:
        ok('a file opens in Replay', pg.evaluate("() => S.screen === 'replay' && V.mode === 'clip'"), pg.evaluate('() => [S.screen, V.mode]'))
    else:
        ok('live view shows Live', pg.evaluate("() => V.mode === 'live' && S.screen === 'live'"))
    next_frame(pg)
    lit = lit_picture(pg); ok('picture has lit pixels', lit > 0.001, lit)

    # render settings follow the page
    for key, mode in (('2', 'time_surface'), ('3', 'count'), ('1', 'polarity')):
        pg.keyboard.press(key); settle(pg, lists=True)
        ok(f'render mode key {key} reaches the server', state()['render']['mode'] == mode, state()['render']['mode'])
    pg.evaluate("() => { S.view.W = 1; syncPanes(); }"); settle(pg, lists=True)
    ok('1 ms window reaches the server', state()['render']['window_us'] == 1000, state()['render']['window_us'])
    for xm in ('motion', 'rhythm', 'spacetime', 'voxel'):
        pg.evaluate(f"() => setMode('{xm}')"); settle(pg, lists=True)
        # a reconnect (the page's watchdog) clears the frame for a moment: wait for the next one
        wait_until(pg, '() => REAL.frame && REAL.frame.mode === ' + str({'motion': 4, 'rhythm': 5, 'spacetime': 6, 'voxel': 7}[xm]) + ' && paneA._rseq === REAL.frame.seq', 30000)
        f = pg.evaluate('() => REAL.frame ? { mode: REAL.frame.mode, w: REAL.frame.w, h: REAL.frame.h } : null')
        ok(f'main view in {xm} comes from the server', state()['render']['mode'] == xm and (f or {}).get('mode') == {'motion': 4, 'rhythm': 5, 'spacetime': 6, 'voxel': 7}[xm], f)
    pg.evaluate("() => { setMode('polarity'); S.view.W = 10; syncPanes(); }"); settle(pg, lists=True)

    # transport
    if LIVE:
        pg.keyboard.press(' '); settle(pg, lists=True)
        t = tr(); ok('pause freezes on the replay buffer', t['mode'] == 'ring' and not t['playing'], {k: t[k] for k in ('mode', 'playing')})
        align_cursor(pg)
        t0 = tr()['t_us']; step_keys(pg, 'ArrowLeft')
        ok('step back moves one window', abs((tr()['t_us'] - t0) + 10000) < 1500, tr()['t_us'] - t0)
        # paused, a speed pick only sets the speed (as the demo page); Play then replays at that speed
        btn(pg, '#spTicks button[data-v="0.1"]'); settle(pg, lists=True); pg.keyboard.press(' '); settle(pg, lists=True)
        t = reach(tr, lambda t: t['playing'] and 0.07 < t['speed_eff'] < 0.13); ok('slow motion replays the buffer at 1/10', t['mode'] == 'ring' and abs(t['speed'] - 0.1) < 1e-6 and t['playing'] and 0.07 < t['speed_eff'] < 0.13, {k: t[k] for k in ('mode', 'speed', 'speed_eff', 'playing')})
        pg.keyboard.press('Escape'); settle(pg, lists=True)
        ok('Esc goes back to live', tr()['mode'] == 'live' and pg.evaluate("() => V.mode") == 'live')
    else:
        pg.keyboard.press(' '); settle(pg, lists=True)
        t = tr(); ok('pause stops the file', not t['playing'], t['playing'])
        align_cursor(pg)
        interior_cursor(pg)
        t0 = tr()['t_us']; step_keys(pg, 'ArrowRight', 'ArrowRight')
        ok('two steps move two windows', abs((tr()['t_us'] - t0) - 20000) < 1500, tr()['t_us'] - t0)
        seek_before = pg.evaluate('() => window.__cl.cmds.reduce((id, c) => Math.max(id, c.id), 0)')
        bb = pg.locator('#tlCanvas').bounding_box(); pg.mouse.click(bb['x'] + bb['width'] * 0.25, bb['y'] + bb['height'] / 2); settle(pg, lists=True)
        observed_seek(pg, seek_before)
        t = tr(); frac = (t['t_us'] - t['t0_us']) / max(1, t['t1_us'] - t['t0_us'])
        ok('a click on the timeline seeks there', abs(frac - 0.25) < 0.03, round(frac, 3))
        btn(pg, '#spTicks button[data-v="0.01"]'); pg.keyboard.press(' '); settle(pg, lists=True)
        t = reach(tr, lambda t: t['playing'] and 0.007 < t['speed_eff'] < 0.013); ok('1/100 speed is real', abs(t['speed'] - 0.01) < 1e-6 and t['playing'] and 0.007 < t['speed_eff'] < 0.013, {k: t[k] for k in ('speed', 'speed_eff')})
        btn(pg, '#spTicks button[data-v="10"]'); settle(pg, lists=True)
        t = reach(tr, lambda t: t['speed_eff'] > 5); ok('10x speed is real', t['speed'] == 10 and t['speed_eff'] > 5, {k: t[k] for k in ('speed', 'speed_eff', 'decimated')})
        btn(pg, '#spReal'); pg.keyboard.press(' '); settle(pg, lists=True)
        align_cursor(pg)
        interior_cursor(pg)
        pg.keyboard.press('['); step_keys(pg, 'ArrowRight', 'ArrowRight', 'ArrowRight'); pg.keyboard.press(']'); pg.keyboard.press('l'); settle(pg, lists=True)
        t = tr(); ok('loop A to B reaches the player', t['looping'] and t['loop_ab'] and t['loop_ab'][1] - t['loop_ab'][0] in range(28000, 32001), t['loop_ab'])
        pg.keyboard.press('l'); btn(pg, '#tClr'); pg.keyboard.press(' '); settle(pg, lists=True)

    # Representations page
    pg.keyboard.press('v'); settle(pg, lists=True)
    ok('Views page subscribes to tiles', state()['meters']['views_clients'] >= 1)
    wait_until(pg, '() => REAL.tiles && Object.keys(REAL.tiles.tiles).length === 8 && REAL.tilesSeen === REAL.tiles.seq'); n = pg.evaluate('() => REAL.tiles ? Object.keys(REAL.tiles.tiles).length : 0'); ok('8 server tiles arrive', n == 8, n)
    lits = until(pg, "live => { const lits = (" + TILE_LITS + ")(); const vs = Object.values(lits).flat(); return vs.length === 8 && (vs.every(v => v > 0.0005) || (live && vs.filter(v => v > 0).length >= 6)) ? lits : null; }", arg=LIVE)
    ok('every tile shows events', bool(lits), lits)
    vbefore = state()['views']['count_window_us']
    # step down, or up when already at the lowest value (the setting is remembered between runs)
    pg.evaluate("() => { const bs = document.querySelectorAll('#vwGrid .rep[data-k=count] .rset button'); (bs[0].disabled ? bs[bs.length - 1] : bs[0]).click(); }"); settle(pg, lists=True)
    want = pg.evaluate('() => S.views.count * 1000'); got = state()['views']['count_window_us']
    ok('a tile setting reaches the server', got == want and got != vbefore, [vbefore, want, got])
    pg.evaluate("() => document.querySelector('#vwGrid .rep[data-k=count] .rset button:first-child').click()"); settle(pg, lists=True)
    nsnap = len(api('/api/v1/snapshots')['snapshots'])
    pg.keyboard.press('s'); settle(pg, lists=True)
    sn = api('/api/v1/snapshots')['snapshots']
    ok('the sheet snapshot is stored on the server', len(sn) == nsnap + 1 and sn[0].get('render', {}).get('mode') == 'views', sn[0].get('render') if sn else None)
    if SHOTS:
        for w, h in ((1920, 1080), (1280, 800)):
            pg.set_viewport_size({'width': w, 'height': h}); settle(pg, lists=True); pg.screenshot(path=str(OUT / f'{TAG}_views_{w}.png'))
        pg.set_viewport_size({'width': 1920, 'height': 1080})
    pg.keyboard.press('v'); settle(pg, lists=True)
    ok('leaving Views unsubscribes', state()['meters']['views_clients'] == 0)

    # snapshots
    pg.keyboard.press('s'); settle(pg, lists=True)
    sn = api('/api/v1/snapshots')['snapshots']
    ok('a snapshot of the main view is stored', len(sn) >= nsnap + 2 and sn[0].get('render', {}).get('mode') == 'polarity', sn[0].get('id') if sn else None)
    png = urllib.request.urlopen(BASE + '/api/v1/snapshots/' + sn[0]['id'] + '.png').read()
    ok('its PNG downloads', png[:8] == b'\x89PNG\r\n\x1a\n', len(png))
    pg.click('#rail .ri[data-screen="snapshots"]'); settle(pg, lists=True)
    ng = pg.evaluate("() => document.querySelectorAll('#snapGal .snap').length")
    ok('the gallery lists the server files', ng == len(sn), [ng, len(sn), pg.evaluate("() => [...document.querySelectorAll('.toast')].map(t => t.innerText)")])
    if SHOTS:
        pg.screenshot(path=str(OUT / f'{TAG}_snapshots_1920.png'))
    pg.locator('#snapGal .snap').first.hover(); pg.locator('#snapGal .snap .hov .ibtn').nth(2).click(); settle(pg, lists=True)
    ok('delete asks first', pg.evaluate("() => !!document.querySelector('.scrim [data-confirm]')"))
    pg.click('.scrim [data-confirm]'); settle(pg, lists=True)
    ok('the snapshot is deleted on the server', len(api('/api/v1/snapshots')['snapshots']) == len(sn) - 1)

    # recordings
    made = []
    if LIVE:
        pg.click('#rail .ri[data-screen="live"]'); settle(pg, lists=True)
        pg.keyboard.press('r'); settle(pg, lists=True); rec_on = state()['meters'].get('building'); received = state()['meters']['stats']['events_total']; wait_value(state, lambda s: s['meters']['stats']['events_total'] > received); pg.keyboard.press('r'); settle(pg, lists=True)
        toasts = pg.evaluate("() => [...document.querySelectorAll('.toast')].map(t => t.innerText)")
        cid = state()['meters']['building'] or []
        pg.click('#btnSave'); settle(pg, lists=True)
        end = time.monotonic() + 40
        while time.monotonic() < end:
            cs = [c for c in clips() if c.get('status') == 'complete' and c['kind'] in ('manual', 'last')]
            if len([c for c in cs if c['created_utc'] > st['utc']]) >= 2:
                break
            time.sleep(1)
        new = [c for c in clips() if c.get('created_utc', '') > st['utc'] and c['kind'] in ('manual', 'last')]
        ok('Record and Save last make two clips', len(new) >= 2, [(c['name'], c.get('status')) for c in new] + ([] if len(new) >= 2 else [{'building_while_recording': rec_on, 'toasts': toasts + pg.evaluate("() => [...document.querySelectorAll('.toast')].map(t => t.innerText)"), 'scrim': pg.evaluate("() => !!document.querySelector('.scrim')"), 'focus': pg.evaluate("() => document.activeElement && (document.activeElement.tagName + '#' + document.activeElement.id)"), 'clips': [(c['name'], c.get('status'), c.get('kind'), c.get('created_utc')) for c in clips()][:6], 'since': st['utc']}]))
        for c in new:
            made.append(c['id'])
            v = api('/api/v1/clips/' + c['id'] + '/verify')
            ok(f"{c['kind']} clip reads back exactly", v.get('match') is True, {k: v.get('read_back', {}).get(k) for k in ('events', 'hash')})
            # independent of the writer: the archive read with the SDK's reader against the session's ledger lane
            vi = api('/api/v1/clips/' + c['id'] + '/verify?independent=1')
            ok(f"{c['kind']} clip holds every packet and event the sensor sent", vi.get('match') is True and (vi.get('archive') or {}).get('events', 0) > 0,
               {k: vi.get(k) for k in ('first_seq', 'last_seq', 'archive', 'lane', 'missing_on_archive', 'missing_on_lane', 'different_sequences')})
            meta = api('/api/v1/clips/' + c['id'] + '/download?part=meta'); sm = meta.get('sensor') or {}
            ok(f"{c['kind']} clip names the sensor mask at its first packet and lists its pixels", sm.get('mask_state') in ('applied', 'cleared') and (sm.get('mask') is None or len(sm['mask'].get('xy', [])) == sm['mask'].get('pixels')),
               {'mask_state': sm.get('mask_state'), 'pixels': (sm.get('mask') or {}).get('pixels'), 'changes': len(meta.get('sensor_changes') or [])})
    pg.click('#rail .ri[data-screen="recordings"]'); settle(pg, lists=True)
    rows = pg.evaluate("() => document.querySelectorAll('#recList .clip').length")
    ok('the library lists the server clips', rows == len([c for c in clips() if c.get('status') != 'recording']), rows)
    ok('thumbnails load', wait_until(pg, "() => [...document.querySelectorAll('#recList .clip .th img')].every(i => i.complete && i.naturalWidth > 0)"))
    if SHOTS:
        pg.screenshot(path=str(OUT / f'{TAG}_recordings_1920.png'))
    pg.locator('#recList .clip .acts .ibtn').first.click(); settle(pg, lists=True)
    items = pg.evaluate("() => [...document.querySelectorAll('.menu .mi')].map(e => e.textContent)")
    ok('export offers the real files and marks the rest SIM', any('SDK archive' in i or 'Lossless archive' in i or 'RAW file' in i for i in items) and any('SIM' in i for i in items), items)
    pg.keyboard.press('Escape')
    if LIVE and made:
        pg.locator(f'#recList .clip[data-id="{made[0]}"] .acts .btn.pri').click(); settle(pg, lists=True)
        t = tr(); ok('a recorded clip replays', t['mode'] == 'clip' and t['clip'] and t['clip']['id'] == made[0], t['mode'])
        pg.click('#rBack'); settle(pg, lists=True)
        for cid in made:
            pg.locator(f'#recList .clip[data-id="{cid}"] .acts .ibtn').nth(1).click(); settle(pg, lists=True)
            pg.click('.scrim [data-confirm]'); settle(pg, lists=True)
        ok('clips delete after a confirm', not any(c['id'] in made for c in clips()))

    # settings
    pg.click('#rail .ri[data-screen="settings"]'); settle(pg, lists=True)
    marks = pg.evaluate("() => [...document.querySelectorAll('#spanel .sec h4')].map(h => h.textContent)")
    SIMSEC, BIAS = (('Part of the sensor',), 'Sensitivity') if CALM else (('Region', 'Anti'), 'Biases')
    ok('simulated settings carry a mark', any('SIM' in m for m in marks if m.startswith(SIMSEC)), marks)
    if LIVE:
        ok('biases are real on the camera', not any('SIM' in m for m in marks if m.startswith(BIAS)), marks)
        before = [c['value'] for c in state()['sensor']['controls'] if c['name'] == 'bias_diff_off'][0]
        pg.evaluate("v => { S.settings.bias.diff_off = v; applySettings(true); }", 19); settle(pg, lists=True)
        mid = [c['value'] for c in state()['sensor']['controls'] if c['name'] == 'bias_diff_off'][0]
        pg.evaluate("v => { S.settings.bias.diff_off = v; applySettings(true); }", before); settle(pg, lists=True)
        after = [c['value'] for c in state()['sensor']['controls'] if c['name'] == 'bias_diff_off'][0]
        ok('a bias set in Settings reaches the driver and back', mid == 19 and after == before, [before, mid, after])
    else:
        ok('sensor settings say camera only', any('camera only' in m.lower() for m in marks if m.startswith(BIAS)), marks)
    # the noise filter: its section is real, a choice reaches the server, the ledger says what it hides
    if CALM:
        pg.evaluate("() => { SET_TAB = 'noise'; renderSettings(); }"); settle(pg, lists=True)
        CH, MASK, HINT, LEARN = '#spanel .noisectl .nrad', '#nzSensorLine', '#nzOnSensor .hint', '#nzOnSensor button'
        labels = pg.evaluate("() => [...document.querySelectorAll('#spanel .noisectl .nrad b')].map(b => b.textContent)")
        sim = pg.evaluate("() => [...document.querySelectorAll('#spanel .sec')].some(x => /Noise in the picture|Stuck pixels/.test(x.querySelector('h4').textContent) && x.querySelector('.simk'))")
    else:
        pg.locator('#spanel .tabs button').nth(1).click(); settle(pg, lists=True)
        CH, MASK, HINT, LEARN = '#nzSec .seg button', '#nzMask', '#nzHint', '#nzLearn button'
        labels = pg.evaluate("() => [...document.querySelectorAll('#nzSec .seg button')].map(b => b.textContent)")
        sim = pg.evaluate("() => !!document.querySelector('#nzSec .simk')")
    ok('the noise filter section is real', labels == ['Clean', 'Max clean', 'Show everything'] and not sim, labels)
    ok('Clean is the default', state()['noise']['mode'] == 'clean', state()['noise']['mode'])
    pg.locator(CH).nth(1).click(); settle(pg, lists=True)
    ok('Max clean reaches the server', state()['noise']['mode'] == 'max', state()['noise']['mode'])
    settle(pg, lists=True)
    ok('the filter hides events in the picture', 0 < state()['meters']['ledger'].get('filtered_display', 0), state()['meters']['ledger'].get('filtered_display'))
    pg.locator(CH).nth(0).click(); settle(pg, lists=True)
    ok('Clean comes back', state()['noise']['mode'] == 'clean', state()['noise']['mode'])
    if LIVE:
        # the three choices change only the picture; Mute stuck pixels is the sensor's own switch
        has = state()['noise'].get('mask') is not None
        held = "'applied'" if has else "'cleared'"
        st1 = wait_until(pg, "() => REAL.nz() && REAL.nz().sensor && REAL.nz().sensor.state === " + held, 8000)
        txt = pg.evaluate("a => document.querySelector(a).textContent", MASK)
        ok('the sensor confirms the mask and the page says the stuck pixels are off at the sensor', st1 and (not has or ('off at the sensor' in txt and 'list them' in txt)), txt)
        rev0 = state()['noise']['sensor'].get('rev')
        pg.locator(CH).nth(2).click()
        al = wait_until(pg, "() => REAL.nz().mode === 'all'", 8000); settle(pg, lists=True)
        s2 = state()['noise']['sensor']
        ok('Show everything leaves the sensor as it was (same write, same state)', al and s2.get('state') == held.strip("'") and s2.get('rev') == rev0, [s2.get('state'), s2.get('rev'), rev0])
        pg.locator(CH).nth(0).click(); wait_until(pg, "() => REAL.nz().mode === 'clean'", 8000); settle(pg, lists=True)
        ok('Clean leaves the sensor as it was too', state()['noise']['sensor'].get('rev') == rev0, [state()['noise']['sensor'].get('rev'), rev0])
        if has:
            pg.locator('#nzMute').click()
            off = wait_until(pg, "() => REAL.nz().mute === false && REAL.nz().sensor.state === 'cleared'", 8000)
            # the line is redrawn at the next meters the page shows (a live run once read it in between)
            wait_until(pg, "() => document.querySelector('" + MASK + "').textContent.includes('not muted at the sensor')", 3000)
            txt = pg.evaluate("a => document.querySelector(a).textContent", MASK)
            ok('Mute stuck pixels off: every pixel sends, and the page says so', off and 'not muted at the sensor' in txt, [state()['noise']['sensor'].get('state'), txt])
            pg.locator('#nzMute').click()
            ok('Mute stuck pixels on: the mask is on the sensor again', wait_until(pg, "() => REAL.nz().mute === true && REAL.nz().sensor.state === 'applied'", 8000), state()['noise']['sensor'].get('state'))
    ok('the ledger says the filter is for display only', 'display only' in (state()['meters']['ledger'].get('display_line') or ''), state()['meters']['ledger'].get('display_line'))
    lb = pg.evaluate("s => { const b = [...document.querySelectorAll(s)].find(x => /Learn/.test(x.textContent)); return b ? [b.textContent, b.disabled] : null; }", LEARN)
    ok('Learn noise is offered' + ('' if LIVE else ' and needs the camera'), lb is not None and (LIVE or lb[1] is True), lb)
    if SHOTS:
        pg.screenshot(path=str(OUT / f'{TAG}_settings1_1920.png'))
        pg.set_viewport_size({'width': 390, 'height': 844}); settle(pg, lists=True)
        pg.screenshot(path=str(OUT / f'{TAG}_settings1_390.png'), full_page=True)
        pg.set_viewport_size({'width': 1920, 'height': 1080}); settle(pg, lists=True)
    if SHOTS:
        for tab in range(4):
            pg.locator('#spanel .tabs button').nth(tab).click(); settle(pg, lists=True)
            if tab in (0, 3):
                pg.screenshot(path=str(OUT / f'{TAG}_settings{tab}_1920.png'))
    if not LIVE:
        ok('Record is off for a file', pg.evaluate("() => document.querySelector('#btnRec').disabled"))
    pg.close()

    if SHOTS:
        for w, h in ((1920, 1080), (1280, 800), (390, 844)):
            q = page(b, w, h)
            settle(q, lists=True); q.screenshot(path=str(OUT / f'{TAG}_main_{w}.png'))
            for scr in ('views', 'recordings', 'snapshots', 'settings'):
                q.evaluate(f"() => go('{scr}')"); settle(q, lists=True)
                if w != 1920 or scr not in ('views', 'recordings', 'snapshots'):
                    q.screenshot(path=str(OUT / f'{TAG}_{scr}_{w}.png'))
            q.close()

    # deflate for Wi-Fi viewers
    q = page(b, q='zip=1')
    q.wait_for_function("() => window.__observed.deflated.length > 0", timeout=30000)
    next_frame(q)
    z = q.evaluate("() => window.__observed.deflated[0]")
    ok('deflated frames for remote viewers', z['bytes'] > 40 and z['bytes'] < 102440, z)
    ok('the picture still paints from deflated frames', lit_picture(q) > 0.001)
    q.close()
    b.close()

errs = [l for l in logs if l[0] == 'pageerror' or 'Uncaught' in l[1]]
ok('no page errors', not errs, errs[:3])
(OUT / f'results_{TAG}.json').write_text(json.dumps({'base': BASE, 'page': PATH, 'mode': MODE, 'passed': sum(r['pass'] for r in res), 'total': len(res), 'results': res, 'console_errors': logs[:20]}, indent=1))
print(f"{sum(r['pass'] for r in res)}/{len(res)} passed")

sys.exit(1 if any(not r['pass'] for r in res) else 0)
