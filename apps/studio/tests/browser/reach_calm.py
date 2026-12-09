"""Calm-page reachability test. For every row of the audit (audit_rows.ROWS) it follows the row's click
path on the calm page with real clicks and keys and checks the function's control or readout is there; for every server
command (audit_rows.CMDS) it clicks the control and checks the page sent that command. Exit 1 when any row fails.

usage: python reach_calm.py BASE_URL OUT_DIR file|live [--page /] [--import FILE.raw] [--snaps N] [--only ID,ID]
Setup through the HTTP API before the page opens: --import adds FILE as reach_copy.raw to the library (a second item to
open, close and replay); --snaps makes the library hold at least N snapshots (201 reaches "Load older snapshots").
File mode: functions that need the camera must be reachable (their control visible; it may be disabled with a reason).
Live mode: they must be enabled and send their command; the test undoes what it changes (record stop, Cancel, Undo,
switches back) and deletes the recording it made.
Writes OUT_DIR/reach_<mode>.json and prints one PASS or FAIL line per row.
"""
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright
from observations import INSTR as OBSERVE, launch_browser, settle, until, wait_value

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_rows import ROWS, CMDS  # noqa: E402

BASE, OUT, MODE = sys.argv[1].rstrip('/'), Path(sys.argv[2]), sys.argv[3]
PAGE = sys.argv[sys.argv.index('--page') + 1] if '--page' in sys.argv else '/'
LIVE = MODE == 'live'
ARG = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
ONLY = set((ARG('--only') or '').split(',')) - {''}
OUT.mkdir(parents=True, exist_ok=True)
T = 4000

# every command the page sends over the WebSocket, and every HTTP DELETE, in order
INSTR = """(() => { window.__ops = []; const s0 = WebSocket.prototype.send;
  WebSocket.prototype.send = function (d) { if (typeof d === 'string' && d.indexOf('"t":"cmd"') > 0) { try { window.__ops.push(JSON.parse(d).op); } catch (e) {} } return s0.call(this, d); };
  const f0 = window.fetch; window.fetch = function (u, o) { if (o && o.method === 'DELETE') window.__ops.push('DELETE ' + String(u).split('?')[0]); return f0.apply(this, arguments); }; })()"""

# live mode: what a command test changes is put back (steps run after the check)
LIVE_PATHS = {
    'render.set': (['click:#modeBtn', 'item:Time surface'], ['click:#modeBtn', 'item:Polarity']),
    'views.subscribe': (['rail:views'], ['rail:live']),
    'views.set': (['rail:views', 'click:#vwGrid [aria-label^="Longer window, Event count"]'], ['click:#vwGrid [aria-label^="Shorter window, Event count"]', 'rail:live']),
    'live.replay': (['rail:live', 'click:#tPlay'], []),
    'live.pause': (['rail:live', 'click:#tLive?', 'click:#tPlay'], []),
    'player.play': (['click:#tPlay'], []),
    'live.play': (['click:#tPlay', 'click:#tPlay'], []),
    'player.seek': (['click:#tPlay?paused', 'click:#tlCanvas'], []),
    'player.step': (['click:#tFwd'], []),
    'player.loop': (['click:#loopBtn', 'click:#tA', 'click:#tFwd', 'click:#tFwd', 'click:#loopBtn', 'click:#tB', 'click:#tLoop'], ['key:Escape', 'click:#loopBtn', 'click:#tClr', 'key:Escape']),
    'player.speed': (['click:#speedBtn', 'click:#spTicks button:nth-child(3)'], []),
    'live.back': (['click:#tLive'], []),
    'snapshot': (['click:#btnSnap'], []),
    'record.start': (['rail:live', 'click:#btnRec'], ['sync']),
    'record.stop': (['click:#btnRec'], ['sync']),
    'clip.save_last': (['click:#btnSave'], ['sync']),
    'player.open': (['rail:recordings', 'rowbtn:rec_|Replay'], ['sync']),
    'player.pause': (['click:#tPlay'], []),
    'player.close': (['click:#rBack', 'rail:live'], []),
    'clip.verify': (['rail:recordings', 'click:#recList .clip .ibtn[aria-label^="Export"]', 'item:Check the archive'], ['sync']),
    'clip.delete': (['rail:recordings', 'click:#recList .clip .ibtn[aria-label^="Delete"]', 'click:.dlg [data-confirm]'], ['sync']),
    'trigger.set': (['details', 'click:#trigToggle'], ['click:#trigToggle', 'sync']),
    'trigger.relearn': (['tab:Recording', 'click:#trigRelearn'], []),
    'ring.set': (['tab:Recording', 'fill:#spanel input[aria-label="Keep last"]|29'], ['fill:#spanel input[aria-label="Keep last"]|30', 'sync']),
    'storage.calibrate': (['tab:Diagnostics', 'click:#diagCal'], ['sync']),
    'sensor.refresh': (['tab:Advanced', 'click:#sensRefresh'], ['sync']),
    'sensor.set': (['tab:Advanced', 'fill:#spanel input[aria-label="Refractory"]|11'], ['sync']),
    'sensor.reset': (['tab:Advanced', 'click:#sensReset', 'click:#sensReset'], ['sync']),
    'noise.set': (['rail:live', 'click:#noiseBtn', 'text:.npop .nrad|Max clean'], ['text:.npop .nrad|Clean', 'key:Escape']),
    'noise.mute': (['click:#noiseBtn', 'click:#nzMuteP'], ['sync', 'click:#nzMuteP', 'sync', 'key:Escape']),
    'noise.learn': (['click:#noiseBtn', 'click:#learnBtnP'], ['sync']),
    'noise.cancel': (['text:.npop .btn|Cancel'], ['sync', 'key:Escape']),
    'noise.forget': (['click:#noiseBtn', 'click:#forgetBtnP'], ['sync']),
    'noise.undo': (['click:#undoBtnP'], ['sync', 'key:Escape']),
}
# commands the calm page reaches through an equivalent command: the function is the same, the wire op differs
SAME_AS = {'live.pause': {'live.replay', 'live.pause'}, 'live.play': {'player.play', 'live.replay', 'live.play'},
           'player.step': {'player.seek', 'live.replay'}, 'player.seek': {'player.seek', 'live.replay'},
           'player.play': {'player.play', 'live.replay', 'live.play'}, 'player.pause': {'player.pause', 'live.replay', 'live.pause'},
           'live.replay': {'live.replay', 'live.pause'}, 'player.close': {'player.close', 'live.back'},
           'player.speed': {'player.speed', 'live.replay'}, 'clip.delete': {'clip.delete'}, 'player.loop': {'player.loop'},
           'pause/play': {'player.pause', 'player.play', 'live.replay', 'live.pause', 'live.play'}}
LIVE_ORDER = ['snapshot', 'render.set', 'views.subscribe', 'views.set', 'noise.set', 'noise.mute', 'noise.learn', 'noise.cancel',
              'noise.forget', 'noise.undo', 'live.replay', 'live.play', 'live.pause', 'live.back', 'player.speed', 'live.back', 'record.start', 'record.stop',
              'clip.save_last', 'player.open', 'player.pause', 'player.play', 'player.seek', 'player.step', 'player.loop', 'player.close',
              'clip.verify', 'clip.delete', 'trigger.set', 'trigger.relearn', 'ring.set', 'storage.calibrate', 'sensor.refresh', 'sensor.set', 'sensor.reset']

res = []
BROWSER = None


def log(kind, rid, ok, detail=''):
    res.append({'kind': kind, 'id': rid, 'pass': ok, 'detail': str(detail)[:300]})
    print(('SKIP ' if ok is None else 'PASS ' if ok else 'FAIL ') + f'{kind} {rid}' + (f'  {detail}' if detail else ''), flush=True)


def setup():
    import http.client
    import urllib.request
    import urllib.parse
    f = ARG('--import')
    if f:
        names = [c.get('name') for c in json.load(urllib.request.urlopen(BASE + '/api/v1/clips', timeout=30))['clips']]
        if 'reach_copy.raw' not in names:
            target = urllib.parse.urlsplit(BASE + '/api/v1/imports?name=reach_copy.raw')
            payload = Path(f).read_bytes()

            def upload():
                # Startup compute admission can answer 409 before a large body
                # is sent. urllib closes on BrokenPipe and hides that response.
                connection = (http.client.HTTPSConnection if target.scheme == 'https' else http.client.HTTPConnection)(target.netloc, timeout=120)
                try:
                    try:
                        connection.request('POST', target.path + '?' + target.query, payload, {'Content-Type': 'application/octet-stream'})
                    except BrokenPipeError:
                        pass  # Read the server's actual refusal before deciding.
                    response = connection.getresponse()
                    body = response.read()
                    if response.status == 409:
                        print('import busy:', body.decode()[:200], flush=True)
                        return None
                    if response.status != 200:
                        raise AssertionError(f'import HTTP {response.status}: {body!r}')
                    result = json.loads(body)
                    assert result.get('ok'), result
                    return result
                finally:
                    connection.close()

            print('import:', wait_value(upload, lambda r: r is not None)['ok'])
            wait_value(lambda: json.load(urllib.request.urlopen(BASE + '/api/v1/clips', timeout=30))['clips'], lambda cs: any(c.get('name') == 'reach_copy.raw' and c.get('status') == 'complete' for c in cs))
    n = int(ARG('--snaps') or 0)
    if n:
        have = len(json.load(urllib.request.urlopen(BASE + '/api/v1/snapshots?limit=500', timeout=30))['snapshots'])
        for _ in range(max(0, n - have)):
            for k in range(20):
                r = urllib.request.Request(BASE + '/api/v1/cmd', data=b'{"op":"snapshot","args":{"scale":1}}', headers={'Content-Type': 'application/json'}, method='POST')
                try:
                    urllib.request.urlopen(r, timeout=30); break
                except urllib.error.HTTPError as e:
                    if e.code != 409:
                        raise
                    time.sleep(0.3)
        print('snapshots:', len(json.load(urllib.request.urlopen(BASE + '/api/v1/snapshots?limit=500', timeout=30))['snapshots']))


def vis(p, css, text=None):
    loc = p.locator(css)
    if text:
        loc = loc.filter(has_text=text)
    return loc.filter(visible=True).first


def step(p, s):
    kind, _, arg = s.partition(':')
    opt = kind == 'click' and (arg.endswith('?') or '?paused' in arg or '?ifpaused' in arg)
    if kind == 'click':
        arg = arg.split('?')[0]
    if kind == 'rail':
        p.locator(f'#rail .ri[data-screen={arg}]').click(timeout=T)
    elif kind == 'click':
        if opt and not p.locator(arg).filter(visible=True).count():
            return
        if '?paused' in s and p.evaluate("!V.playing"):
            return
        if '?ifpaused' in s and p.evaluate("V.playing"):
            return
        vis(p, arg).click(timeout=T)
    elif kind == 'text':
        css, t = arg.split('|', 1)
        vis(p, css, t).click(timeout=T)
    elif kind == 'item':
        vis(p, '.menu .mi', arg).click(timeout=T)
    elif kind == 'fill':
        css, v = arg.split('|', 1)
        e = vis(p, css); e.fill(v); e.press('Enter')
    elif kind == 'tab':
        p.locator('#rail .ri[data-screen=settings]').click(timeout=T)
        p.locator('#spanel .tabs button', has_text=arg).first.click(timeout=T)
    elif kind == 'details':
        if not p.locator('#insp').is_visible():
            p.locator('#btnInsp').click(timeout=T)
    elif kind == 'expand':
        if p.evaluate(f"document.getElementById('{arg}').classList.contains('collapsed')"):
            p.locator(f'#{arg} > header .cx').click(timeout=T)
    elif kind == 'key':
        p.evaluate("document.activeElement && document.activeElement.blur()")
        p.keyboard.press(arg)
    elif kind == 'sync':
        settle(p, lists=True)
        return
    elif kind in ('rowbtn', 'rowbtn?'):  # rowbtn? : that row only exists in one mode (the opened file is listed in file mode)
        name, t = arg.split('|', 1)
        row = p.locator('#recList .clip', has_text=name)
        if kind == 'rowbtn' or row.count():
            row.first.locator('.btn', has_text=t).first.click(timeout=T)
    elif kind == 'snap':
        if not p.evaluate("S.snaps.length"):
            p.locator('#btnSnap').click(timeout=T); settle(p, lists=True)
    settle(p, lists=True)


def home(p):
    for _ in range(2):
        p.keyboard.press('Escape'); settle(p, lists=True)
    if p.locator('#insp').is_visible() and p.evaluate("S.layout.insp"):
        p.locator('#btnInsp').click(timeout=T)
    p.locator('#rail .ri[data-screen=live]').click(timeout=T)
    settle(p, lists=True)


def open_page(pw):
    global BROWSER
    if BROWSER is None:
        BROWSER = launch_browser(pw)
    ctx = BROWSER.new_context(viewport={'width': 1440, 'height': 900})
    ctx.add_init_script(INSTR + ';\n' + OBSERVE)
    p = ctx.new_page()
    errs = []
    p.on('pageerror', lambda e: errs.append(str(e)))
    p.goto(BASE + PAGE, wait_until='domcontentloaded')
    p.wait_for_function("typeof REAL !== 'undefined' && REAL.m && REAL.m.source", timeout=30000)
    settle(p, lists=True)
    return ctx, p, errs


def run_row(p, r):
    if r.get('needs') and not LIVE:
        return None, {'recording': 'needs a recording made with the camera', 'camera': 'shown with the camera only'}[r['needs']] + ': checked in the live run'
    path = list(r['path'])
    live_only_file = r['live'] and not LIVE
    if r.get('pre'):
        p.evaluate(f"window.__pre = {r['pre']}")
    sends = r.get('op') and not live_only_file
    n0 = p.evaluate("window.__ops.length")
    for s in path:
        last = s is path[-1]
        if last and live_only_file and s.startswith('click:') and r['see'] and s[6:] in r['see']:
            break  # in file mode the camera control is checked for presence; it is not pressed
        step(p, s)
    if r['dom']:
        n = p.locator(r['see']).count()
        return n > 0, f'in the page ({n}), shown when that state occurs'
    if r['area'] == 'Keyboard':
        return key_check(p, r, n0, live_only_file)
    loc = vis(p, r['see'], r['text'])
    try:
        loc.wait_for(state='visible', timeout=3000)
    except Exception:
        return False, f"not visible: {r['see']}" + (f" with '{r['text']}'" if r['text'] else '')
    detail = ''
    if live_only_file:
        detail = 'reachable; ' + ('disabled: needs the camera' if loc.is_disabled() else 'enabled')
    if sends:
        ops = wait_ops(p, n0, {r['op']} | SAME_AS.get(r['op'], set()))
        if not ops[0]:
            return False, f"no {r['op']} sent (sent: {ops[1]})"
        detail = f'sent {ops[1]}'
    if not live_only_file:
        for u in r.get('undo') or []:
            try:
                step(p, u)
            except Exception as e:
                print('  undo step failed:', u, str(e)[:100])
    return True, detail


def key_check(p, r, n0, live_only_file):
    ok, detail = True, ''
    if live_only_file and r.get('file_js'):
        ok = bool(until(p, r['file_js'], 30000))
        detail = 'file mode: the key answers that it needs the camera' if ok else 'file mode: no answer to the key'
    else:
        if r.get('op'):
            ok, sent = wait_ops(p, n0, {r['op']} | SAME_AS.get(r['op'], set())); detail = f'sent {sent}'
        if ok and r.get('js'):
            ok = bool(until(p, r['js'], 30000)); detail += ' state changed' if ok else f" state not changed: {r['js']}"
        if ok and r.get('see'):
            try:
                vis(p, r['see']).wait_for(state='visible', timeout=3000); detail += ' shown'
            except Exception:
                ok, detail = False, 'not shown: ' + r['see']
    for u in r.get('undo') or []:
        if live_only_file and u in ('key:r', 'key:m'):
            continue
        try:
            step(p, u)
        except Exception as e:
            print('  undo step failed:', u, str(e)[:100])
    return ok, detail.strip()


def wait_ops(p, n0, want, ms=3500):
    hit = until(p, """a => window.__ops.slice(a.n).find(o => a.want.includes(o) ||
        (o.startsWith('DELETE') && a.want.includes('clip.delete') && o.includes('/clips/')))""",
        ms, {'n': n0, 'want': list(want)})
    return (True, hit) if hit else (False, p.evaluate("n => window.__ops.slice(n, n + 8)", n0))


def run_cmd(p, op, how, row, fpath, live_only):
    if LIVE:
        path, undo = LIVE_PATHS.get(op, (fpath or [], []))
    else:
        path, undo = fpath or [], list(LIVE_PATHS.get(op, ([], []))[1])
    if not LIVE and (live_only or not path):
        r = next(x for x in ROWS if x['id'] == row)
        ok, d = run_row(p, dict(r, op=None))
        return ok, f'needs the camera; in file mode its control is checked ({row}: {r["after"]}). {d}'
    n0 = p.evaluate("window.__ops.length")
    for s in path:
        step(p, s)
    want = {op} | SAME_AS.get(op, set())
    ok, sent = wait_ops(p, n0, want)
    for s in undo:
        try:
            step(p, s)
        except Exception as e:
            print('  undo step failed:', s, str(e)[:100])
    return ok, (f'sent {sent}' if ok else f'not sent; sent {sent}')


BUDGET = 28  # the calm design's Live screen at 1920 (noise_declutter INVENTORY.md); the replay header of an open file is not counted
COUNT = """() => { const vis = e => { if (!e.getClientRects().length) return false; const s = getComputedStyle(e); if (s.visibility === 'hidden' || s.display === 'none') return false;
  const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && r.right > 0 && r.bottom > 0 && r.left < innerWidth && r.top < innerHeight; };
  return [...document.querySelectorAll('button,input,select,textarea,a[href]')].filter(vis).filter(e => !e.closest('#rhead')).map(e => e.id || e.getAttribute('aria-label') || e.textContent.trim().slice(0, 24)); }"""

setup()
with sync_playwright() as pw:
    b, p, errs = open_page(pw)
    if not ONLY:
        p.set_viewport_size({'width': 1920, 'height': 1080}); home(p); settle(p, lists=True)
        main = p.evaluate(COUNT)
        log('budget', 'main surface', len(main) <= BUDGET, f'{len(main)} controls on the Live screen at 1920 (budget {BUDGET}): ' + ', '.join(main))
        p.set_viewport_size({'width': 1440, 'height': 900})
    p.evaluate("document.documentElement.dataset.test = 'reach'")
    for r in ROWS:
        if ONLY and r['id'] not in ONLY:
            continue
        try:
            home(p)
            ok, d = run_row(p, r)
        except Exception as e:
            ok, d = False, 'step failed: ' + str(e).split('\n')[0][:200]
            b.close(); b, p, errs2 = open_page(pw); errs += errs2
        log('row', r['id'], ok, d)
    b.close()
    b, p, errs3 = open_page(pw); errs += errs3
    cmds = {c[0]: c for c in CMDS}
    order = LIVE_ORDER if LIVE else [c[0] for c in CMDS]
    for op in order:
        if ONLY and op not in ONLY:
            continue
        c = cmds[op]
        try:
            if not LIVE:  # file mode: a fresh page per command, so one command's leftover state never decides the next
                b.close(); b, p, e2 = open_page(pw); errs += e2
            ok, d = run_cmd(p, *c)
        except Exception as e:
            ok, d = False, 'step failed: ' + str(e).split('\n')[0][:200]
            b.close(); b, p, e2 = open_page(pw); errs += e2
        log('cmd', op, ok, d)
    b.close()

fails = [x for x in res if x['pass'] is False]
skips = [x for x in res if x['pass'] is None]
(OUT / f'reach_{MODE}.json').write_text(json.dumps({'base': BASE, 'page': PAGE, 'mode': MODE, 'rows': len(ROWS), 'cmds': len(CMDS),
                                                     'pass': len(res) - len(fails) - len(skips), 'fail': len(fails), 'skip': len(skips), 'page_errors': errs, 'results': res}, indent=1))
print(f'{len(res) - len(fails) - len(skips)} pass, {len(fails)} fail, {len(skips)} not checkable in this mode, page errors {len(errs)}')
sys.exit(1 if fails or errs else 0)
