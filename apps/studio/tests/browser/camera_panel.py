import copy
import json
from pathlib import Path
import sys

STUB = '<!doctype html><html><head><meta charset="utf-8"></head><body><nav id="rail"><span class="rspacer"></span></nav><script src="/camera.js"></script></body></html>'
BASE = 'http://studio.test'


def available():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            pw.chromium.launch(headless=True).close()
        return 0
    except Exception as e:
        print('browser unavailable:', e)
        return 77


def genx320(fixture, now):
    a = copy.deepcopy(fixture)
    a['connected'] = 'genx320'
    a['now'] = now
    return a


def genx320_now(**extra):
    biases = ['sensor.bias_diff', 'sensor.bias_diff_on', 'sensor.bias_diff_off', 'sensor.bias_hpf', 'sensor.bias_refr']
    now = {'values': {k: 30 for k in biases}, 'states': {}, 'settable': biases + ['sensor.erc', 'sensor.erc_kev_s', 'sensor.stc', 'sensor.stc_ms', 'sensor.afk'],
           'driver': {**{k: k[7:] for k in biases}, 'sensor.erc': 'erc_enable', 'sensor.erc_kev_s': 'erc_rate'}, 'scale': {'sensor.erc_kev_s': 1000},
           'blocked': {}, 'history': [], 'status': 'idle', 'message': None}
    now.update(extra)
    return now


class Page:
    def __init__(self, browser, script, answer, width):
        self.posts = []
        self.page = browser.new_page(viewport={'width': width, 'height': 900})

        def route(r):
            url = r.request.url
            if url.startswith(BASE + '/camera.js'):
                return r.fulfill(status=200, content_type='text/javascript', body=script)
            if url.startswith(BASE + '/api/v1/cameras'):
                return r.fulfill(status=200, content_type='application/json', body=json.dumps(answer))
            if url.startswith(BASE + '/api/v1/cmd'):
                self.posts.append(json.loads(r.request.post_data))
                return r.fulfill(status=200, content_type='application/json', body='{"ok":true,"result":{}}')
            return r.fulfill(status=200, content_type='text/html', body=STUB)

        self.page.route('**/*', route)
        self.page.goto(BASE + '/?camera=1')
        self.page.wait_for_selector('#camPanel tr[data-key]', timeout=10000)

    def row(self, key):
        return self.page.locator(f'#camPanel tr[data-key="{key}"]')

    def set(self, key):
        n = len(self.posts)
        self.row(key).locator('button').click()
        for _ in range(100):
            if len(self.posts) > n:
                break
            self.page.wait_for_timeout(50)
        assert len(self.posts) == n + 1, self.posts
        return self.posts[-1]


def run(script, fixture, shots):
    from playwright.sync_api import sync_playwright
    results = {}
    imx = fixture
    imx_off = copy.deepcopy(imx)
    for k in [k for k in imx_off['now']['values'] if k.startswith('sensor.afk_')]:
        del imx_off['now']['values'][k]
    imx_off['now']['values']['sensor.afk'] = False
    history = [{'utc': '2026-10-28T07:00:00Z', 'from_packet_seq': 101, 'mask_state': 'applied', 'mask_pixels': 12, 'afk_state': 'on',
                'afk': {'on': True, 'low_hz': 100, 'high_hz': 520}, 'learning': False}]
    stc_unknown = genx320_now(states={'sensor.stc': {'state': 'unknown', 'reason': 'STC: the sensor did not confirm the change within 3 s'},
                                      'sensor.afk': {'state': 'pending', 'reason': 'the sensor has not confirmed it yet'}})

    def check(name, fn):
        try:
            fn()
            results[name] = 'PASS'
        except Exception as e:
            results[name] = 'FAIL ' + (str(e) or type(e).__name__)[:400]
        print(results[name].split(' ')[0], name, results[name][5:], flush=True)

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        probe = b.new_page()
        probe.set_content('<p id=t>text</p>')
        h = probe.eval_on_selector('#t', 'e => e.getBoundingClientRect().height')
        probe.close()
        assert h > 0, 'CAMERA_PANEL_NEEDS_FONTS: text lays out 0 px tall in this browser, so every text check would fail; install a font or set FONTCONFIG_FILE'

        def afk_default():
            p = Page(b, script, imx_off, 1400)
            assert p.page.is_checked('#cam-sensor_afk_band_stop'), 'IMX636_ABSENT_BAND_MUST_TAKE_THE_PROFILE_DEFAULT (on: remove the band)'
            p.page.check('#cam-sensor_afk')
            body = p.set('sensor.afk')
            assert body['args']['afk']['band_stop'] is True, body

        def erc_units():
            p = Page(b, script, genx320(imx, genx320_now(values={'sensor.erc': True, 'sensor.erc_kev_s': 10000.0})), 1400)
            assert p.page.input_value('#cam-sensor_erc_kev_s') == '10000', p.page.input_value('#cam-sensor_erc_kev_s')
            p.page.fill('#cam-sensor_erc_kev_s', '5000')
            body = p.set('sensor.erc_kev_s')
            assert body['args'] == {'controls': {'erc_rate': 5000000}}, 'GENX320_ERC_WRITE_MUST_BE_EVENTS_PER_SECOND: %s' % body

        def confirmed_state():
            p = Page(b, script, genx320(imx, stc_unknown), 1400)
            t = p.row('sensor.stc').inner_text()
            assert 'unknown: STC: the sensor did not confirm the change within 3 s' in t, 'GENX320_NOW_MUST_SAY_UNKNOWN_WITH_THE_REASON: ' + t
            t = p.row('sensor.afk').inner_text()
            assert 'pending: the sensor has not confirmed it yet' in t, 'GENX320_NOW_MUST_SAY_PENDING: ' + t
            if shots:
                p.page.locator('#camPanel .cam-cb').screenshot(path=str(Path(shots) / 'genx320_fixture_states.png'))

        def blocked():
            p = Page(b, script, genx320(imx, genx320_now(blocked={'standard': ['bias_fo'], 'far': ['bias_fo']})), 1400)
            for k in ['standard', 'far']:
                assert p.page.is_disabled(f'#camPanel button[data-preset="{k}"]'), 'GENX320_PRESET_NEEDING_A_MISSING_CONTROL_MUST_BE_DISABLED: ' + k
                card = p.page.locator(f'#camPanel button[data-preset="{k}"]').locator('xpath=..').inner_text()
                assert 'bias_fo' in card, 'GENX320_BLOCKED_PRESET_MUST_NAME_THE_CONTROL: ' + card
            assert p.page.is_enabled('#camPanel button[data-preset="factory"]')

        def history_shown():
            p = Page(b, script, genx320(imx, genx320_now(history=history)), 1400)
            t = p.page.inner_text('#camHistory')
            assert 'from packet 101' in t and 'mask applied (12 pixels)' in t and 'anti-flicker on 100-520 Hz' in t, 'GENX320_PANEL_MUST_SHOW_THE_SENSOR_HISTORY: ' + t

        def preset_words():
            p = Page(b, script, imx, 1400)
            t = p.page.inner_text('#camPanel .cam-presets') + p.page.inner_text('#camPanel .cam-cb')
            for line in imx['cameras']['imx636']['preset_note']:
                assert line in t, 'IMX636_PRESET_RESET_MUST_BE_STATED: ' + line
            for pr in imx['cameras']['imx636']['presets']:
                assert 'Measured: ' + pr['measured'] in t and 'Earlier: ' + pr['earlier'] in t, 'PRESET_MUST_SHOW_TODAY_AND_EARLIER: ' + pr['key']
            g = Page(b, script, genx320(imx, genx320_now()), 1400)
            t = g.page.inner_text('#camPanel .cam-cb')
            for line in imx['cameras']['genx320']['preset_note']:
                assert line in t, 'GENX320_FACTORY_SCOPE_MUST_BE_STATED: ' + line

        def narrow():
            p = Page(b, script, imx, 390)
            want = [[s['key'], 'Example: ' + s['example'], 'Cost: ' + s['cost']] for s in imx['cameras']['imx636']['settings']]
            bad = p.page.evaluate('''want => want.flatMap(([key, ...texts]) => texts.filter(t => {
                const row = document.querySelector('#camPanel tr[data-key="' + key + '"]');
                const e = row && [...row.querySelectorAll('div')].find(d => d.textContent === t);
                if (!e || !e.offsetParent) return true;
                const r = e.getBoundingClientRect();
                return r.width === 0 || r.left < 0 || r.right > innerWidth + 1;
            }).map(t => key + ' ' + t))''', want)
            assert not bad, 'NARROW_SCREEN_MUST_STACK_EXAMPLE_AND_COST: %s' % bad[:4]
            w = Page(b, script, imx, 1400)
            assert not w.page.locator('#camPanel .cam-narrow').first.is_visible(), 'WIDE_SCREEN_SHOWS_THE_COLUMNS_ONCE'
            if shots:
                p.page.screenshot(path=str(Path(shots) / 'fixture_phone.png'), full_page=False)

        for name, fn in [('imx636_absent_band_takes_the_default', afk_default), ('genx320_rate_cap_units', erc_units),
                         ('genx320_now_confirmed_pending_unknown', confirmed_state), ('genx320_blocked_presets', blocked),
                         ('genx320_history', history_shown), ('preset_reset_and_dated_rates', preset_words), ('narrow_screen_stacks', narrow)]:
            check(name, fn)
        b.close()
    return results


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        sys.exit(available())
    script = Path(sys.argv[1]).read_text(encoding='utf-8')
    fixture = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
    res = run(script, fixture, sys.argv[3] if len(sys.argv) > 3 else None)
    print('CAMERA_PANEL_BROWSER_CASES_RAN', len(res))
    sys.exit(0 if all(v == 'PASS' for v in res.values()) else 1)
