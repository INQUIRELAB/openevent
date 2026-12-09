from observations import launch_browser
from header_layout import more_press, open_page as open_header_page
"""Real-browser regressions for returning to Polarity and closing Settings.

usage: python ui_controls.py BASE_URL OUT_DIR
Uses only the file source already opened by the real Studio server; no camera operations.
"""
import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


BASE = sys.argv[1].rstrip('/')
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
results, errors = [], []


def check(name, passed, detail=None):
    results.append({'test': name, 'pass': bool(passed), 'detail': detail})
    print(('PASS ' if passed else 'FAIL ') + name + (' ' + json.dumps(detail) if detail is not None else ''), flush=True)


def picture_state(page):
    s = page.evaluate("() => ({screen:S.screen,mode:S.view.mode,source:V.mode,playing:V.playing,time:V.t,frame:REAL.frame && REAL.frame.mode})")
    s['render'] = page.request.get(BASE + '/api/v1/state').json()['render']
    return s


def wait_default(page):
    # A new mode is sent by the next UI tick. Wait for that write and its answer,
    # then read the same uncached HTTP state used by the assertion below.
    page.wait_for_function("""() => S.view.mode === 'polarity'
        && REAL.sent.render === JSON.stringify(REAL.renderArgs())
        && Object.keys(REAL.pending).length === 0""")
    for _ in range(150):
        render = page.request.get(BASE + '/api/v1/state').json()['render']
        if render['mode'] == 'polarity' and render['polarity'] == 'both':
            break
        page.wait_for_timeout(20)
    else:
        raise AssertionError('Default view did not reach Polarity/both: ' + repr(render))
    applied_seq = page.evaluate('() => REAL.frame && REAL.frame.seq')
    page.wait_for_function("""({seq}) => {
        const f = REAL.frame;
        return S.view.mode === 'polarity' && f && f.mode === 0 && f.seq !== seq;
    }""", arg={'seq': applied_seq})


def wait_selected(page, mode):
    modes = {'surface': ('time_surface', 1), 'count': ('count', 2),
             'motion': ('motion', 4), 'rhythm': ('rhythm', 5),
             'spacetime': ('spacetime', 6), 'voxel': ('voxel', 7),
             'on': ('polarity', 0), 'off': ('polarity', 0)}
    render_mode, frame_mode = modes[mode]
    page.wait_for_function("""async ({renderMode, frameMode, polarity}) => {
        const s = await fetch('/api/v1/state').then(r => r.json());
        return s.render.mode === renderMode && REAL.frame && REAL.frame.mode === frameMode
            && (!polarity || s.render.polarity === polarity);
    }""", arg={'renderMode': render_mode, 'frameMode': frame_mode,
               'polarity': mode if mode in ('on', 'off') else None})


def open_views(page):
    page.locator('#rail .ri[data-screen="views"]').click()
    page.locator('#vwGrid .rep[data-k="motion"] .rimg').first.wait_for(state='visible')


with sync_playwright() as pw:
    browser = launch_browser(pw)
    for layout, path in (('calm', '/'), ('classic', '/classic')):
        for width, height in ((1280, 800), (390, 844)):
            tag = f'{layout}-{width}'
            context = browser.new_context(viewport={'width': width, 'height': height})
            page = context.new_page()
            page.on('pageerror', lambda e, tag=tag: errors.append({'page': tag, 'error': str(e)}))
            page.goto(BASE + path)
            page.wait_for_selector('body[data-real="1"]')
            page.wait_for_function('() => REAL.connected && !!REAL.frame && V.mode === "clip"')
            # Open each representation by its visible tile, then use the visible return control.
            for tile, half, mode in [('surface', 0, 'surface'), ('count', 0, 'count'),
                                     ('motion', 0, 'motion'), ('rhythm', 0, 'rhythm'), ('spacetime', 0, 'spacetime'),
                                     ('voxel', 0, 'voxel'), ('split', 0, 'on'), ('split', 1, 'off')]:
                open_views(page)
                page.locator(f'#vwGrid .rep[data-k="{tile}"] .rimg').nth(half).click()
                page.wait_for_function('(m) => S.view.mode === m && S.screen !== "views"', arg=mode)
                wait_selected(page, mode)
                button = page.get_by_role('button', name='Default view', exact=True)
                visible = button.count() == 1 and button.is_visible()
                if visible:
                    button.click()
                    wait_default(page)
                s = picture_state(page)
                check(f'{tag}: {mode} has a visible return to Polarity/both', visible and s['mode'] == 'polarity' and s['frame'] == 0 and s['render']['polarity'] == 'both', s)
            open_views(page)
            button = page.get_by_role('button', name='Default view', exact=True)
            visible = button.count() == 1 and button.is_visible()
            if visible:
                button.click()
                wait_default(page)
                page.wait_for_function('() => S.screen === "replay"')
            check(f'{tag}: All views has a visible return to Polarity/both', visible and page.locator('#vwGrid').is_hidden(), picture_state(page))

            # Keep the transport playing throughout both ways of dismissing Settings.
            # The selected tile above may be OFF only on the baseline; choose Polarity through its real menu.
            page.locator('#rail .ri[data-screen="live"]').click()
            page.keyboard.press('1')
            if not page.evaluate('() => V.playing'):
                page.locator('#tPlay').click()
            page.locator('#rail .ri[data-screen="settings"]').click()
            page.locator('#spanel .tabs').wait_for(state='visible')
            before = picture_state(page)
            page.locator('#rail .ri[data-screen="settings"]').click()
            page.wait_for_timeout(100)
            after = picture_state(page)
            check(f'{tag}: Settings rail closes the panel while playing', page.locator('#spanel').is_hidden() and before['playing'] and after['playing'] and before['source'] == after['source'], {'before': before, 'after': after})
            if page.locator('#spanel').is_hidden():
                page.locator('#rail .ri[data-screen="settings"]').click()
            close = page.get_by_role('button', name='Close settings', exact=True)
            visible = close.count() == 1 and close.is_visible()
            before = picture_state(page)
            if visible:
                close.click()
                page.wait_for_function('() => S.screen !== "settings"')
            after = picture_state(page)
            check(f'{tag}: visible Close settings dismisses the panel while playing', visible and page.locator('#spanel').is_hidden() and before['playing'] and after['playing'] and before['source'] == after['source'], {'before': before, 'after': after})
            context.close()
    for variant in ('served', 'builder'):
        context, page = open_header_page(browser, BASE, variant)
        page.on('pageerror', lambda e, variant=variant: errors.append({'page': 'header-' + variant, 'error': str(e)}))
        for kind in ('rate', 'disk'):
            passed, detail = more_press(page, kind)
            check(f'calm-1440-{variant}: More menu survives {kind} update during press', passed, detail)
        context.close()
    browser.close()

check('no page errors', not errors, errors)
report = {'base': BASE, 'passed': sum(r['pass'] for r in results), 'total': len(results), 'results': results, 'page_errors': errors}
(OUT / 'ui-controls.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(f"{report['passed']}/{report['total']} passed", flush=True)
raise SystemExit(0 if report['passed'] == report['total'] else 1)
