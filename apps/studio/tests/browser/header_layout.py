"""Exercise the real More pointer gesture while production meter mirroring changes width."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

MIRROR_CLOCK = '''(() => {
    const interval = window.setInterval.bind(window);
    window.setInterval = (callback, milliseconds, ...args) => {
        const id = interval(callback, milliseconds, ...args);
        if (typeof callback === 'function' && callback.name === 'v3Mirror') {
            window.clearInterval(id);
            const old = window.__headerMirrorClock;
            window.__headerMirrorClock = {callback, milliseconds, cancelled:true,
                registrations:(old ? old.registrations : 0) + 1, manual_calls:0};
        }
        return id;
    };
})();'''


def more_press(page, kind):
    """Control unrelated readouts, then run the real mirror between down and up."""
    page.evaluate('''() => {
        const clock = window.__headerMirrorClock;
        if (!clock || !clock.cancelled || clock.registrations !== 1 || clock.callback !== v3Mirror)
            throw new Error('the production v3Mirror interval must be captured and cancelled');
        clock.manual_calls=0;
        closeMenu();clearToasts();
        window.__headerUpdate=(kind,wide)=>{
            setText('rateBig','0');setText('rateUnit','events/s');setText('mDisk','0');
            setText('lgChip','Nothing lost');$('#sysChip').hidden=true;
            if(kind==='rate'&&wide){const f=fmtRate(875000);setText('rateBig',f[0]);setText('rateUnit',f[1]);}
            if(kind==='disk'&&wide)setText('mDisk','5009.2');
            __headerMirrorClock.callback();__headerMirrorClock.manual_calls++;
        };
    }''')
    page.evaluate('(kind)=>__headerUpdate(kind,false)',kind)
    button=page.locator('#btnMore')
    button.scroll_into_view_if_needed()
    before=button.bounding_box()
    x,y=before['x']+before['width']/2,before['y']+before['height']/2
    viewport=page.viewport_size
    assert 0<=x<=viewport['width'] and 0<=y<=viewport['height'],'More must be visible before the real pointer press'
    page.evaluate('''() => {window.__headerEvents=[];for(const type of ['pointerdown','pointerup','click'])
        document.addEventListener(type,e=>__headerEvents.push({type,button:e.target.closest('button')?.id||null}),{capture:true,once:true});}''')
    page.mouse.move(x,y);page.mouse.down()
    assert page.evaluate('() => __headerEvents[0].button') == 'btnMore','the initial pointerdown must target More before the controlled meter update'
    page.evaluate('(kind)=>__headerUpdate(kind,true)',kind)
    after=button.bounding_box()
    page.mouse.up()
    visible=page.locator('.menu .mi').filter(has_text='theme').first.is_visible()
    clock=page.evaluate('() => ({registrations:__headerMirrorClock.registrations,milliseconds:__headerMirrorClock.milliseconds,cancelled:__headerMirrorClock.cancelled,manual_calls:__headerMirrorClock.manual_calls})')
    assert clock==dict(registrations=1,milliseconds=250,cancelled=True,manual_calls=2)
    detail=dict(kind=kind,before=before,after=after,events=page.evaluate('() => __headerEvents'),theme_visible=visible,mirror_clock=clock)
    return visible,detail


def open_page(browser,base,variant):
    context=browser.new_context(viewport=dict(width=1440,height=900))
    page=context.new_page()
    page.add_init_script(MIRROR_CLOCK)
    page.goto(base)
    page.wait_for_selector('body[data-real="1"]')
    page.wait_for_function('() => REAL.connected && REAL.frame && V.mode==="clip"')
    if variant=='builder':
        # the calm page includes this production CSS part.
        page.add_style_tag(path=str(Path(__file__).resolve().parents[2]/'web/calm/parts/v3.css'))
    return context,page


def main(binary):
    from playwright.sync_api import sync_playwright
    from observations import launch_browser
    fixture=Path(__file__).resolve().parents[1]/'fixtures/hand_wave2_6chunks.raw'
    with tempfile.TemporaryDirectory(prefix='studio-topbar-pointer-') as tmp:
        tmp=Path(tmp)
        with (tmp/'server.log').open('w') as log:
            server=subprocess.Popen([str(binary),str(fixture),'--bind','127.0.0.1','--port','0','--data',str(tmp/'data')],stdout=log,stderr=log)
            try:
                deadline=time.monotonic()+60
                base=None
                while time.monotonic()<deadline and server.poll() is None:
                    match=re.search(r'Studio on (http://127\.0\.0\.1:\d+)',(tmp/'server.log').read_text())
                    if match:base=match[1];break
                    time.sleep(.05)
                assert base,'Studio did not announce its loopback URL'
                records=[]
                with sync_playwright() as pw:
                    browser=launch_browser(pw)
                    for variant in ('served','builder'):
                        context,page=open_page(browser,base,variant)
                        for kind in ('rate','disk'):
                            passed,detail=more_press(page,kind)
                            records.append(dict(variant=variant,passed=passed,**detail))
                        context.close()
                    browser.close()
                print(json.dumps(records),flush=True)
                print('STUDIO_TOPBAR_POINTER_PATH_EXECUTED',flush=True)
                return 0 if all(r['passed'] for r in records) else 1
            finally:
                server.terminate()
                try:server.wait(timeout=10)
                except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        from run import available
        raise SystemExit(available())
    assert len(sys.argv)==2,'usage: header_layout.py --check | STUDIO_BINARY'
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
