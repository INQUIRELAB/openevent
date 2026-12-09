import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue
from event_vision_sdk import _show

REPO = Path(__file__).resolve().parents[3]
WAVE = REPO / 'apps/studio/tests/fixtures/hand_wave2_6chunks.raw'
SYN = 'synthetic:?windows=100&rate=200'


def test_show_png_never_replaces_an_existing_file(tmp_path, capsys):
    d = tmp_path / 'f'
    d.mkdir()
    victim = tmp_path / 'victim.raw'
    victim.write_bytes(b'keep')
    (d / 'frame_000000.png').symlink_to(victim)
    with pytest.raises(FileExistsError, match='not empty'):
        ue.show(SYN, backend='png', out_dir=str(d), fps=60)
    try:
        ue.show(SYN, backend='png', out_dir=str(d), fps=60, exist_ok=True)
        refused = False
    except FileExistsError as e:
        refused = 'frame_000000.png' in str(e)
    assert refused and victim.read_bytes() == b'keep', 'SHOW_PNG_MUST_NOT_OVERWRITE'


def test_show_png_default_is_a_fresh_directory_it_names(capsys):
    a = ue.show(SYN, backend='png', fps=60)
    b = ue.show(SYN, backend='png', fps=60)
    err = capsys.readouterr().err
    assert a != b and os.path.isdir(a) and os.path.isdir(b)
    assert f'written to {a}' in err and f'written to {b}' in err
    assert 'not installed' not in err, 'EXPLICIT_PNG_MESSAGE_MUST_NOT_BLAME_OPENCV'
    for d in (a, b):
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        os.rmdir(d)


class Endless:
    is_live = True
    geometry = (32, 32)

    def __init__(self, log):
        self.log = log

    def stream(self, delta_t=None, n_events=None):
        k = 0
        while True:
            self.log.append(('chunk', k))
            a = np.zeros(200, dtype=ue.EVENT_DTYPE)
            a['x'] = np.arange(200) % 32
            a['y'] = (np.arange(200) // 32) % 32
            a['p'] = k % 2
            a['t'] = k * 10_000 + np.arange(200) * 50
            yield a
            k += 1


def fake_notebook(monkeypatch, log, widgets):
    disp = types.ModuleType('IPython.display')

    class Handle:
        def update(self, obj):
            log.append(('update', len(obj.data)))

    class Image:
        def __init__(self, data=None, **kw):
            self.data = data

    def display(obj, display_id=False):
        log.append(('display', type(obj).__name__))
        return Handle() if display_id else None

    disp.Image, disp.display = Image, display
    ip = types.ModuleType('IPython')
    ip.display = disp
    monkeypatch.setitem(sys.modules, 'IPython', ip)
    monkeypatch.setitem(sys.modules, 'IPython.display', disp)
    if widgets:
        w = types.ModuleType('ipywidgets')

        class Widget:
            def __init__(self, **kw):
                self.__dict__.update(kw)

            def __setattr__(self, k, v):
                if k == 'value' and 'value' in self.__dict__:
                    log.append(('update', len(v)))
                self.__dict__[k] = v

        for name in ('Image', 'Label', 'VBox', 'HBox', 'Play', 'IntSlider'):
            setattr(w, name, type(name, (Widget,), {}))
        w.jslink = lambda *a: None
        monkeypatch.setitem(sys.modules, 'ipywidgets', w)
    else:
        monkeypatch.setitem(sys.modules, 'ipywidgets', None)


@pytest.mark.parametrize('widgets', [True, False], ids=['ipywidgets', 'display'])
def test_notebook_shows_a_live_source_frame_by_frame(monkeypatch, widgets):
    log = []
    fake_notebook(monkeypatch, log, widgets)
    monkeypatch.setattr(_show, '_pace', lambda *a: None, raising=False)
    n = ue.show(Endless(log), backend='notebook', fps=100, max_frames=4)
    shown = [i for i, e in enumerate(log) if e[0] in ('display', 'update')]
    chunks = [i for i, e in enumerate(log) if e[0] == 'chunk']
    assert n == 4 or getattr(n, 'frames', None) == 4, n
    assert shown and shown[0] < chunks[2], f'NOTEBOOK_MUST_SHOW_BEFORE_THE_SOURCE_ENDS: {log}'
    assert sum(e[0] == 'update' for e in log) >= 3, log


def fake_cv2(monkeypatch, gui='GTK+:   YES', fails=None):
    cv2 = types.ModuleType('cv2')
    cv2.error = type('error', (Exception,), {})
    cv2.getBuildInformation = lambda: f'  GUI:\n    {gui}\n' if gui != 'NONE' else '  GUI:                           NONE\n'
    calls = []

    def named(name, *a):
        calls.append(name)
        if fails:
            raise cv2.error(fails)

    cv2.namedWindow = named
    cv2.destroyWindow = lambda name: None
    cv2.imshow = lambda *a: calls.append('imshow')
    cv2.waitKey = lambda ms: -1
    monkeypatch.setitem(sys.modules, 'cv2', cv2)
    monkeypatch.setenv('DISPLAY', ':0')
    return calls


def test_a_window_that_cannot_open_falls_back_to_png_and_says_why(monkeypatch, capsys):
    fake_cv2(monkeypatch, fails="Can't initialize GTK backend")
    d = ue.show(SYN, fps=60)
    err = capsys.readouterr().err
    assert isinstance(d, str) and os.path.isdir(d) and "Can't initialize GTK backend" in err and 'not installed' not in err, f'WINDOW_PROBE_MUST_FALL_BACK: {err}'
    fake_cv2(monkeypatch, gui='NONE')
    d2 = ue.show(SYN, fps=60)
    err = capsys.readouterr().err
    assert os.path.isdir(d2) and 'headless' in err, err
    calls = fake_cv2(monkeypatch)
    assert ue.show(SYN, fps=60) == len(ue.to_frames(SYN, fps=60)) and 'imshow' in calls


def test_the_window_default_is_studios(monkeypatch):
    assert np.array_equal(ue.to_frames(str(WAVE), fps=60), ue.to_frames(str(WAVE), fps=60, window=33_000)), 'WINDOW_DEFAULT_MUST_BE_STUDIOS'


def test_nanosecond_events_paint_the_same_frames():
    us = np.asarray(ue.read(str(WAVE)))[:60_000]
    ns = ue.Events.from_arrays(us['x'], us['y'], us['p'], us['t'].astype(np.int64) * 1000, (320, 320), time_unit='ns')
    a, ta = ue.to_frames(ue.Events.from_records(us, (320, 320)), fps=60, window=5_000, times=True)
    b, tb = ue.to_frames(ns, fps=60, window=5_000, times=True)
    assert len(a) > 3 and np.array_equal(a, b), 'NS_FRAMES_MUST_EQUAL_US_FRAMES'
    assert np.array_equal(tb, ta * 1000)


def test_open_keeps_its_path_keyword():
    try:
        n = len(ue.open(path=str(WAVE)).read())
    except TypeError:
        n = None
    assert n == len(ue.read(str(WAVE))), 'OPEN_PATH_KEYWORD_MUST_WORK'
    assert len(ue.open(source=str(WAVE)).read()) == len(ue.read(str(WAVE)))
    with pytest.raises(TypeError):
        ue.open(str(WAVE), path=str(WAVE))


def test_a_nanosecond_recording_reports_its_duration_in_microseconds(tmp_path):
    from test_datasets import ros_message, write_rosbag
    p = tmp_path / 'events.bag'
    write_rosbag(p, ros_message(False, nsec=(7057, 999_999_058)))
    r = ue.open(str(p), timestamp_unit='ns')
    t = np.asarray(r.read())['t']
    assert r.duration == int(t.max() - t.min()) // 1000, 'NS_DURATION_MUST_BE_MICROSECONDS'


def test_a_timestamp_gap_renders_one_frame_per_native_feed(monkeypatch):
    frame = 320 * 320 * 3
    real = _show._n._Painter
    blocks = []

    class Spy:
        def __init__(self, *a, **k):
            self.p = real(*a, **k)

        def feed(self, *a, **k):
            used, times, block = self.p.feed(*a, **k)
            blocks.append(np.asarray(block).nbytes)
            return used, times, block

        def finish(self):
            return self.p.finish()

    gap = np.zeros(2, dtype=ue.EVENT_DTYPE)
    gap['x'], gap['y'], gap['p'], gap['t'] = [1, 2], [1, 2], [1, 0], [0, 60_000_000]
    direct = real((32, 32), 33_000, 33_333).feed(gap['x'].astype(np.uint16), gap['y'].astype(np.uint16), gap['p'].astype(np.uint8), gap['t'].astype(np.int64))
    monkeypatch.setattr(_show._n, '_Painter', Spy)
    n = sum(1 for _ in _show.frames(gap, geometry=(32, 32)))
    capped = sum(1 for _ in _show.frames(gap, geometry=(32, 32), max_frames=5))
    assert len(direct[1]) <= 1 and max(blocks) <= frame, f'GAP_FEED_MUST_RENDER_AT_MOST_ONE_FRAME: direct {len(direct[1])}, largest block {max(blocks)} bytes'
    assert n == 1801 and capped == 5, (n, capped)
