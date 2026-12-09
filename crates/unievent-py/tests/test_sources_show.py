import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue

REPO = Path(__file__).resolve().parents[3]
CLI = Path(os.environ.get('EVENT_VISION_SDK_CLI', REPO / 'target/debug/event_vision_sdk'))
STUDIO = CLI.with_name('event-vision-sdk-studio' + CLI.suffix)
WAVE = REPO / 'apps/studio/tests/fixtures/hand_wave2_6chunks.raw'
BUILTIN = ['file', 'camera', 'genx320', 'replay', 'synthetic', 'video', 'udp', 'tcp', 'ros2', 'aestream', 'ros2-dvs']
NETWORK = ['udp', 'tcp', 'aestream', 'ros2-dvs']


def test_sources_lists_every_builtin_with_its_reason():
    rows = {s['scheme']: s for s in ue.sources()}
    assert list(rows)[:len(BUILTIN)] == BUILTIN
    for s in ('file', 'replay', 'synthetic'):
        assert rows[s]['available'] and rows[s]['why_not'] is None
    assert rows['video']['available'] and rows['video']['why_not'] is None
    for s in NETWORK:
        assert rows[s]['available'] == sys.platform.startswith('linux')
    assert not rows['ros2']['available'] and 'not part of this build' in rows['ros2']['why_not']
    assert [s for s in BUILTIN if rows[s]['live']] == ['camera', 'genx320', 'replay', 'udp', 'tcp', 'ros2', 'aestream', 'ros2-dvs']


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='network capture needs Linux')
@pytest.mark.parametrize('uri', ['udp://0.0.0.0:3333', 'tcp://127.0.0.1:1', 'aestream://0.0.0.0:3333', 'ros2-dvs://0.0.0.0:3333'])
def test_python_names_its_own_refusal_of_a_network_source(uri):
    try:
        ue.open(uri)
        got = 'opened'
    except ue.ReadError as e:
        got = str(e)
    assert 'Python does not stream the network source' in got and f'event_vision_sdk capture --source {uri}' in got, f"PYTHON_NETWORK_REFUSAL_MUST_NAME_ITS_ROUTES: {got}"


def test_unknown_scheme_names_the_known_ones():
    with pytest.raises(ue.ReadError) as e:
        ue.open('nosuch:thing')
    for s in BUILTIN:
        assert f'{s}:' in str(e.value)


@pytest.mark.parametrize('uri, words', [('ros2:///dvs/events', 'not part of this build'), ('camera:x', 'camera needs an index')])
def test_unavailable_schemes_say_why(uri, words):
    with pytest.raises(ue.ReadError, match=words):
        ue.open(uri)


@pytest.mark.skipif(sys.platform != "linux", reason="the camera scheme probes a V4L2 device")
def test_camera_scheme_reaches_the_camera_or_says_why():
    if os.path.exists('/dev/video7'):
        pytest.skip('a /dev/video7 exists here')
    with pytest.raises(ue.ReadError, match='/dev/video7'):
        ue.open('camera:7')
    with pytest.raises(ue.ReadError, match='/dev/video7'):
        ue.open('genx320:/dev/video7')


def test_a_file_path_opens_exactly_as_before(tmp_path):
    rec = ue.open(str(WAVE))
    assert type(rec) is ue.Recording and isinstance(rec, ue.Source) and not rec.is_live
    plain = ue.read(str(WAVE))
    t = np.asarray(plain)['t']
    assert rec.duration == int(t.max() - t.min())
    colon = tmp_path / 'rec:1.raw'
    colon.write_bytes(WAVE.read_bytes())
    assert len(ue.open(str(colon)).read()) == len(plain)
    assert len(ue.open('file://' + str(WAVE)).read()) == len(plain)
    assert len(ue.open(WAVE).read()) == len(plain)
    with pytest.raises(ue.ReadError, match='missing.raw') as e:
        ue.open(str(tmp_path / 'missing.raw'))
    assert e.value.errno == 2


def test_synthetic_is_a_finite_source_with_a_clean_ledger():
    rec = ue.open('synthetic:?windows=5&rate=100&seed=3')
    assert isinstance(rec, ue.Source) and not rec.is_live and rec.geometry == (320, 320)
    ev = rec.read()
    assert len(ev) == 500
    t = np.asarray(ev)['t']
    assert np.all(np.diff(t) >= 0) and rec.duration == int(t[-1] - t[0])
    assert len(ev.ledger.records) == 0
    again = np.asarray(ue.open('synthetic:?windows=5&rate=100&seed=3').read())
    assert np.array_equal(again, np.asarray(ev))
    assert sum(len(s) for s in rec.stream(delta_t=1000)) == 500


def test_replay_is_a_live_source():
    cam = ue.open('replay:' + str(WAVE), speed=0)
    with cam:
        assert isinstance(cam, ue.Source) and cam.is_live and cam.duration is None
        n = sum(len(e) for e in cam.stream(n_events=50_000))
    assert n == len(ue.read(str(WAVE)))


@pytest.mark.skipif(sys.platform == "win32", reason="the source manifest runs cat")
def test_a_source_manifest_plugs_in_a_new_scheme(tmp_path):
    os.chmod(tmp_path, 0o755)
    body = json.dumps({'events': 2, 'width': 10, 'height': 10}).encode() + b'\n'
    body += struct.pack('<HHhxxq', 1, 2, 1, 5) + struct.pack('<HHhxxq', 3, 4, 0, 9)
    (tmp_path / 'ev.bin').write_bytes(body)
    (tmp_path / 'demo.json').write_text(json.dumps({'scheme': 'demo', 'description': 'two events', 'read': ['cat', '{dir}/ev.bin']}))
    os.chmod(tmp_path / 'demo.json', 0o644)
    code = "import event_vision_sdk as ue, numpy as np; r = ue.open('demo:x'); e = np.asarray(r.read()); print([s['origin'] for s in ue.sources() if s['scheme'] == 'demo'], e['x'].tolist(), e['t'].tolist())"
    out = subprocess.run([sys.executable, '-c', code], env=dict(os.environ, EVENT_VISION_SDK_SOURCE_PATH=str(tmp_path)), capture_output=True, text=True, check=True).stdout
    assert out.strip() == f"[{str(tmp_path / 'demo.json')!r}] [1, 3] [5, 9]"


@pytest.mark.parametrize('src, fps, window', [(str(WAVE), 30, 33_000), (str(WAVE), 60, 5_000), ('synthetic:?windows=400&rate=300', 30, 5_000)], ids=['wave30', 'wave60', 'synthetic'])
def test_frames_equal_studio_renderer(tmp_path, src, fps, window):
    if not STUDIO.exists():
        pytest.skip(f'{STUDIO} not built')
    out = tmp_path / 'studio.rgb'
    subprocess.run([str(STUDIO), '--render-frames', str(out), src, '--fps', str(fps), '--window-us', str(window)], check=True, capture_output=True)
    studio = np.fromfile(out, np.uint8).reshape(-1, 320, 320, 3)
    ours = ue.to_frames(src, fps=fps, window=window)
    assert ours.shape == studio.shape and ours.dtype == np.uint8
    assert np.array_equal(ours, studio), "SHOW_FRAMES_MUST_EQUAL_STUDIO"


def test_frames_from_events_streams_and_colours():
    ev = ue.open('synthetic:?windows=100&rate=200').read()
    whole, times = ue.to_frames(ev, fps=60, times=True)
    assert len(whole) == len(times) and np.all(np.diff(times)[:-1] == 16_666)
    assert times[-1] == np.asarray(ev)['t'].max() and times[-1] - times[-2] <= 16_666
    assert np.array_equal(ue.to_frames(ue.open('synthetic:?windows=100&rate=200'), fps=60), whole)
    two = ue.to_frames(ev, fps=60, max_frames=2)
    assert np.array_equal(two, whole[:2])
    painted = ue.to_frames(ev, fps=60, polarity_colors=('#FF0000', '#00FF00'), afterglow=False)
    colours = {tuple(c) for c in painted.reshape(-1, 3)}
    assert colours <= {(0xFF, 0, 0), (0, 0xFF, 0), (0x0A, 0x0B, 0x0C)} and len(colours) == 3
    with pytest.raises(ValueError, match='theme'):
        ue.to_frames(ev, theme='nope')


def test_show_writes_png_frames_without_a_window(tmp_path, capsys):
    d = ue.show('synthetic:?windows=100&rate=200', backend='png', out_dir=str(tmp_path / 'f'), fps=60)
    files = sorted(os.listdir(d))
    assert len(files) == len(ue.to_frames('synthetic:?windows=100&rate=200', fps=60))
    assert (Path(d) / files[0]).read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    assert 'frames written to' in capsys.readouterr().err


def test_show_in_the_terminal(capsys):
    n = ue.show('synthetic:?windows=40&rate=200', backend='terminal', fps=30)
    out = capsys.readouterr().out
    assert n == 2 and out.count('\x1b[H') == 2 and '▀' in out


def test_the_book_example_prints_its_transcript():
    page = (REPO / 'docs/src/guides/python-open-show.md').read_text()
    want = page.split('```text\n', 1)[1].split('```', 1)[0]
    got = subprocess.run([sys.executable, str(REPO / 'docs/examples/py/open_show.py')], cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert got == want


def test_the_studio_equivalence_claim_names_its_settings():
    for page in ('docs/src/quickstart.md', 'docs/src/guides/python-open-show.md'):
        blocks = [' '.join(b.split()) for b in re.split(r'\n\n|\n- ', (REPO / page).read_text())]
        claims = [b for b in blocks if 'Studio' in b and ('equal' in b or 'frames Studio renders' in b)]
        named = all(('fps=60' in b or 'frame rate' in b) and 'window' in b and '`all`' in b for b in claims)
        assert claims and named, f'STUDIO_EQUIVALENCE_MUST_NAME_ITS_SETTINGS: {page}: {claims}'
