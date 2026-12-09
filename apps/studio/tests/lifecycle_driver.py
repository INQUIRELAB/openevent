#!/usr/bin/env python3
"""Exercise the real Studio executable and tracked yield supervisor using scratch locks."""
import argparse
import fcntl
import hashlib
import json
import inspect
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def unused_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def cleanup(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def env_for(root):
    return dict(os.environ, STUDIO_CAMERA_LOCK=str(root / 'camera.lock'),
                STUDIO_TIMING_LOCK=str(root / 'timing.lock'), STUDIO_RUN_ID='lifecycle-test')


def command(binary, root, port):
    return [binary, '--port', str(port), '--dev', str(root / 'absent-camera'),
            '--data', str(root / 'data')]


def ownership(binary):
    with tempfile.TemporaryDirectory(prefix='studio-lifecycle-') as tmp:
        root = Path(tmp)
        env = env_for(root)
        with (root / 'camera.lock').open('w') as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            proc = subprocess.Popen(command(binary, root, unused_port()), env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                try:
                    _, err = proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    raise AssertionError('direct live entrypoint started under another camera owner')
                assert proc.returncode == 75, (proc.returncode, err)
                assert 'camera ownership' in err, err
                assert 'Camera not found' not in err, err
            finally:
                cleanup(proc)
            # Playback must remain usable while an acquisition job owns the physical camera.
            replay = subprocess.Popen([binary, str(root / 'missing-recording.raw'), '--port', str(unused_port()), '--data', str(root / 'file-data')],
                                      env=env, stderr=subprocess.PIPE, text=True)
            try:
                time.sleep(.25)
                assert replay.poll() is None, replay.stderr.read()
            finally:
                cleanup(replay)
        print('PASS: direct live startup refuses occupied camera before opening device')


def readiness(binary):
    with tempfile.TemporaryDirectory(prefix='studio-readiness-') as tmp:
        root = Path(tmp)
        port = unused_port()
        # A file cannot fill an undrained pipe while the debug executable hashes its identity.
        stderr_path = root / 'child.stderr'
        with stderr_path.open('w') as stderr_file:
            proc = subprocess.Popen(command(binary, root, port), env=env_for(root),
                                    stdout=subprocess.DEVNULL, stderr=stderr_file, text=True)
        started = time.monotonic()
        try:
            # Include exec, executable attestation and HTTP startup in the promised 30 seconds.
            deadline = started + 30
            payload = None
            while time.monotonic() < deadline:
                assert proc.poll() is None, 'Studio exited before readiness: status=%s' % proc.returncode
                try:
                    urllib.request.urlopen('http://127.0.0.1:%d/readyz' % port,
                                           timeout=max(.001, min(.5, deadline - time.monotonic())))
                    raise AssertionError('camera without data was reported ready')
                except urllib.error.HTTPError as error:
                    assert error.code == 503, 'no-data readiness must be explicit 503, got %d' % error.code
                    payload = json.loads(error.read())
                    break
                except urllib.error.URLError:
                    time.sleep(min(.05, max(0, deadline - time.monotonic())))
            assert payload is not None, 'readiness endpoint did not start'
            assert payload['ready'] is False, payload
            assert payload['camera_packets'] == 0, payload
            assert payload['pid'] == proc.pid, payload
            assert payload['start_ticks'] > 0 and payload['exe_sha256'], payload
            assert payload['exe_sha256'] == hashlib.sha256(Path('/proc/%d/exe' % proc.pid).read_bytes()).hexdigest(), payload
            # A retry/open delay and HTTP uptime never turn no-data into readiness.
            time.sleep(2.2)
            try:
                urllib.request.urlopen('http://127.0.0.1:%d/readyz' % port, timeout=.5)
                raise AssertionError('delayed camera without data was reported ready')
            except urllib.error.HTTPError as error:
                assert error.code == 503, error.code
                assert json.loads(error.read())['ready'] is False
        except BaseException:
            cleanup(proc)
            print(json.dumps({'observer': 'readiness', 'pid': proc.pid, 'status': proc.returncode,
                              'elapsed_s': time.monotonic() - started,
                              'stderr': stderr_path.read_text(errors='replace')}), file=sys.stderr, flush=True)
            raise
        finally:
            cleanup(proc)
        print('PASS: HTTP readiness fails for missing/delayed camera data with attested process identity')


def inherited(binary):
    with tempfile.TemporaryDirectory(prefix='studio-inherited-') as tmp:
        root = Path(tmp)
        env = env_for(root)
        for locked, correct_inode in [(False, True), (True, False), (True, True)]:
            camera = root / ('camera.lock' if correct_inode else 'wrong.lock')
            canonical_holder = None
            if not correct_inode:
                canonical_holder = (root / 'camera.lock').open('a+')
                fcntl.flock(canonical_holder, fcntl.LOCK_EX)
            with camera.open('a+') as held:
                if locked:
                    fcntl.flock(held, fcntl.LOCK_EX)
                env['STUDIO_CAMERA_LOCK_FD'] = str(held.fileno())
                proc = subprocess.Popen(command(binary, root, unused_port()), env=env,
                                        pass_fds=(held.fileno(),), stderr=subprocess.PIPE, text=True)
                try:
                    if locked and correct_inode:
                        time.sleep(.4)
                        assert proc.poll() is None, proc.stderr.read()
                        # Parent and child share the open file description. Parent closing does not unlock child.
                        held.close()
                        with camera.open('a+') as contender:
                            try:
                                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                raise AssertionError('inherited ownership did not survive parent descriptor close')
                            except BlockingIOError:
                                pass
                    else:
                        _, err = proc.communicate(timeout=2)
                        assert proc.returncode == 75, (locked, correct_inode, proc.returncode, err)
                finally:
                    cleanup(proc)
                    if canonical_holder is not None:
                        canonical_holder.close()
        print('PASS: inherited lock needs exact inode plus existing exclusive lock and survives parent close')


def rows(path):
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except FileNotFoundError:
        return []


def until(predicate, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(.025)
    raise AssertionError('condition was not met within %.1f seconds' % timeout)


def wrapper(script):
    with tempfile.TemporaryDirectory(prefix='studio-wrapper-') as tmp:
        root = Path(tmp)
        child = root / 'child.py'
        child.write_text('#!/usr/bin/env python3\nimport signal,time\nsignal.signal(signal.SIGTERM, lambda *_: exit(0))\nwhile True: time.sleep(.02)\n')
        child.chmod(0o700)
        log = root / 'lifecycle.jsonl'
        env = dict(env_for(root), STUDIO_DIR=str(root), STUDIO_BIN=str(child),
                   STUDIO_LIFECYCLE_LOG=str(log), STUDIO_POLL_S='.025',
                   STUDIO_STOP_WAIT_S='.25', STUDIO_RESTART_S='.1', STUDIO_YIELD_PAUSE_S='.1')
        with (root / 'camera.lock').open('a+') as holder:
            fcntl.flock(holder, fcntl.LOCK_EX)
            proc = subprocess.Popen(['bash', script], env=env, stderr=subprocess.PIPE, text=True)
            try:
                time.sleep(.15)
                assert not any(x['event'] == 'launch' for x in rows(log)), 'launched while lock occupied'
                released = time.monotonic()
                fcntl.flock(holder, fcntl.LOCK_UN)
                first = until(lambda: next((x for x in rows(log) if x['event'] == 'launch'), None), 3)
                assert time.monotonic() - released < 3, 'fixed startup grace consumes recovery budget'
                assert first['pid'] > 0 and first['start_ticks'] > 0 and first['exe_sha256'], first
                # A genuine waiting camera acquisition must trigger yield; hold until wrapper releases timing too.
                waiter = subprocess.Popen(['flock', '-w', '4', str(root / 'camera.lock'),
                                           'flock', '-w', '2', str(root / 'timing.lock'), 'sleep', '.15'])
                assert waiter.wait(timeout=5) == 0, rows(log)
                until(lambda: sum(x['event'] == 'launch' for x in rows(log)) >= 2)
                audit = rows(log)
                old = first['launch_id']
                events = [x['event'] for x in audit if x.get('launch_id') == old]
                assert events == ['launch', 'stop_intent', 'child_exit', 'ownership_release'], events
                assert next(x for x in audit if x['event'] == 'child_exit')['reason'] == 'declared', audit
                second = [x for x in audit if x['event'] == 'launch'][-1]
                os.kill(second['pid'], signal.SIGKILL)
                unexpected = until(lambda: next((x for x in rows(log) if x['event'] == 'child_exit' and x.get('launch_id') == second['launch_id']), None))
                assert unexpected['reason'] == 'unexpected' and unexpected['signal'] == signal.SIGKILL, unexpected
                assert not any(x['event'] == 'stop_intent' and x.get('launch_id') == second['launch_id'] for x in rows(log))
                until(lambda: sum(x['event'] == 'launch' for x in rows(log)) >= 3)
                assert any(x['event'] == 'restart' and x.get('previous_launch_id') == second['launch_id'] for x in rows(log)), rows(log)
                last = [x for x in rows(log) if x['event'] == 'launch'][-1]
                stopped = subprocess.run(['bash', str(Path(script).with_name('stop.sh'))], env=dict(env, STOP_WAIT_S='2'),
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
                assert stopped.returncode == 0 and 'stopped Studio supervisor' in stopped.stdout, stopped
                assert proc.wait(timeout=3) == 0
                final_exit = next(x for x in rows(log) if x['event'] == 'child_exit' and x['launch_id'] == last['launch_id'])
                assert final_exit['reason'] == 'declared' and final_exit['stop_reason'] == 'signal', final_exit
            finally:
                cleanup(proc)
        print('PASS: immediate launch, ordered locks, bounded yield/reap, unexpected exit and restart audit')


def singleton(script):
    with tempfile.TemporaryDirectory(prefix='studio-singleton-') as tmp:
        root = Path(tmp)
        child = root / 'child.py'
        child.write_text('#!/usr/bin/env python3\nimport signal,time\nsignal.signal(signal.SIGTERM, lambda *_: exit(0))\nwhile True: time.sleep(.02)\n')
        child.chmod(0o700)
        log = root / 'lifecycle.jsonl'
        env = dict(env_for(root), STUDIO_DIR=str(root), STUDIO_BIN=str(child), STUDIO_LIFECYCLE_LOG=str(log),
                   STUDIO_POLL_S='.025', STUDIO_STOP_WAIT_S='.25', STUDIO_RESTART_S='.1', STUDIO_YIELD_PAUSE_S='.1')
        first = subprocess.Popen(['bash', script], env=env, stderr=subprocess.PIPE, text=True)
        second = None
        try:
            launch = until(lambda: next((x for x in rows(log) if x['event'] == 'launch'), None))
            # start.sh plus `systemctl enable --now studio`: the second supervisor must not take turns with the first
            second = subprocess.Popen(['bash', script], env=env, stderr=subprocess.PIPE, text=True)
            try:
                _, err = second.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                raise AssertionError('second supervisor kept running: %s' % [x['event'] for x in rows(log)])
            assert second.returncode == 2 and 'already runs' in err, (second.returncode, err)
            time.sleep(.3)
            launches = [x for x in rows(log) if x['event'] == 'launch']
            assert launches == [launch], ('the camera changed hands between supervisors', [x['event'] for x in rows(log)])
            assert not any(x['event'] == 'stop_intent' for x in rows(log)), rows(log)
            assert (root / 'studio.wrapper.pid').read_text().strip() == str(first.pid), 'second supervisor replaced the pid file'
            assert first.poll() is None, first.stderr.read()
            mode = stat.S_IMODE((root / 'camera.lock.supervisor').stat().st_mode)
            assert mode == 0o666, 'a supervisor lock another user cannot open: %o' % mode
        finally:
            if second is not None:
                cleanup(second)
            cleanup(first)
        print('PASS: a second supervisor exits at once and never takes the camera from the first')


def foreign_lock(script):
    with tempfile.TemporaryDirectory(prefix='studio-foreign-lock-') as tmp:
        root = Path(tmp)
        env = dict(env_for(root), STUDIO_DIR=str(root), STUDIO_BIN=str(root / 'never-started'),
                   STUDIO_LIFECYCLE_LOG=str(root / 'lifecycle.jsonl'))
        # A root run leaves a lock file the service user cannot open; a 000 file stands in for it.
        lock = root / 'camera.lock.supervisor'
        lock.touch()
        lock.chmod(0)
        if os.access(lock, os.R_OK):
            print('PASS: skipped, this user can read a 000 file')
            return
        try:
            started = subprocess.run(['bash', script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
        finally:
            lock.chmod(0o600)
        assert started.returncode == 3 and str(lock) in started.stderr and 'Traceback' not in started.stderr, (started.returncode, started.stderr)
        assert not rows(root / 'lifecycle.jsonl'), 'a supervisor without its lock must not launch'
        unit = (Path(script).parent / 'studio.service').read_text()
        assert re.search(r'^RestartPreventExitStatus=(\d+ )*3( |$)', unit, re.M), 'systemd would restart the unusable lock every second'
        print('PASS: an unusable supervisor lock fails once with its path and is not restarted')


def stale_start(script):
    pi = Path(script).parent
    with tempfile.TemporaryDirectory(prefix='studio-stale-start-') as tmp:
        root = Path(tmp)
        for name in ('studio_yield.sh', 'studio_yield.py'):
            (root / name).write_bytes((pi / name).read_bytes())
        child = root / 'event-vision-sdk-studio'
        child.write_text('#!/usr/bin/env python3\nimport signal,time\nsignal.signal(signal.SIGTERM, lambda *_: exit(0))\nwhile True: time.sleep(.02)\n')
        child.chmod(0o700)
        log = root / 'lifecycle.jsonl'
        env = dict(env_for(root), STUDIO_DIR=str(root), STUDIO_LIFECYCLE_LOG=str(log), STUDIO_STOP_WAIT_S='.25')
        # After a power cut another process holds the recorded pid: alive, but a different boot and start time.
        stranger = subprocess.Popen(['sleep', '30'])
        try:
            (root / 'studio.wrapper.pid').write_text('%d\n' % stranger.pid)
            (root / 'studio.wrapper.identity.json').write_text(json.dumps(dict(pid=stranger.pid, start_ticks=1, boot_id='an-earlier-boot')) + '\n')
            started = subprocess.run(['bash', str(pi / 'start.sh')], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
            assert started.returncode == 0 and 'already runs' not in started.stdout, started
            launch = until(lambda: next((x for x in rows(log) if x['event'] == 'launch'), None))
            identity = json.loads((root / 'studio.wrapper.identity.json').read_text())
            assert identity['pid'] != stranger.pid and launch['wrapper_pid'] == identity['pid'], (identity, launch)
            again = subprocess.run(['bash', str(pi / 'start.sh')], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
            assert again.returncode == 0 and 'already runs, pid %d' % identity['pid'] in again.stdout, again
            stopped = subprocess.run(['bash', str(pi / 'stop.sh')], env=dict(env, STOP_WAIT_S='3'), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
            assert stopped.returncode == 0 and 'stopped Studio supervisor' in stopped.stdout, stopped
        finally:
            cleanup(stranger)
            identity_file = root / 'studio.wrapper.identity.json'
            if identity_file.exists():
                subprocess.run(['bash', str(pi / 'stop.sh')], env=dict(env, STOP_WAIT_S='3'), timeout=5)
        print('PASS: start.sh ignores a reused pid from an earlier boot and starts its own supervisor')


def terminal(binary):
    with tempfile.TemporaryDirectory(prefix='studio-terminal-') as tmp:
        root = Path(tmp)
        log = root / 'lifecycle.jsonl'
        fixture = Path(__file__).parent / 'fixtures' / 'hand_wave2_6chunks.raw'
        port = unused_port()
        env = dict(env_for(root), STUDIO_LIFECYCLE_LOG=str(log))
        proc = subprocess.Popen([binary, '--dev', 'replay:' + str(fixture), '--port', str(port), '--data', str(root / 'data')],
                                env=env, stderr=subprocess.PIPE, text=True)
        try:
            until(lambda: any(x['event'] == 'binary_launch' for x in rows(log)))
            # Exercise actual live acquisition through the replay backend before requesting TERM.
            deadline = time.monotonic() + 5
            while True:
                try:
                    state = json.load(urllib.request.urlopen('http://127.0.0.1:%d/api/v1/state' % port, timeout=.5))
                    if state.get('source', {}).get('state') == 'streaming':
                        break
                except OSError:
                    pass
                assert time.monotonic() < deadline, 'replay acquisition did not begin'
                time.sleep(.05)
            proc.terminate()
            _, stderr = proc.communicate(timeout=12)
            assert proc.returncode == 0, (proc.returncode, stderr)
            audit = rows(log)
            names = [x['event'] for x in audit]
            assert 'terminal_accounting' in names, (names, stderr)
            assert names.index('terminal_accounting') < names.index('binary_exit'), names
            exit_row = next(x for x in audit if x['event'] == 'binary_exit')
            assert exit_row['live_joined'] is True, exit_row
            terminal_row = next(x for x in audit if x['event'] == 'terminal_accounting')
            assert terminal_row['launch_id'] == exit_row['launch_id'], terminal_row
            assert terminal_row['accounting'], terminal_row
        finally:
            cleanup(proc)
        print('PASS: SIGTERM joins real live acquisition and retains attested terminal accounting before exit')


def wrapper_failure(script):
    with tempfile.TemporaryDirectory(prefix='studio-wrapper-failure-') as tmp:
        root = Path(tmp)
        log = root / 'lifecycle.jsonl'
        child = root / 'child.py'
        child.write_text('#!/usr/bin/env python3\nimport time\nwhile True: time.sleep(.05)\n')
        child.chmod(0o700)
        env = dict(env_for(root), STUDIO_DIR=str(root), STUDIO_BIN=str(child), STUDIO_LIFECYCLE_LOG=str(log), STUDIO_STOP_WAIT_S='.25')
        proc = subprocess.Popen(['bash', script], env=env, stderr=subprocess.PIPE, text=True)
        managed = None
        managed_start = None
        try:
            launch = until(lambda: next((x for x in rows(log) if x['event'] == 'launch'), None))
            managed = launch['pid']
            managed_start = launch['start_ticks']
            # Break the real audit destination after spawn. This formerly abandoned the live child.
            log.rename(root / 'before-failure.jsonl')
            log.mkdir()
            waiter = subprocess.Popen(['flock', '-w', '3', str(root / 'camera.lock'), 'true'])
            _, stderr = proc.communicate(timeout=5)
            assert proc.returncode != 0, stderr
            assert waiter.wait(timeout=4) == 0, stderr
            assert not Path('/proc/%d' % managed).exists(), 'supervisor abandoned managed live child'
            assert 'supervisor_error' in stderr and 'child_exit' in stderr and 'ownership_release' in stderr, stderr
            for lock_path in (root / 'camera.lock', root / 'timing.lock'):
                with lock_path.open('a+') as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            cleanup(proc)
            if managed is not None and Path('/proc/%d/stat' % managed).exists():
                fields = Path('/proc/%d/stat' % managed).read_text().rsplit(') ', 1)[1].split()
                if int(fields[19]) == managed_start:
                    os.kill(managed, signal.SIGKILL)
        print('PASS: actual audit-write failure reaps owned child and releases both locks with stderr audit')


def admission(script):
    worker = """import inspect,json,runpy,signal,sys,time
from pathlib import Path
module=runpy.run_path(sys.argv[1],run_name='studio_admission_fixture')
arm_log=Path(sys.argv[2])
real_setitimer=signal.setitimer
def observe_timer(which, seconds, *args):
    before=time.monotonic()
    previous=real_setitimer(which, seconds, *args)
    after=time.monotonic()
    if which == signal.ITIMER_REAL:
        path=sys._getframe(1).f_locals['path']
        with arm_log.open('a') as stream:
            stream.write(json.dumps(dict(lock_path=str(path),wait_s=seconds,before_s=before,after_s=after))+'\\n')
    return previous
signal.setitimer=observe_timer
sys.argv=['studio_yield.py']
main=module['main']
if 'wait_s' in inspect.signature(main).parameters:
    assert inspect.signature(main).parameters['wait_s'].default == 5400
    main(wait_s=2)
else:
    main()
"""
    for blocked_lock in ('camera.lock', 'timing.lock'):
        with tempfile.TemporaryDirectory(prefix='studio-admission-') as tmp:
            root = Path(tmp)
            log = root / 'lifecycle.jsonl'
            arm_log = root / 'timer-arms.jsonl'
            child = root / 'never-start.py'
            child.write_text('#!/usr/bin/env python3\nraise RuntimeError("camera opened before ownership")\n')
            child.chmod(0o700)
            env = dict(env_for(root), STUDIO_DIR=str(root), STUDIO_BIN=str(child), STUDIO_LIFECYCLE_LOG=str(log))
            with (root / blocked_lock).open('a+') as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                started = time.monotonic()
                proc = subprocess.Popen([sys.executable, '-c', worker, str(Path(script).with_suffix('.py')), str(arm_log)],
                                        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    inode = os.fstat(held.fileno()).st_ino
                    def blocked_waiter():
                        for line in Path('/proc/locks').read_text().splitlines():
                            fields = line.split()
                            if len(fields) > 6 and fields[1] == '->' and fields[5] == str(proc.pid) and fields[6].endswith(':%d' % inode):
                                return line
                        return None
                    # Startup is separate from the actual admission clock. This hook calls the real
                    # setitimer unchanged; its receipt identifies when the blocked lock's clock starts.
                    def timer_arm():
                        assert proc.poll() is None, 'supervisor exited before timer arm: status=%s' % proc.returncode
                        return next((row for row in rows(arm_log) if row['lock_path'] == str(root / blocked_lock)), None)
                    armed = until(timer_arm, 30)
                    assert armed['wait_s'] == 2, ('actual admission timer was not armed', armed)
                    observed = until(blocked_waiter, max(.001, armed['after_s'] + 2 - time.monotonic()))
                    print('Actual kernel blocked waiter before deadline:', observed, flush=True)
                    if blocked_lock == 'timing.lock':
                        with (root / 'camera.lock').open('a+') as contender:
                            try:
                                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                raise AssertionError('timing was acquired before exclusive camera ownership')
                            except BlockingIOError:
                                pass
                    try:
                        _, stderr = proc.communicate(timeout=max(.001, armed['after_s'] + 4 - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        raise AssertionError('supervisor remained kernel-blocked beyond injected admission bound on ' + blocked_lock)
                    elapsed = time.monotonic() - armed['before_s']
                    assert 1.9 <= elapsed < 4, (elapsed, armed, 'process_startup_s', armed['before_s'] - started)
                    assert proc.returncode != 0, stderr
                    audit = rows(log)
                    timeout = [row for row in audit if row['event'] == 'admission_timeout']
                    assert len(timeout) == 1 and timeout[0]['lock_path'] == str(root / blocked_lock), ('bounded wait lacks matching timeout receipt', audit)
                    assert timeout[0]['wait_s'] == 2 and timeout[0]['reason'] == 'lock_wait_timeout', timeout
                    assert any(row['event'] == 'supervisor_error' for row in audit), audit
                    exit_rows = [row for row in audit if row['event'] == 'supervisor_exit']
                    assert len(exit_rows) == 1 and exit_rows[0]['status'] == 1 and exit_rows[0]['reason'] == 'lock_wait_timeout', ('supervisor timeout exit cause/status was not retained', audit)
                    assert exit_rows[0]['launch_id'] == timeout[0]['launch_id'], audit
                    assert not any(row['event'] == 'launch' for row in audit), audit
                    if blocked_lock == 'timing.lock':
                        assert any(row['event'] == 'ownership_release' for row in audit), ('camera ownership was not explicitly released after timing timeout', audit)
                        with (root / 'camera.lock').open('a+') as released:
                            fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    # Test driver's lock remains held throughout; timeout must never break another holder.
                    with (root / blocked_lock).open('a+') as external:
                        try:
                            fcntl.flock(external, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            raise AssertionError('supervisor broke the external ownership lock')
                        except BlockingIOError:
                            pass
                except BaseException:
                    cleanup(proc)
                    _, stderr = proc.communicate(timeout=5)
                    print(json.dumps({'observer': 'admission', 'pid': proc.pid, 'status': proc.returncode,
                                      'blocked_lock': blocked_lock, 'elapsed_s': time.monotonic() - started,
                                      'timer_arms': rows(arm_log), 'audit': rows(log), 'stderr': stderr}), file=sys.stderr, flush=True)
                    raise
                finally:
                    cleanup(proc)
    print('PASS: real kernel camera/timing admission waits are bounded, ordered, audited and release own camera')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['ownership', 'readiness', 'inherited', 'wrapper', 'terminal', 'wrapper_failure', 'admission', 'singleton', 'stale_start', 'foreign_lock'])
    p.add_argument('artifact')
    args = p.parse_args()
    globals()[args.mode](args.artifact)
