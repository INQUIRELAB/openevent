#!/usr/bin/env python3
"""Supervise one live Studio, yielding ordered locks to real waiters and retaining its lifecycle."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


DIRECTORY = Path(os.environ.get('STUDIO_DIR', str(Path.home() / '.local' / 'share' / 'openevent-studio')))
BINARY = Path(os.environ.get('STUDIO_BIN', str(DIRECTORY / 'event-vision-sdk-studio')))
CAMERA = Path(os.environ.get('STUDIO_CAMERA_LOCK', '/tmp/genx_camera.lock'))
TIMING = Path(os.environ.get('STUDIO_TIMING_LOCK', '/tmp/pi_timing.lock'))
# One supervisor per camera lock: a second one would wait on the camera, and each would yield to the other forever.
SUPERVISOR = Path(str(CAMERA) + '.supervisor')
ALREADY_RUNNING = 2
LOCK_UNUSABLE = 3
LOG = Path(os.environ.get('STUDIO_LIFECYCLE_LOG', str(DIRECTORY / 'studio_lifecycle.jsonl')))
POLL = max(.01, float(os.environ.get('STUDIO_POLL_S', '.1')))
STOP_WAIT = max(.05, float(os.environ.get('STUDIO_STOP_WAIT_S', '20')))
RESTART = max(0, float(os.environ.get('STUDIO_RESTART_S', '1')))
YIELD_PAUSE = max(0, float(os.environ.get('STUDIO_YIELD_PAUSE_S', '.1')))
BOOT = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
STOP_SIGNAL = None
WAITING_ACQUIRE = False


class AcquisitionStopped(Exception):
    pass


class AdmissionTimeout(TimeoutError):
    def __init__(self, path, wait_s):
        self.lock_path = str(path)
        self.wait_s = wait_s
        super().__init__('ownership admission timed out after %gs: %s' % (wait_s, path))


def process_identity(pid):
    fields = Path('/proc/%d/stat' % pid).read_text().rsplit(') ', 1)[1].split()
    start = int(fields[19])
    digest = hashlib.sha256()
    with open('/proc/%d/exe' % pid, 'rb') as executable:
        for block in iter(lambda: executable.read(1024 * 1024), b''):
            digest.update(block)
    return dict(schema=1, boot_id=BOOT, pid=pid, start_ticks=start,
                parent_pid=int(fields[1]), exe_sha256=digest.hexdigest(),
                launch_id='%s:%d:%d' % (BOOT, pid, start),
                run_id=os.environ.get('STUDIO_RUN_ID', 'manual'),
                service_id=os.environ.get('STUDIO_SERVICE_ID', os.environ.get('INVOCATION_ID', 'manual')),
                wrapper_pid=os.getpid())


def emit(event, identity, **extra):
    row = dict(identity, event=event, unix_s=time.time(), monotonic_s=time.monotonic(), **extra)
    encoded = (json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode()
    # One append syscall keeps complete JSON rows intact alongside the binary's audit rows.
    try:
        descriptor = os.open(str(LOG), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(descriptor, encoded)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        # Preserve the event even when the primary audit destination fails. The main finally still
        # stops and reaps this supervisor's child before releasing either canonical lock.
        sys.stderr.write(encoded.decode())
        sys.stderr.flush()
        raise


def cleanup_emit(event, identity, **extra):
    try:
        emit(event, identity, **extra)
    except OSError:
        pass


def request_stop(signum, _frame):
    global STOP_SIGNAL
    STOP_SIGNAL = signum
    if WAITING_ACQUIRE:
        raise AcquisitionStopped()


def inherited(path, variable):
    raw = os.environ.get(variable)
    if raw is None:
        return None
    original = int(raw)
    descriptor = os.dup(original)
    want = path.stat()
    got = os.fstat(descriptor)
    if (want.st_dev, want.st_ino) != (got.st_dev, got.st_ino):
        os.close(descriptor)
        raise RuntimeError('%s names the wrong lock file' % variable)
    with path.open('a+b') as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe, fcntl.LOCK_UN)
            os.close(descriptor)
            raise RuntimeError('%s has no existing exclusive ownership' % variable)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(descriptor)
        raise
    # The duplicate owns the inherited description; close this process's original copy too.
    os.close(original)
    return descriptor


def acquire(path, variable, wait_s):
    global WAITING_ACQUIRE
    held = inherited(path, variable)
    if held is not None:
        # Inheritance is used for the first acquisition only. Subsequent launches acquire independently.
        os.environ.pop(variable, None)
        return held
    descriptor = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()
    def timed_out(_signum, _frame):
        raise AdmissionTimeout(path, wait_s)
    try:
        WAITING_ACQUIRE = True
        if STOP_SIGNAL is not None:
            raise AcquisitionStopped()
        # The supervisor itself is an attested /proc/locks waiter and becomes the lock owner.
        # Raising from SIGALRM interrupts the actual blocking flock; polling would hide the waiter.
        signal.signal(signal.SIGALRM, timed_out)
        signal.setitimer(signal.ITIMER_REAL, wait_s)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        return descriptor
    except AcquisitionStopped:
        os.close(descriptor)
        return None
    except BaseException:
        os.close(descriptor)
        raise
    finally:
        WAITING_ACQUIRE = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, max(.000001, previous_timer[0] - (time.monotonic() - started)), previous_timer[1])


def has_waiter(descriptor):
    stat = os.fstat(descriptor)
    wanted = (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino)
    for line in Path('/proc/locks').read_text().splitlines():
        parts = line.split()
        if len(parts) < 9 or parts[1] != '->':
            continue
        try:
            major, minor, inode = parts[6].split(':')
            actual = (int(major, 16), int(minor, 16), int(inode))
        except (ValueError, IndexError):
            continue
        if actual == wanted:
            return True
    return False


def release(locks, identity):
    # Child has exited and been reaped before either exclusive lock is released.
    errors = []
    while locks:
        descriptor = locks.pop()
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError as error:
            errors.append(str(error))
        finally:
            try:
                os.close(descriptor)
            except OSError as error:
                errors.append(str(error))
    emit('ownership_release', identity, camera_lock=str(CAMERA), timing_lock=str(TIMING))
    if errors:
        raise RuntimeError('ownership release errors: %s' % '; '.join(errors))


def stop_child(child, identity, reason):
    emit('stop_intent', identity, reason=reason, requested_signal=STOP_SIGNAL if reason == 'signal' else signal.SIGTERM)
    try:
        child.send_signal(signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        return child.wait(timeout=STOP_WAIT)
    except subprocess.TimeoutExpired:
        emit('stop_escalation', identity, reason=reason, signal=signal.SIGKILL)
        child.kill()
        return child.wait(timeout=3)


def sole_supervisor():
    # Held until this process exits; never passed to the child (pass_fds names only the two ownership locks).
    # flock needs only a read descriptor. An existing file opens without O_CREAT, which protected_regular refuses
    # on another user's /tmp file; a new one is made 0666 so a run as another user (sudo, then the service) opens it.
    try:
        descriptor = os.open(str(SUPERVISOR), os.O_RDONLY)
    except FileNotFoundError:
        descriptor = os.open(str(SUPERVISOR), os.O_RDONLY | os.O_CREAT, 0o666)
        try:
            os.fchmod(descriptor, 0o666)
        except PermissionError:
            pass
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    return descriptor


def main(wait_s=5400):
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        held = sole_supervisor()
    except PermissionError as error:
        print('cannot open the supervisor lock %s (%s): another user, for example a sudo run, created it. '
              'Remove it (sudo rm %s) and start Studio again' % (SUPERVISOR, error.strerror, SUPERVISOR), file=sys.stderr)
        raise SystemExit(LOCK_UNUSABLE)
    if held is None:
        print('another Studio supervisor already runs for %s; this one exits without waiting for the camera' % CAMERA, file=sys.stderr)
        raise SystemExit(ALREADY_RUNNING)
    if 'STUDIO_TIMING_LOCK_FD' in os.environ and 'STUDIO_CAMERA_LOCK_FD' not in os.environ:
        raise RuntimeError('timing lock inherited without prior camera ownership')
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, request_stop)
    wrapper_identity = process_identity(os.getpid())
    emit('supervisor_launch', wrapper_identity, admission_wait_s=wait_s)
    (DIRECTORY / 'studio.wrapper.pid').write_text(str(os.getpid()) + '\n')
    (DIRECTORY / 'studio.wrapper.identity.json').write_text(json.dumps(wrapper_identity) + '\n')
    previous = None
    locks = []
    child = None
    identity = wrapper_identity
    try:
        while STOP_SIGNAL is None:
            camera = acquire(CAMERA, 'STUDIO_CAMERA_LOCK_FD', wait_s)
            if camera is None:
                break
            locks.append(camera)
            timing = acquire(TIMING, 'STUDIO_TIMING_LOCK_FD', wait_s)
            if timing is None:
                break
            locks.append(timing)
            if STOP_SIGNAL is not None:
                break
            env = dict(os.environ, STUDIO_CAMERA_LOCK=str(CAMERA), STUDIO_TIMING_LOCK=str(TIMING),
                       STUDIO_CAMERA_LOCK_FD=str(camera), STUDIO_TIMING_LOCK_FD=str(timing),
                       STUDIO_LIFECYCLE_LOG=str(LOG), STUDIO_LIFECYCLE_MANAGED='1')
            if previous is not None:
                emit('restart', wrapper_identity, previous_launch_id=previous)
            with (DIRECTORY / 'studio.log').open('ab', buffering=0) as output:
                child = subprocess.Popen([str(BINARY), *sys.argv[1:]], env=env,
                                         pass_fds=(camera, timing), stdin=subprocess.DEVNULL,
                                         stdout=output, stderr=output)
                try:
                    identity = process_identity(child.pid)
                except (FileNotFoundError, ProcessLookupError):
                    # Retain an identity failure rather than silently accepting an unauditable launch.
                    failed_pid = child.pid
                    status = child.wait()
                    child = None
                    emit('launch_failed', wrapper_identity, child_pid=failed_pid, status=status, reason='child_identity_unavailable')
                    release(locks, wrapper_identity)
                    time.sleep(RESTART)
                    continue
                emit('launch', identity, camera_lock=str(CAMERA), timing_lock=str(TIMING))
                (DIRECTORY / 'studio.pid').write_text(str(child.pid) + '\n')
                reason = None
                while child.poll() is None:
                    if STOP_SIGNAL is not None:
                        reason = 'signal'
                        break
                    if has_waiter(camera) or has_waiter(timing):
                        reason = 'camera_yield'
                        break
                    time.sleep(POLL)
                status = stop_child(child, identity, reason) if reason else child.wait()
                emit('child_exit', identity, reason='declared' if reason else 'unexpected',
                     status=status if status >= 0 else None, signal=-status if status < 0 else None,
                     stop_reason=reason)
                child = None
                (DIRECTORY / 'studio.pid').unlink(missing_ok=True)
                release(locks, identity)
                previous = identity['launch_id']
            if STOP_SIGNAL is None:
                time.sleep(YIELD_PAUSE if reason == 'camera_yield' else RESTART)
    finally:
        error = sys.exc_info()[1]
        if isinstance(error, AdmissionTimeout):
            cleanup_emit('admission_timeout', wrapper_identity, reason='lock_wait_timeout', lock_path=error.lock_path, wait_s=error.wait_s)
        if error is not None:
            cleanup_emit('supervisor_error', identity, reason=str(error))
        if child is not None:
            reason = 'supervisor_error' if error is not None else 'signal'
            if child.poll() is None:
                cleanup_emit('stop_intent', identity, reason=reason, requested_signal=signal.SIGTERM)
                try:
                    child.terminate()
                    child.wait(timeout=STOP_WAIT)
                except subprocess.TimeoutExpired:
                    cleanup_emit('stop_escalation', identity, reason=reason, signal=signal.SIGKILL)
                    child.kill()
                    child.wait(timeout=3)
                except BaseException as cleanup_error:
                    cleanup_emit('supervisor_cleanup_error', identity, reason=str(cleanup_error))
                    # Popen signals only its own unreaped child; an exited/reused PID is polled first.
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=3)
            status = child.wait()
            cleanup_emit('child_exit', identity, reason='declared' if error is not None or STOP_SIGNAL else 'unexpected',
                         status=status if status >= 0 else None, signal=-status if status < 0 else None,
                         stop_reason=reason if error is not None or STOP_SIGNAL else None)
        if locks:
            try:
                release(locks, identity)
            except BaseException as cleanup_error:
                cleanup_emit('supervisor_cleanup_error', identity, reason=str(cleanup_error))
        for name in ('studio.pid', 'studio.wrapper.pid', 'studio.wrapper.identity.json'):
            try:
                (DIRECTORY / name).unlink(missing_ok=True)
            except OSError as cleanup_error:
                cleanup_emit('supervisor_cleanup_error', identity, reason=str(cleanup_error))
        cleanup_emit('supervisor_exit', wrapper_identity, status=1 if error is not None else 0,
                     reason='lock_wait_timeout' if isinstance(error, AdmissionTimeout) else 'error' if error is not None else 'signal' if STOP_SIGNAL else 'completed')


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:
        print('Studio supervisor failed: %s' % error, file=sys.stderr)
        raise
