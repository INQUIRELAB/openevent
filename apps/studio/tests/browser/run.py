"""Run the real Studio file suites. --check returns 77 when Playwright/Chromium is unavailable.

Install the optional browser dependencies with:
  python3 -m pip install 'playwright>=1.51,<2'
  python3 -m playwright install chromium
STUDIO_BROWSER=firefox (or webkit) selects an installed alternate engine.
The acceptance gate reports NOT RUN until a Chromium process can actually launch.
No camera, Pi, or live sensor operations are used by this driver.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def available():
    engine = os.environ.get('STUDIO_BROWSER', 'chromium')
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Python Playwright unavailable", flush=True)
        return 77
    try:
        with sync_playwright() as pw:
            from observations import launch_browser
            browser = launch_browser(pw)
            browser.close()
    except Exception as error:
        print(engine + " unavailable: " + str(error).splitlines()[0], flush=True)
        return 77
    print("Playwright " + engine + " launches", flush=True)
    return 0


def run(binary, out):
    here = Path(__file__).resolve().parent
    fixture = here.parent / "fixtures/hand_wave2_6chunks.raw"
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    suites = [
        ("calm", "real_studio.py", ["--quick"], "results_file.json"),
        ("classic", "real_studio.py", ["--classic", "--quick"], "results_file_classic.json"),
        ("reach", "reach_calm.py", ["--import", str(fixture), "--snaps", "201"], "reach_file.json"),
        ("controls", "ui_controls.py", [], "ui-controls.json"),
    ]
    for name, script, args, result in suites:
        dest = out / name
        dest.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="studio-data-") as data, (dest / "server.log").open("w") as log:
            server = subprocess.Popen([str(binary), str(fixture), "--port", "0", "--bind", "127.0.0.1", "--data", data],
                                      stdout=log, stderr=log)
            try:
                base = None
                end = time.monotonic() + 30
                while time.monotonic() < end and server.poll() is None:
                    match = re.search(r"Studio on (http://127\.0\.0\.1:\d+)", (dest / "server.log").read_text())
                    if match:
                        base = match[1]
                        break
                    time.sleep(0.1)
                if base is None:
                    raise RuntimeError("Studio did not announce its loopback URL")
                status = subprocess.run([sys.executable, str(here / script), base, str(dest), "file", *args],
                                        timeout=550, check=False).returncode
                report = json.loads((dest / result).read_text())
                passed = (report["passed"] == report["total"]) if "passed" in report else (report["fail"] == 0 and not report["page_errors"])
                if status or not passed:
                    raise RuntimeError(f"suite exit {status}; see {dest / result}")
                print(f"PASS Studio {name} file suite: {dest / result}", flush=True)
            except Exception as error:
                failed.append(name)
                print(f"FAIL Studio {name} file suite: {error}", flush=True)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    return bool(failed)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        raise SystemExit(available())
    if len(sys.argv) != 3:
        raise SystemExit("usage: run.py --check | STUDIO_BINARY OUT_DIR")
    raise SystemExit(run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()))
