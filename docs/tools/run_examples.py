import argparse
import fnmatch
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
FENCE = re.compile(r"^```python[^\n]*\n(.*?)^```", re.S | re.M)
NO_RUN = re.compile(r"<!--\s*no-run:\s*(.*?)\s*-->")
INCLUDE = re.compile(r"^\s*\{\{#include\s+([^}\s]+)\s*\}\}\s*$")
MARK = "@@RUN_EXAMPLES@@"


def expand(value):
    return os.path.expanduser(os.path.expandvars(value)) if isinstance(value, str) else value


def substitute(src, paths):
    for key in sorted(paths, key=len, reverse=True):
        target = expand(paths[key])
        for q in ('"', "'"):
            src = src.replace(q + key + q, q + target + q)
    return src


def resolve_arg(arg, paths, workdir):
    if isinstance(arg, str) and arg.startswith("@"):
        return expand(paths[arg[1:]])
    if isinstance(arg, str) and arg.startswith("%"):
        return os.path.join(workdir, arg[1:])
    return expand(arg)


def collect(config):
    units, seen = [], set()
    src_root = os.path.join(REPO, "docs", "src")
    for dirpath, _, files in sorted(os.walk(src_root)):
        for name in sorted(files):
            if not name.endswith(".md"):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, REPO).replace(os.sep, "/")
            text = open(path, encoding="utf-8").read()
            inline = []
            for m in FENCE.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                before = text[:m.start()].rstrip().splitlines()
                skip = NO_RUN.search(before[-1]) if before else None
                body = m.group(1)
                inc = INCLUDE.match(body.strip()) if body.strip().count("\n") == 0 else None
                uid = f"{rel}:{line}"
                if skip:
                    units.append({"id": uid, "kind": "block", "status": "skip", "reason": skip.group(1)})
                elif inc:
                    script = os.path.normpath(os.path.join(dirpath, inc.group(1)))
                    if script not in seen:
                        seen.add(script)
                        units.append({"id": uid, "kind": "include", "script": script, "page": rel})
                else:
                    inline.append({"id": uid, "code": body})
            if inline:
                units.append({"id": rel, "kind": "page", "blocks": inline})
    for pattern in config.get("script_globs", []):
        base = os.path.join(REPO, os.path.dirname(pattern))
        for dirpath, _, files in sorted(os.walk(base)):
            for name in sorted(files):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, REPO).replace(os.sep, "/")
                if fnmatch.fnmatch(rel, pattern) and full not in seen:
                    seen.add(full)
                    units.append({"id": rel, "kind": "script", "script": full})
    return units


def script_config(config, script):
    rel = os.path.relpath(script, REPO).replace(os.sep, "/")
    return rel, config.get("scripts", {}).get(rel, {})


def make_workdir(scratch):
    work = tempfile.mkdtemp(prefix="run_", dir=scratch)
    for entry in os.listdir(REPO):
        if not entry.startswith("."):
            os.symlink(os.path.join(REPO, entry), os.path.join(work, entry))
    return work


def build_env(config, extra, short):
    env = dict(os.environ)
    for k, v in {**config.get("env", {}), **extra}.items():
        env[k] = expand(v)
    if short:
        env["UE_DOCS_SHORT"] = "1"
        for k, v in config.get("short", {}).items():
            env["UE_DOCS_SHORT_" + k.upper()] = str(v)
    return env


def run_process(cmd, env, cwd, timeout):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr, time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        return None, out, err + f"\ntimeout after {timeout} s", time.time() - t0


def tail(text, n=12):
    return "\n".join(text.strip().splitlines()[-n:])


def run_script(unit, config, args, scratch):
    rel, sc = script_config(config, unit["script"])
    if "skip" in sc:
        return [{"id": unit["id"], "status": "skip", "reason": sc["skip"], "seconds": 0.0}]
    paths = config.get("paths", {})
    short = args.short and "short" in sc
    if short:
        paths = {**paths, **sc["short"].get("paths", {})}
    work = make_workdir(scratch)
    source = substitute(open(unit["script"], encoding="utf-8").read(), paths)
    copy = os.path.join(work, "_" + os.path.basename(unit["script"]))
    with open(copy, "w", encoding="utf-8") as f:
        f.write(source)
    python = expand(sc.get("python", config.get("python", sys.executable)))
    cmd = [python, copy] + [resolve_arg(a, paths, work) for a in sc.get("args", [])]
    if sc.get("shim") or short or sc.get("gpu"):
        cmd = [python, os.path.abspath(__file__), "--shim"] + cmd[1:]
    if sc.get("gpu") and config.get("gpu_wrap"):
        cmd = [resolve_arg(a, paths, work).replace("{log}", os.path.join(scratch, os.path.basename(rel) + ".guard.log"))
               for a in config["gpu_wrap"]] + cmd
    env = build_env(config, {**sc.get("env", {}), **(config.get("gpu_env", {}) if sc.get("gpu") else {})}, short)
    code, out, err, secs = run_process(cmd, env, work, sc.get("timeout", args.timeout))
    shutil.rmtree(work, ignore_errors=True)
    record = {"id": unit["id"], "status": "pass" if code == 0 else "fail", "seconds": round(secs, 2),
              "stdout_tail": tail(out, 8)}
    if short:
        record["mode"] = "short"
    if code != 0:
        record["error"] = tail(err, 25)
    expect = sc.get("expect")
    if code == 0 and expect and not re.search(expect, out):
        record.update(status="fail", error=f"output does not match {expect!r}")
    return [record]


def run_page(unit, config, args, scratch):
    work = make_workdir(scratch)
    paths = config.get("paths", {})
    blocks = [{"id": b["id"], "code": substitute(b["code"], paths)} for b in unit["blocks"]]
    driver = os.path.join(work, "_page.json")
    with open(driver, "w", encoding="utf-8") as f:
        json.dump(blocks, f)
    env = build_env(config, {}, False)
    cmd = [expand(config.get("python", sys.executable)), os.path.abspath(__file__), "--page", driver]
    code, out, err, secs = run_process(cmd, env, work, args.timeout)
    shutil.rmtree(work, ignore_errors=True)
    results = {}
    for line in out.splitlines():
        if line.startswith(MARK):
            r = json.loads(line[len(MARK):])
            results[r["id"]] = r
    records = []
    for b in unit["blocks"]:
        r = results.get(b["id"])
        if r is None:
            r = {"id": b["id"], "status": "fail", "seconds": 0.0, "error": tail(err, 25) or "page process ended before this block"}
        records.append(r)
    return records


def page_driver(path):
    blocks = json.load(open(path, encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    import io
    import traceback
    for b in blocks:
        t0 = time.time()
        buf = io.StringIO()
        real = sys.stdout
        sys.stdout = buf
        try:
            exec(compile(b["code"], b["id"], "exec"), namespace)
            status, error = "pass", None
        except BaseException:
            status, error = "fail", tail(traceback.format_exc(), 25)
        finally:
            sys.stdout = real
        record = {"id": b["id"], "status": status, "seconds": round(time.time() - t0, 2), "stdout_tail": tail(buf.getvalue(), 8)}
        if error:
            record["error"] = error
        print(MARK + json.dumps(record), flush=True)


def shim(argv):
    if os.environ.get("UE_DOCS_SHORT") == "1":
        import functools
        import numpy as np
        import torch
        import event_vision_sdk as evs
        epochs = int(os.environ.get("UE_DOCS_SHORT_EPOCHS", "1"))
        fit = evs.models.fit
        evs.models.fit = functools.wraps(fit)(lambda model, dataset, **kw: fit(model, dataset, **{**kw, "epochs": epochs}))

        class Capped(torch.utils.data.Subset):
            def __getattr__(self, name):
                if name in ("dataset", "indices"):
                    raise AttributeError(name)
                return getattr(self.dataset, name)

        def capped(cls):
            def make(*a, **kw):
                ds = cls(*a, **kw)
                split = kw.get("split", "train")
                cap = int(os.environ.get(f"UE_DOCS_SHORT_{'TRAIN' if split == 'train' else 'VAL'}_WINDOWS", "512"))
                if len(ds) <= cap:
                    return ds
                print(f"short mode: {cls.__name__} {split} capped to {cap} of {len(ds)} samples, {epochs} epoch(s)", file=sys.stderr, flush=True)
                return Capped(ds, np.linspace(0, len(ds) - 1, cap).astype(int).tolist())
            return make

        for name in ("Detection", "NMNIST"):
            setattr(evs.datasets, name, capped(getattr(evs.datasets, name)))
    cap = os.environ.get("UE_DOCS_GPU_CAP_MIB")
    if cap:
        import torch
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
            torch.cuda.set_per_process_memory_fraction(min(1.0, (int(cap) - 600) / total))
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--shim":
        return shim(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "--page":
        return page_driver(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "examples.json"))
    ap.add_argument("--out", default="examples_report.json")
    ap.add_argument("--only", default="*")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--scratch", default=None)
    args = ap.parse_args()
    config = json.load(open(args.config, encoding="utf-8"))
    scratch = tempfile.mkdtemp(prefix="run_examples_", dir=expand(args.scratch) if args.scratch else None)
    t0 = time.time()
    records = []
    for unit in collect(config):
        if not fnmatch.fnmatch(unit["id"], args.only):
            continue
        if args.no_gpu and "script" in unit and script_config(config, unit["script"])[1].get("gpu"):
            unit = {**unit, "status": "skip", "reason": "needs a GPU (--no-gpu)"}
        if unit.get("status") == "skip":
            records.append({"id": unit["id"], "status": "skip", "reason": unit["reason"], "seconds": 0.0})
        elif unit["kind"] == "page":
            records.extend(run_page(unit, config, args, scratch))
        elif not os.path.exists(unit["script"]):
            records.append({"id": unit["id"], "status": "fail", "seconds": 0.0, "error": f"included file {unit['script']} is missing"})
        else:
            records.extend(run_script(unit, config, args, scratch))
        r = records[-1]
        print(f"{r['status']:4} {r['seconds']:8.2f}s {r['id']}" + (f"  ({r.get('reason')})" if r["status"] == "skip" else ""), flush=True)
    counts = {s: sum(r["status"] == s for r in records) for s in ("pass", "fail", "skip")}
    report = {"mode": "short" if args.short else "full", "short_settings": config.get("short") if args.short else None,
              "seconds": round(time.time() - t0, 1), "counts": counts, "results": records}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({"counts": counts, "seconds": report["seconds"]}))
    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
