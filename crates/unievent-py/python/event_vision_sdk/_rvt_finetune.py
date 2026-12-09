import hashlib as _hashlib
import importlib.util as _util
import json as _json
import os as _os
import re as _re
import shutil as _shutil
import sys as _sys
import time as _time

import numpy as _np
import torch as _torch
from torch.nn import functional as _F

from . import open as _open
from ._datasets_torch import Detection
from .datasets import _root, fetch
from .input import _DATASETS
from .rvt import CLASSES, RVT, _checkpoint, _donor, _recipe, _root as _rvt_root, _rvt_code

_KIN = {"rider": "two-wheeler", "bicycle": "two-wheeler", "motorcycle": "two-wheeler", "bus": "car", "truck": "car", "train": "car", "person": "pedestrian"}
_SECTION = {"train": "TRAINING SET", "val": "VALIDATION SET", "test": "TEST SET"}


def _clean(boxes, labels, w, h, least):
    b = _np.array(boxes, _np.float32).reshape(-1, 4)
    c = _np.array(labels, _np.int64).reshape(-1)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    keep = (bw > 0) & (bh > 0) & (bw >= least) & (bh >= least)
    return b[keep], c[keep]


class _Tracks:
    def __init__(self, name, root, split, least, input):
        self.input = input
        spec = _DATASETS.get(name)
        where = name if spec is not None and spec.splits else _os.path.join(_root(root), name, split)
        self.d = Detection(where, split=split, filter=None, input=input, shuffle=False)
        self.w, self.h = self.d.geometry
        self.classes = CLASSES.get(name) or tuple(str(c) for c in range(self.d.num_classes))
        self.least = least
        self.plans = [input.plan(e, self._first(r)) for r, e in enumerate(self.d.ends)]
        self.ends = [_np.asarray([e for e, _ in p], _np.int64) for p in self.plans]
        self.sizes = [len(p) for p in self.plans]
        self.names = list(self.d.recordings)

    def _first(self, r):
        if self.input.anchor != "grid":
            return None
        return int(_np.asarray(next(iter(_open(self.d.recordings[r], **self.d.open_kwargs).stream(n_events=1))))["t"][0])

    def tokens(self, r):
        return self.ends[r]

    def scan(self, r):
        return self.plans[r]

    def windows(self, r, tokens):
        out = _np.empty((len(tokens), self.input.channels, self.h, self.w), self.input.dtype)
        self.d._fill(self.d._reader(r, _np.asarray(tokens, _np.int64)), out, r)
        return out

    def label(self, r, k):
        boxes, labels = self.d.targets[r][k]
        return _clean(boxes, labels, self.w, self.h, self.least)

    def target(self, r, j):
        held = self.plans[r][j][1]
        return self.label(r, held[-1]) if held else (_np.zeros((0, 4), _np.float32), _np.zeros(0, _np.int64))


class _Frames:
    def __init__(self, name, root, split, least, input):
        from ._profiles import load
        self.input = input
        self.d = load(name, split, root=root, download=True)
        self.w, self.h = self.d.geometry
        self.classes = tuple(self.d.classes)
        self.least = least
        info = fetch(name, "info", root, download=True)["path"]
        lines = open(info, encoding="utf-8").read().splitlines()
        start = lines.index(_SECTION[split] + ":")
        self.spans, self.names = [], []
        for line in lines[start + 1:]:
            m = _re.match(r"(rec\d+) from index (\d+) to index (\d+)", line)
            if not m:
                break
            self.names.append(m.group(1))
            self.spans.append((int(m.group(2)), int(m.group(3)) + 1))
        self.sizes = [b - a for a, b in self.spans]
        if self.spans[-1][1] != len(self.d):
            raise ValueError(f"{info}: {split} ends at frame {self.spans[-1][1]}, the archive holds {len(self.d)}")

    def tokens(self, r):
        return _np.arange(*self.spans[r])

    def scan(self, r):
        return [(int(i), (k,)) for k, i in enumerate(self.tokens(r))]

    def windows(self, r, tokens):
        out = _np.zeros((len(tokens), self.input.channels, self.h, self.w), self.input.dtype)
        for j, i in enumerate(tokens):
            ev = self.d.events(int(i))
            t = _np.asarray(ev.t)
            if not len(t):
                continue
            end = int(t[-1]) + 1
            s = int(_np.searchsorted(t, end - self.input.window_us, "left"))
            hist = self.input.builder((self.w, self.h), _np.array([end], _np.int64))
            part = hist.push((_np.asarray(ev.x)[s:], _np.asarray(ev.y)[s:], _np.asarray(ev.p)[s:], t[s:]))
            out[j] = part[0] if len(part) else hist.finish()[0]
        return out

    def target(self, r, k):
        y = self.d.target(self.spans[r][0] + k)
        return _clean(y["boxes"].numpy(), y["labels"].numpy(), self.w, self.h, self.least)

    label = target


def _data(name, root, split, input, least=0):
    from .models import _sample_based
    return (_Frames if _sample_based(name) else _Tracks)(name, root, split, least, input)


def _augment(x, targets, seed, w, h, least):
    rng = _np.random.default_rng(seed)
    out = [(b.copy(), c) for b, c in targets]
    if rng.random() < 0.5:
        x = x[..., ::-1].copy()
        for b, _ in out:
            b[:, [0, 2]] = w - b[:, [2, 0]]
    if rng.random() < 0.8:
        t = _torch.from_numpy(x).float()
        if rng.random() < 0.8:
            z = rng.uniform(1.0, 1.5)
            cw, ch = int(w / z), int(h / z)
            x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
            t = _F.interpolate(t[..., y0:y0 + ch, x0:x0 + cw], size=(h, w), mode="nearest-exact")
            sx, sy, ox, oy = w / cw, h / ch, -x0 * w / cw, -y0 * h / ch
        else:
            z = rng.uniform(1.0, 1.2)
            cw, ch = int(w / z), int(h / z)
            x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
            small = _F.interpolate(t, size=(ch, cw), mode="nearest-exact")
            t = _torch.zeros_like(t)
            t[..., y0:y0 + ch, x0:x0 + cw] = small
            sx, sy, ox, oy = cw / w, ch / h, x0, y0
        x = t.numpy().astype(_np.uint8)
        for b, _ in out:
            b[:, [0, 2]] = b[:, [0, 2]] * sx + ox
            b[:, [1, 3]] = b[:, [1, 3]] * sy + oy
    return x, [_clean(b, c, w, h, least) for b, c in out]


class _Sequences(_torch.utils.data.Dataset):
    def __init__(self, data, length):
        self.data, self.length = data, length

    def __len__(self):
        return 1 << 62

    def __getitem__(self, item):
        r, k, seed = item
        d = self.data
        x = d.windows(r, d.tokens(r)[k:k + self.length])
        x, y = _augment(x, [d.target(r, k + i) for i in range(self.length)], seed, d.w, d.h, d.least)
        return _torch.from_numpy(x), y


class _Plan(_torch.utils.data.Sampler):
    def __init__(self, sizes, steps, batch, length, seed, start=0):
        self.sizes, self.steps, self.batch, self.length, self.seed, self.start = sizes, steps, batch, length, seed, start
        self.usable = [r for r, n in enumerate(sizes) if n >= length]
        self.weights = _np.asarray([sizes[r] - length + 1 for r in self.usable], _np.float64)
        self.weights /= self.weights.sum()
        self.lanes = batch // 2
        self.stream = _np.zeros((steps, self.lanes, 4), _np.int64)
        for lane in range(self.lanes):
            rng = _np.random.default_rng([seed, lane])
            s, walk = 0, 0
            while s < steps:
                for r in rng.permutation(self.usable):
                    for k in range(0, sizes[r] - length + 1, length):
                        if s < steps:
                            self.stream[s, lane] = (r, k, seed * 1_000_003 + lane * 10_007 + walk, k == 0)
                            s += 1
                    walk += 1
                    if s >= steps:
                        break

    def first(self, step):
        mask = _np.ones(self.batch, bool)
        mask[:self.lanes] = self.stream[step, :, 3] == 1
        return mask

    def items(self, step):
        rng = _np.random.default_rng([self.seed, 1000, step])
        out = [tuple(int(v) for v in row[:3]) for row in self.stream[step]]
        for _ in range(self.batch - self.lanes):
            r = int(rng.choice(self.usable, p=self.weights))
            out.append((r, int(rng.integers(0, self.sizes[r] - self.length + 1)), int(rng.integers(1 << 62))))
        return out

    def __iter__(self):
        return (self.items(s) for s in range(self.start, self.steps))

    def __len__(self):
        return self.steps - self.start


def _collate(batch):
    return _torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def _worker(_):
    _torch.set_num_threads(1)


def _targets(rows, device, shrink):
    most = max(len(b) for b, _ in rows)
    out = _torch.zeros(len(rows), most, 5, device=device)
    for i, (b, c) in enumerate(rows):
        b = _torch.as_tensor(b, device=device)
        out[i, :len(b), 0] = _torch.as_tensor(c, device=device, dtype=out.dtype)
        out[i, :len(b), 1] = (b[:, 0] + b[:, 2]) / 2
        out[i, :len(b), 2] = (b[:, 1] + b[:, 3]) / 2
        out[i, :len(b), 3] = b[:, 2] - b[:, 0]
        out[i, :len(b), 4] = b[:, 3] - b[:, 1]
    out[..., 1:] /= shrink
    return out


def _warm(model, classes, geometry, variant, checkpoint):
    donor = _donor(geometry)
    kin = [_KIN.get(c, c) for c in classes]
    mine = [i for i, c in enumerate(kin) if c in CLASSES[donor]]
    rows = [CLASSES[donor].index(kin[i]) for i in mine]
    state = _checkpoint(checkpoint, donor, variant)
    own = model.state_dict()
    same, head, fresh = 0, 0, []
    for k in own:
        v = state.get(k)
        if v is not None and v.shape == own[k].shape and "cls_preds" not in k:
            own[k] = v
            same += 1
        elif v is not None and "cls_preds" in k and rows:
            own[k][mine] = v[rows].to(own[k])
            head += 1
        else:
            fresh.append(k)
    model.load_state_dict(own, strict=True)
    return dict(donor=donor, same_shape=same, head_rows_mapped=head, fresh=fresh, unused=sorted(set(state) - set(own)))


def _evaluator(root):
    path = _os.path.join(root, "utils", "evaluation", "prophesee", "metrics", "coco_eval.py")
    spec = _util.spec_from_file_location("_rvt_coco_eval", path)
    module = _util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_detection


_BOX = _np.dtype([("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"), ("track_id", "<u4"), ("class_confidence", "<f4")])


def _rows(t, boxes, labels, scores=None):
    a = _np.zeros(len(boxes), _BOX)
    a["t"], a["x"], a["y"] = t, boxes[:, 0], boxes[:, 1]
    a["w"], a["h"] = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    a["class_id"] = labels
    a["class_confidence"] = 1.0 if scores is None else scores
    return a


def score(checkpoint, name, data, *, variant="base", rvt_root=None, device=None, log=None, out=None, limit=None):
    log = log or (lambda m: print(m, file=_sys.stderr, flush=True))
    root = _rvt_root(rvt_root)
    m = RVT(checkpoint, dataset=name, variant=variant, rvt_root=root, device=device, score_thresh=0.001, input=data.input, geometry=(data.w, data.h), classes=data.classes)
    gts, dts = [], []
    t0 = _time.time()
    for r in range(len(data.sizes)):
        plan = data.scan(r)
        if limit is not None:
            labelled = [j for j, (_, held) in enumerate(plan) if held][:limit]
            plan = plan[:labelled[-1] + 1] if labelled else []
        m.reset()
        g, d = [], []
        for a in range(0, len(plan), 16):
            part = plan[a:a + 16]
            windows = data.windows(r, [p[0] for p in part])
            for (_, held), det in zip(part, m.step(windows)):
                for k in held:
                    boxes, labels = data.label(r, k)
                    g.append(_rows((k + 1) * 100_000, boxes, labels))
                    d.append(_rows((k + 1) * 100_000, det["boxes"], det["labels"], det["scores"]))
        if g:
            gts.append(_np.concatenate(g))
            dts.append(_np.concatenate(d))
        log(f"score {name} {data.names[r]}: {len(plan)} windows, {_time.time() - t0:.0f}s")
    evaluate = _evaluator(root)
    result = {}
    with _torch.no_grad():
        for label, least in (("official_0.1", 0.1), ("low_0.001", 0.001)):
            with open(_os.devnull, "w") as sink:
                stdout, _sys.stdout = _sys.stdout, sink
                try:
                    kept = [x[x["class_confidence"] >= least] for x in dts]
                    result[label] = {k: float(v) for k, v in evaluate(gts, kept, classes=data.classes, height=data.h, width=data.w, time_tol=1000).items()}
                finally:
                    _sys.stdout = stdout
    result.update(recordings=len(data.sizes), labelled_times=int(sum(len(_np.unique(x["t"])) for x in gts)), boxes=int(sum(len(x) for x in gts)))
    if out:
        _np.savez_compressed(out, **{f"gt{i}": x for i, x in enumerate(gts)}, **{f"dt{i}": x for i, x in enumerate(dts)})
    del m
    _torch.cuda.empty_cache()
    return result


def _atomic(state, path):
    tmp = f"{path}.{_os.getpid()}.tmp"
    _torch.save(state, tmp)
    _os.replace(tmp, path)


def finetune(name, *, input=None, root=None, checkpoint=None, steps=20_000, batch_size=8, sequence=5, lr=1e-4, out=None, variant="base", rvt_root=None,
             device=None, workers=6, evals=4, least=3, seed=42, log=None, score_limit=None):
    input = _recipe(checkpoint, name) if input is None else input
    if not input.native or input.channels != 20 or input.downsample != 1:
        raise ValueError(f"the RVT checkpoints take the 20-channel stacked histogram at full resolution, not {input}")
    log = log or (lambda m: print(m, file=_sys.stderr, flush=True))
    device = _torch.device(device or ("cuda" if _torch.cuda.is_available() else "cpu"))
    out = _os.path.abspath(_os.path.expanduser(_os.fspath(out or f"experiment_{name}_rvt")))
    _os.makedirs(out, exist_ok=True)
    result_path = _os.path.join(out, "result.json")
    if _os.path.exists(result_path):
        return _json.load(open(result_path))
    rvt_root = _rvt_root(rvt_root)
    data = _data(name, root, "train", input, least)
    val = _data(name, root, "val", input)
    val.classes = data.classes
    geometry = (data.w, data.h)
    _torch.manual_seed(seed)
    _np.random.seed(seed)
    _torch.backends.cudnn.benchmark = True
    code = _rvt_code(rvt_root, geometry, len(data.classes), variant)
    model = code["detector"](code["cfg"].model).to(device)
    warm = _warm(model, data.classes, geometry, variant, checkpoint)
    log(f"warm start from {warm['donor']}: {warm['same_shape']} tensors, {warm['head_rows_mapped']} class heads mapped, fresh {warm['fresh']}, unused {warm['unused']}")
    padder = code["padder"](desired_hw=tuple(code["cfg"].model.backbone.in_res_hw))
    shrink = 2 if code["cfg"].dataset.downsample_by_factor_2 else 1
    opt = _torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    sched = _torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, div_factor=20, final_div_factor=10000, pct_start=0.005, cycle_momentum=False,
                                                 anneal_strategy="linear", total_steps=steps)
    scaler = _torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    resume = _os.path.join(out, "resume.pt")
    best = _os.path.join(out, f"rvt-b_{name}.pt")
    start, states, wall, history, top = 0, None, 0.0, [], -1.0
    if _os.path.exists(resume):
        s = _torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        start, wall, history, top = s["step"], s["wall"], s["history"], s["top"]
        states = None if s["states"] is None else [tuple(x.to(device) for x in pair) for pair in s["states"]]
        log(f"resumed at step {start}")
    plan = _Plan(data.sizes, steps, batch_size, sequence, seed, start)
    loader = _torch.utils.data.DataLoader(_Sequences(data, sequence), batch_sampler=plan, num_workers=workers, collate_fn=_collate,
                                          pin_memory=device.type == "cuda", persistent_workers=workers > 0, worker_init_fn=_worker,
                                          prefetch_factor=2 if workers else None)
    marks = {steps * (i + 1) // evals for i in range(evals)}
    log(f"{name}: {len(data.sizes)} train recordings, {sum(data.sizes)} windows, {len(plan.usable)} usable; {steps} steps from {start}, batch {batch_size}, sequence {sequence}, lr {lr}, on {device}")
    step_path = _os.path.join(out, "steps.jsonl")

    def keep(step):
        _atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), step=step,
                     wall=wall + _time.time() - t0, history=history, top=top,
                     states=None if states is None else [tuple(x.cpu() for x in pair) for pair in states]), resume)

    model.train()
    t0, last, seen = _time.time(), _time.time(), start
    step = start
    for x, targets in loader:
        first = _torch.as_tensor(plan.first(step), device=device)
        x = x.to(device, non_blocking=True)[..., shrink - 1::shrink, shrink - 1::shrink]
        if states is not None:
            live = (~first).float().view(-1, 1, 1, 1)
            states = [tuple(v * live for v in pair) for pair in states]
        with _torch.autocast(device.type, dtype=_torch.float16, enabled=device.type == "cuda"):
            parts, rows = [], []
            for t in range(sequence):
                feats, states = model.forward_backbone(x=padder.pad_tensor_ev_repr(x[:, t].float()), previous_states=states)
                valid = [b for b in range(batch_size) if len(targets[b][t][0])]
                if valid:
                    index = _torch.as_tensor(valid, device=device)
                    parts.append({k: v[index] for k, v in feats.items()})
                    rows += [targets[b][t] for b in valid]
            if parts:
                selected = {k: _torch.cat([p[k] for p in parts]) for k in parts[0]}
                _, losses = model.forward_detect(backbone_features=selected, targets=_targets(rows, device, shrink))
                loss = losses["loss"]
        states = [tuple(v.detach() for v in pair) for pair in states]
        if parts:
            if not _torch.isfinite(loss):
                raise RuntimeError(f"loss {loss} at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            _torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        step += 1
        if step % 20 == 0 or step == steps:
            rate = (step - seen) / max(_time.time() - t0, 1e-6)
            with open(step_path, "a") as f:
                f.write(_json.dumps(dict(step=step, of=steps, loss=float(loss.detach()) if parts else None, steps_per_s=round(rate, 3), lr=sched.get_last_lr()[0],
                                         gpu_gb=round(_torch.cuda.max_memory_reserved() / 2 ** 30, 2) if device.type == "cuda" else 0)) + "\n")
            log(f"step {step}/{steps} loss {float(loss.detach()) if parts else float('nan'):.3f} {rate:.2f} steps/s")
        if _time.time() - last >= 600:
            keep(step)
            last = _time.time()
        if step in marks:
            snap = _os.path.join(out, "snap.pt")
            _atomic(model.state_dict(), snap)
            model.eval()
            got = score(snap, name, val, variant=variant, rvt_root=rvt_root, device=device, log=log, limit=score_limit)
            model.train()
            history.append(dict(step=step, val=got))
            log(f"val at {step}: AP {got['official_0.1']['AP']:.4f} AP50 {got['official_0.1']['AP_50']:.4f}")
            if got["official_0.1"]["AP"] > top:
                top = got["official_0.1"]["AP"]
                _shutil.copyfile(snap, best)
                input.save(best, model="rvt", dataset=name, variant=variant, geometry=list(geometry), classes=list(data.classes))
            _os.remove(snap)
            keep(step)
            last = _time.time()
    wall_total = wall + _time.time() - t0
    del loader
    test = _data(name, root, "test", input)
    test.classes = data.classes
    got = score(best, name, test, variant=variant, rvt_root=rvt_root, device=device, log=log, out=_os.path.join(out, "test_boxes.npz"), limit=score_limit)
    digest = _hashlib.sha256()
    with open(best, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    result = dict(dataset=name, task="object detection", classes=list(data.classes), split="test", test=got, val_history=history, checkpoint=best,
                  checkpoint_sha256=digest.hexdigest(), warm_start=warm, steps=steps, batch_size=batch_size, sequence=sequence, lr=lr, seed=seed,
                  least_train_box_px=least, input=input.to_dict(), training_wall_s=wall_total, device=_torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  metric="COCO mAP[.50:.95] by the RVT repository's evaluate_detection over the dataset's own class list, every label box kept, at labelled times")
    tmp = result_path + ".tmp"
    with open(tmp, "w") as f:
        _json.dump(result, f, indent=1)
    _os.replace(tmp, result_path)
    if _os.path.exists(resume):
        _os.remove(resume)
    return result
