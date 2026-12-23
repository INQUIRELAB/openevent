"""Score a stream-dump file with the upstream evaluator, overall and per stream-age bin.

usage: python score_bins.py <repo_root> <dump.pkl> <out.json> [bin_s=10]
Age = frames since the recording's evaluated stream started x 50 ms. The overall number must
equal the AP upstream logged for the same run.
"""
import json
import pickle
import sys
from contextlib import redirect_stdout
import io

import numpy as np

root, dump, out = sys.argv[1], sys.argv[2], sys.argv[3]
bin_s = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
sys.path.insert(0, root + "/RVT")
from utils.evaluation.prophesee.evaluation import evaluate_list  # noqa: E402

labels, preds, ages, hw = [], [], [], None
with open(dump, "rb") as f:
    while True:
        try:
            d = pickle.load(f)
        except EOFError:
            break
        hw = d["hw"]
        labels += d["labels"]
        preds += d["preds"]
        ages += d["ages"]
ages = np.asarray(ages)
age_s = ages * 0.05


def ap(idx):
    with redirect_stdout(io.StringIO()):
        m = evaluate_list(result_boxes_list=[preds[i] for i in idx], gt_boxes_list=[labels[i] for i in idx],
                          height=hw[0], width=hw[1], apply_bbox_filters=True, downsampled_by_2=False, camera="gen1")
    return {k: float(v) for k, v in m.items()}


res = {"dump": dump, "hw": list(hw), "n_frames": len(labels), "n_boxes": int(sum(len(l) for l in labels)),
       "max_age_s": float(age_s.max()), "all": ap(np.arange(len(labels))), "bins": []}
edges = list(np.arange(0, 60.0 + bin_s, bin_s)) + [1e9]
for lo, hi in zip(edges[:-1], edges[1:]):
    idx = np.flatnonzero((age_s >= lo) & (age_s < hi))
    if len(idx) == 0:
        continue
    r = ap(idx)
    res["bins"].append({"lo_s": float(lo), "hi_s": float(hi), "n_frames": int(len(idx)),
                        "n_boxes": int(sum(len(labels[i]) for i in idx)), "AP": r["AP"], "AP_50": r.get("AP_50")})
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({"all_AP": res["all"]["AP"], "bins": [(b["lo_s"], b["n_frames"], round(b["AP"], 4)) for b in res["bins"]]}))
