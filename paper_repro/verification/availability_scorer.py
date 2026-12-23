"""Causal Availability AP prediction selector for real-time and accelerated replay.

At each ground-truth label timestamp t_label, assigns the detection output from the most
recent prediction whose completion timestamp satisfies t_done <= t_label. If no prediction
has completed by t_label, assigns an empty detection array.
"""
import argparse
from bisect import bisect_right
from typing import Dict, List, Sequence, Tuple

import numpy as np


def empty_detections() -> np.ndarray:
    return np.zeros((0, 6), dtype=np.float32)


def select_causal_predictions(
    label_timestamps_us: Sequence[int],
    pred_done_timestamps_us: Sequence[int],
    pred_boxes: Sequence[np.ndarray],
) -> Tuple[List[np.ndarray], Dict[str, object]]:
    """Map each label timestamp to the latest prediction completed at or before t_label."""
    assert len(pred_done_timestamps_us) == len(pred_boxes)
    done_sorted = list(pred_done_timestamps_us)
    assert all(done_sorted[i] <= done_sorted[i + 1] for i in range(len(done_sorted) - 1)), (
        "pred_done_timestamps_us must be non-decreasing"
    )

    assigned: List[np.ndarray] = []
    stale_count = 0
    empty_count = 0
    prev_idx = -1
    fresh_ticks = 0
    for t_lbl in label_timestamps_us:
        idx = bisect_right(done_sorted, int(t_lbl)) - 1
        if idx < 0:
            assigned.append(empty_detections())
            empty_count += 1
        else:
            assigned.append(np.asarray(pred_boxes[idx], dtype=np.float32))
            if idx == prev_idx:
                stale_count += 1
            else:
                fresh_ticks += 1
                prev_idx = idx
    stats = {
        "n_labels": len(label_timestamps_us),
        "n_fresh": fresh_ticks,
        "n_stale_reused": stale_count,
        "n_empty_before_first": empty_count,
        "fresh_fraction": fresh_ticks / max(len(label_timestamps_us), 1),
    }
    return assigned, stats


def selftest() -> None:
    labels = [40_000, 56_000, 100_000, 150_000]
    done = [56_000, 118_000]
    b0 = np.array([[10.0, 20.0, 50.0, 60.0, 0.9, 0.0]], dtype=np.float32)
    b1 = np.array([[14.0, 22.0, 54.0, 62.0, 0.85, 0.0]], dtype=np.float32)
    assigned, st = select_causal_predictions(labels, done, [b0, b1])
    assert assigned[0].shape == (0, 6)
    assert np.array_equal(assigned[1], b0)
    assert np.array_equal(assigned[2], b0)
    assert np.array_equal(assigned[3], b1)
    assert st["n_empty_before_first"] == 1 and st["n_fresh"] == 2 and st["n_stale_reused"] == 1
    print("PASS availability_scorer selftest:", st)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args()
    selftest()
