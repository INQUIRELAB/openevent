"""Regression checks for integer conversion at the Python input boundary."""
import numpy as np
import event_vision_sdk as ue


def test_today_unsigned_timestamps_do_not_wrap():
    maximum = np.iinfo(np.int64).max
    for timestamp in (maximum + 1, np.iinfo(np.uint64).max):
        columns = {"x": np.array([0], dtype="u2"), "y": np.array([0], dtype="u2"),
                   "p": np.array([1], dtype="u1"), "t": np.array([timestamp], dtype="u8")}
        records = np.zeros(1, dtype=[("x", "u2"), ("y", "u2"), ("p", "u1"), ("t", "u8")])
        records["t"] = timestamp
        calls = (
            lambda: ue.Events.from_arrays(**columns, geometry=(1, 1)),
            lambda: ue.Events.from_records(records, geometry=(1, 1)),
            lambda: ue.encode(columns, geometry=(1, 1), format="evt21"),
        )
        for call in calls:
            error = None
            try:
                call()
            except Exception as caught:
                error = caught
            assert isinstance(error, ValueError), "unsigned timestamp overflow was accepted or raised the wrong exception"
    accepted = ue.Events.from_arrays([0], [0], [1], np.array([maximum], dtype="u8"), (1, 1))
    assert accepted.t[0] == maximum
    negative = ue.Events.from_arrays([0], [0], [1], np.array([np.iinfo(np.int64).min], dtype="i8"), (1, 1))
    assert negative.t[0] == np.iinfo(np.int64).min