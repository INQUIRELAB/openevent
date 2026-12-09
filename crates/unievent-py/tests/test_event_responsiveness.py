"""Long event operations let Python threads and signal handlers run."""
import sys
import pytest
import numpy as np
import event_vision_sdk as ue


from _controlled_native import run_native


def test_today_event_operations_release_gil():
    assert run_native(  # PYTHON_EVENTS_GIL
'''
import numpy as np
import event_vision_sdk as ue
from _controlled_native import progress_during
n = 200_003
x = np.zeros(n, dtype="u2")
p = np.zeros(n, dtype="u1")
t = np.arange(n, dtype="i8")
records = np.zeros(n, dtype=ue.EVENT_DTYPE)
records["t"] = t
soa = ue.Events.from_arrays(x, x, p, t, (1, 1))
aos = ue.Events.from_records(records, (1, 1))
calls = (lambda: soa.as_aos(), lambda: aos.as_soa(), lambda: soa.copy(),
         lambda: ue.Events.from_arrays(x, x, p, t, (1, 1)),
         lambda: ue.Events.from_records(records, (1, 1)))
for call in calls:
    result = progress_during(call, point="events.chunk")
    assert len(result) == n
    assert result.t[0] == 0 and result.t[-1] == n - 1
''')


def test_event_conversion_checks_signals_before_completion():
    assert run_native(  # PYTHON_EVENTS_SIGNAL_BOUNDARY
'''
import numpy as np
import event_vision_sdk as ue
from _controlled_native import armed, interrupt_during
n = 200_003
z = np.zeros(n, dtype="u2")
e = ue.Events.from_arrays(z, z, np.zeros(n, dtype="u1"), np.arange(n, dtype="i8"), (1, 1))
interrupt_during(e.as_aos, point="events.chunk", block_at=1)
# An interrupted conversion must not publish its partial cache. Observe actual
# batch work on the retry, instead of inferring it from the retry's duration.
with armed("events.chunk", block_at=0) as retry:
    converted = e.as_aos()
    assert retry.hits == 4, ("interrupted conversion cached a partial result", retry.hits)
assert converted.t[-1] == n - 1
''')


def test_event_chunk_boundaries_preserve_views_and_error_indices():
    n = 65_539
    x = np.arange(n, dtype="i8") % 7
    y = np.arange(n, dtype="i8") % 5
    p = np.arange(n, dtype="i8") % 2
    t = np.arange(n, dtype="i8")
    t[65_536] = -1  # A descent exactly across the batch boundary.
    e = ue.Events.from_arrays(x, y, p, t, (7, 5))
    section = e[3:-2]
    for converted in (section.as_aos(), section.as_aos().as_soa(), section.copy()):
        for name, expected in zip(("x", "y", "p", "t"), (x, y, p, t)):
            np.testing.assert_array_equal(converted[name], expected[3:-2])
        assert converted.geometry == (7, 5)
    # Nonmonotonic window keeps its stream-order scan semantics across the boundary.
    assert len(e.window(65_537, 65_539)) == 2
    invalid = x.copy()
    invalid[65_537] = 7
    error = None
    try:
        ue.Events.from_arrays(invalid, y, p, t, (7, 5))
    except ValueError as caught:
        error = caught
    assert error is not None and "65537" in str(error)
    empty = np.empty((2, 0), dtype="u8")
    assert len(ue.Events.from_arrays(empty, empty, empty, empty, (1, 1))) == 0

@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_concurrent_layout_conversion_shares_complete_cache():
    assert run_native(  # PYTHON_CONCURRENT_CACHE_ORDER
'''
import numpy as np
import event_vision_sdk as ue
from _controlled_native import progress_during
n = 200_003
z = np.zeros(n, dtype="u2")
e = ue.Events.from_arrays(z, z, np.zeros(n, dtype="u1"), np.arange(n, dtype="i8"), (1, 1))
results = []
# The second conversion completes while the first is suspended inside a batch.
first = progress_during(lambda: e.as_aos().records, point="events.chunk",
                        action=lambda: results.append(e.as_aos().records))
assert len(results) == 1
assert np.shares_memory(first, results[0])
assert first["t"][-1] == n - 1
''')
