"""A reusable event buffer for whole reads: :class:`Arena`."""
import numpy as np

from ._native import EVENT_DTYPE, Recording
from ._native import open as _open


class Arena:
    """One ``EVENT_DTYPE`` buffer that whole reads decode into and reuse.

    ``read`` returns a view of the buffer's first rows; the next ``read`` overwrites them, so copy what must outlive
    it. A recording larger than the buffer is read again into a buffer a quarter larger than it needs; views from
    before keep the old buffer alive. Reused memory is already mapped, so the time of a read does not depend on how
    many free huge pages the host has.
    """

    def __init__(self, events=0):
        self._buf = np.empty(int(events), dtype=EVENT_DTYPE)

    @property
    def capacity(self):
        """Rows the buffer holds before a read has to grow it."""
        return len(self._buf)

    def read(self, source, **open_kwargs):
        """Decode a whole recording (a :class:`Recording` or what :func:`open` takes) into the buffer and return a view of its events."""
        recording = source if isinstance(source, Recording) else _open(source, **open_kwargs)
        read_into = getattr(recording, "_read_reuse", recording.read_into)
        n = read_into(self._buf)
        while n > len(self._buf):
            self._buf = np.empty(n + n // 4, dtype=EVENT_DTYPE)
            n = read_into(self._buf)
        return self._buf[:n]
