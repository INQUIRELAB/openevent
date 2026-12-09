"""Tonic 1.7 file readers, vectorized; AEDAT4 goes through the SDK's native reader."""
import os
import struct

import numpy as np

__all__ = [
    "events_struct", "get_aer_events_from_file", "make_structured_array", "read_aedat4", "read_aedat_header_from_file",
    "read_davis_346", "read_dvs_128", "read_dvs_346mini", "read_dvs_ibm", "read_dvs_red", "read_mnist_file",
]

events_struct = np.dtype([("x", np.int16), ("y", np.int16), ("t", np.int64), ("p", bool)])

_AEDAT4_DTYPE = np.dtype([("t", "<u8"), ("x", "<u2"), ("y", "<u2"), ("on", "?")])


def make_structured_array(*args, dtype=events_struct):
    assert not isinstance(args[-1], np.dtype), "The `dtype` must be provided as a keyword argument."
    assert len(args) == len(dtype.names)
    out = np.empty_like(args[0], dtype=dtype)
    for arg, name in zip(args, dtype.names):
        out[name] = arg
    return out


def read_mnist_file(bin_file, dtype, is_stream=False):
    if is_stream:
        raw = np.frombuffer(bin_file.read(), dtype=np.uint8)
    else:
        raw = np.fromfile(bin_file, dtype=np.uint8)
    raw = raw[: len(raw) // 5 * 5].reshape(-1, 5).astype(np.uint32)
    y = raw[:, 1]
    overflow = y == 240
    ts = ((raw[:, 2] & 127) << 16) | (raw[:, 3] << 8) | raw[:, 4]
    if overflow.any():
        ts = ts + (np.cumsum(overflow, dtype=np.uint32) << np.uint32(13))
    keep = ~overflow
    return make_structured_array(raw[keep, 0], y[keep], ts[keep], (raw[keep, 2] & 128) >> 7, dtype=dtype)


def read_aedat4(in_file):
    from ... import read
    ev = read(os.fspath(in_file), format="aedat4")
    out = np.empty(len(ev), _AEDAT4_DTYPE)
    out["t"], out["x"], out["y"], out["on"] = ev["t"], ev["x"], ev["y"], ev["p"]
    return out


def read_aedat_header_from_file(filename):
    filename = os.path.expanduser(filename)
    assert os.path.isfile(filename), f"The .aedat file '{filename}' does not exist."
    version = None
    start_timestamp = None
    with open(filename, "rb") as f:
        data_start = f.tell()
        while f.read(1) == b"#":
            text = f.readline().decode("latin-1")
            if "!AER-DAT" in text:
                version = float(text[text.find("!AER-DAT") + 8:].strip())
            elif "Creation time:" in text:
                start_timestamp = int(text.split()[4])
            data_start = f.tell()
    return version, data_start, start_timestamp


def get_aer_events_from_file(filename, data_version, data_start):
    filename = os.path.expanduser(filename)
    assert os.path.isfile(filename), "The .aedat file does not exist."
    with open(filename, "rb") as f:
        f.seek(data_start)
        if 2 <= data_version < 3:
            return np.fromfile(f, np.dtype([("address", ">u4"), ("timeStamp", ">u4")]))
        if data_version > 3:
            kind = np.dtype([("address", "<u4"), ("timeStamp", "<u4")])
            parts = []
            while True:
                header = f.read(28)
                if len(header) < 28:
                    break
                parts.append(np.fromfile(f, kind, struct.unpack("I", header[16:20])[0]))
            return np.concatenate(parts) if parts else np.zeros(0, kind)
    raise ValueError(f"AEDAT version {data_version} is not read by this reader")


def _aer(filename):
    version, start, stamp = read_aedat_header_from_file(filename)
    ev = get_aer_events_from_file(filename, version, start)
    return ev["address"], ev["timeStamp"], stamp


def read_dvs_128(filename):
    a, t, _ = _aer(filename)
    return (128, 128), make_structured_array(a >> 8 & 127, a >> 1 & 127, t, a & 1)


def read_dvs_ibm(filename):
    a, t, _ = _aer(filename)
    return (128, 128), make_structured_array(a >> 17 & 8191, a >> 2 & 8191, t, a >> 1 & 1)


def read_dvs_red(filename):
    a, t, _ = _aer(filename)
    return (346, 260), make_structured_array(a >> 17 & 32767, a >> 2 & 32767, t, a >> 1 & 1)


def read_davis_346(filename):
    a, t, stamp = _aer(filename)
    x = 346 - 1 - ((a & 4190208) >> 12)
    y = 260 - 1 - ((a & 2143289344) >> 22)
    return (346, 260), stamp, make_structured_array(x, y, t, (a & 2048) >> 11)


def read_dvs_346mini(filename):
    a, t, _ = _aer(filename)
    return (132, 104), make_structured_array(a >> 22 & 511, a >> 12 & 1023, t, a >> 11 & 1)
