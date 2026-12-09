import ctypes, pathlib, sys

lib = ctypes.CDLL(sys.argv[1])
src_dir = pathlib.Path(sys.argv[2])
tb = sys.argv[3]


def fnv(b):
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


parts = {"rvt": ("evt3_decode.cuh", "rvt.cu"), "live": ("live.cu", "\n", "stem.cu")}
for name, files in parts.items():
    src = b"".join(f.encode() if f == "\n" else (src_dir / f).read_bytes() for f in files)
    prog = ctypes.c_void_p()
    assert lib.nvrtcCreateProgram(ctypes.byref(prog), src, b"rvt.cu", 0, None, None) == 0
    opts = [b"--gpu-architecture=compute_75", b"-std=c++17", b"-DTB=" + tb.encode()]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, log)
    if rc:
        sys.exit(f"{name}: {log.value.decode()}")
    lib.nvrtcGetPTXSize(prog, ctypes.byref(n))
    ptx = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetPTX(prog, ptx)
    major, minor = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    head = f"// src-fnv {fnv(src):016x} nvrtc {major.value}.{minor.value}\n"
    (src_dir / f"{name}.ptx").write_bytes(head.encode() + ptx.value)
    print(name, head.strip(), len(ptx.value))
