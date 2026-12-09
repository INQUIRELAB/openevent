import pathlib
import re

STUBS = pathlib.Path(__file__).parent.parent / "python" / "event_vision_sdk"
SOURCE = pathlib.Path(__file__).parent.parent / "src" / "archive.rs"


def test_the_archive_cache_default_is_128_mib_in_the_library_and_its_stubs():
    stubs = {f.name: re.findall(r"archive_cache_bytes: int = (\d+)", f.read_text()) for f in (STUBS / "_native.pyi", STUBS / "__init__.pyi")}
    built = re.search(r"pub const CACHE_BYTES: u64 = (\d+) << 20;", SOURCE.read_text())
    assert built and int(built.group(1)) << 20 == 128 << 20, f"ARCHIVE_CACHE_DEFAULT_IS_128_MIB: {built and built.group(0)}"
    assert all(v and all(int(x) == 128 << 20 for x in v) for v in stubs.values()), f"ARCHIVE_CACHE_STUBS_MATCH_THE_LIBRARY: {stubs}"
