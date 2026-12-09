//! `cargo xtask ci [--quick] [--host-only] [--data-root <dir>] [--milestone <M>]`: the acceptance gate, Linux hosts only.
//! `cargo xtask examples [--data-root <dir>]` runs just the book example build and transcript checks.
//! `cargo xtask sanitize` opts into nightly Rust ASan and bundled C ASan/UBSan tests.
//! Every step runs, a table closes the run, and the exit code is non-zero when any step fails. `--quick` skips the
//! mutation step, which then reads NOT RUN. `--milestone` names the milestone the obligation step requires complete;
//! without it the step holds phase A and lists the complete milestones.
//!
//! Configurations covered: the host test build with default features (tests, and every build script's native-link
//! directives), the T0 crates with no default features on the T0 targets, and all-features metadata for package names
//! and licences. Phase B adds a build of each optional feature set and of the T0 targets to the native-link check.

mod examples;
mod perf;
mod sanitize;
mod wheel;

use cargo_metadata::{CargoOpt, Message, Metadata, MetadataCommand};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The I10 inventory: every environment read, or `use` that imports from `env` or renames `env` or `option_env`,
/// allowed in the workspace members other than xtask: variable or `use` path, the files that may hold it, its effect on event counts (only
/// `NO_COUNT_EFFECT` is accepted), and why.
fn target_dir(ws: &Path) -> PathBuf {
    target_dir_from(ws, std::env::var_os("CARGO_TARGET_DIR"))
}

fn target_dir_from(ws: &Path, set: Option<std::ffi::OsString>) -> PathBuf {
    set.filter(|s| !s.is_empty()).map_or_else(|| ws.join("target"), |s| ws.join(s))
}

const ENV_ALLOW: &[(&str, &[&str], &str, &str)] = &[
    ("STUDIO_RUN_ID", &["apps/studio/src/ownership.rs"], NO_COUNT_EFFECT, "Studio lifecycle and readiness run identity only; decoding and event or recording counts are unchanged"),
    ("STUDIO_SERVICE_ID", &["apps/studio/src/ownership.rs"], NO_COUNT_EFFECT, "Studio lifecycle and readiness service identity only; decoding and event or recording counts are unchanged"),
    ("INVOCATION_ID", &["apps/studio/src/ownership.rs"], NO_COUNT_EFFECT, "systemd service identity fallback for Studio audit receipts; event and recording counts are unchanged"),
    ("STUDIO_LIFECYCLE_LOG", &["apps/studio/src/ownership.rs"], NO_COUNT_EFFECT, "append-only lifecycle receipt destination; event decoding and recording accounting are unchanged"),
    ("STUDIO_CAMERA_LOCK", &["apps/studio/src/ownership.rs"], NO_COUNT_EFFECT, "camera ownership lock path for admission and isolated tests; admitted event decoding and recording counts are unchanged"),
    ("STUDIO_TIMING_LOCK", &["apps/studio/src/ownership.rs"], NO_COUNT_EFFECT, "timing ownership lock path for ordered admission and isolated tests; admitted event decoding and recording counts are unchanged"),
    ("STUDIO_CAMERA_LOCK_FD", &["apps/studio/src/ownership.rs"], NO_COUNT_EFFECT, "descriptor for validated inherited camera ownership before opening the device; event decoding and recording counts are unchanged"),
    ("STUDIO_TIMING_LOCK_FD", &["apps/studio/src/ownership.rs"], NO_COUNT_EFFECT, "descriptor for validated inherited timing ownership after camera ownership; event decoding and recording counts are unchanged"),
    ("STUDIO_BROWSER_PYTHON", &["apps/studio/tests/topbar_layout.rs", "apps/studio/tests/camera_panel_web.rs"], NO_COUNT_EFFECT, "test-only: interpreter for the optional real-browser pointer guard; event and recording counts are unchanged"),
    ("STUDIO_BROWSER", &["apps/studio/tests/topbar_layout.rs"], NO_COUNT_EFFECT, "test-only: an explicit browser selection requires the real pointer guard to execute; event and recording counts are unchanged"),
    ("EVENT_VISION_SDK_HDF5_LIFETIME_CHILD", &["crates/unievent-datasets/src/tests.rs"], NO_COUNT_EFFECT, "test-only: select isolated HDF5 library-lifetime child; event counts are unchanged"),
    ("EVENT_VISION_SDK_HDF5_LIBRARY", &["crates/unievent-datasets/src/hdf5.rs", "crates/unievent-datasets/src/tests.rs"], NO_COUNT_EFFECT, "explicit libhdf5 path for dataset event lists; the checked stored event extent and values are unchanged"),
    ("EVENT_VISION_SDK_FORMAT_PATH", &["crates/unievent-open/src/external.rs"], NO_COUNT_EFFECT, "directories of format plug-in manifests; adds readers and writers, every built-in format decodes and counts as before"),
    ("EVENT_VISION_SDK_SOURCE_PATH", &["crates/unievent-open/src/sources.rs"], NO_COUNT_EFFECT, "directories of source plug-in manifests; adds schemes, every built-in source and format decodes and counts as before"),
    ("EVENT_VISION_SDK_SQLITE_LIBRARY", &["crates/unievent-datasets/src/sqlite.rs"], NO_COUNT_EFFECT, "explicit sqlite3 path for read-only ROS2 storage; the checked message/event values are unchanged"),
    ("EVENT_VISION_SDK_CI_TIME_SCALE", &["apps/studio/src/live.rs", "crates/unievent-backend-imx636/tests/fake.rs"], NO_COUNT_EFFECT, "test-only: a CI runner widens the live timing tests' limits by this factor (default 1); product thresholds and event counts are unchanged"),
    ("STUDIO_PERF", &["apps/studio/src/perf.rs"], NO_COUNT_EFFECT, "explicit opt-in aggregate Studio stage diagnostics; no event or recording counts change"),
    ("STUDIO_PERF_RENDER_DELAY_US", &["apps/studio/src/perf.rs"], NO_COUNT_EFFECT, "explicit diagnostics-only render overload; source and recording event counts are unchanged"),
    ("EVENT_VISION_SDK_HDF5_AUTO_CHILD", &["crates/unievent-hdf5/src/auto_policy_tests.rs"], NO_COUNT_EFFECT, "test-only: select the isolated real-affinity HDF5 automatic-policy child"),
    ("EVENT_VISION_SDK_USB_RELAUNCHED", &["crates/unievent-usb-host/src/preflight.rs"], NO_COUNT_EFFECT, "marks the one relaunch after first-use USB provisioning; no event decoding or counting"),
    ("SUDO_USER", &["crates/unievent-usb-host/src/lib.rs"], NO_COUNT_EFFECT, "names the invoking user for the USB camera group; no event decoding or counting"),
    ("USER", &["crates/unievent-usb-host/src/lib.rs", "crates/unievent-usb-host/src/preflight.rs"], NO_COUNT_EFFECT, "names the user for the USB camera group; no event decoding or counting"),
    ("SystemRoot", &["crates/unievent-usb-host/src/lib.rs"], NO_COUNT_EFFECT, "Windows system directory for the USB driver binding tools; no event decoding or counting"),
    ("ProgramData", &["crates/unievent-usb-host/src/lib.rs"], NO_COUNT_EFFECT, "Windows directory for the recorded USB binding; no event decoding or counting"),
    ("EVENT_VISION_SDK_DOUBLE_MAP", &["crates/unievent-py/src/buf.rs", "crates/unievent-py/src/seal.rs", "crates/unievent-py/src/slab.rs"], NO_COUNT_EFFECT, "the slab mode requires it to be 0; double-mapped buffer switch (0 turns pairs off), read once; it selects how exported event buffers are sealed, decoded events and counts unchanged"),
    ("LIVE_CPUS", &["crates/unievent-cli/src/live_detect.rs"], NO_COUNT_EFFECT, "CPU numbers the live detector pins its threads to; scheduling only, event and recording counts unchanged"),
    ("LIVE_GPU", &["crates/unievent-cli/src/live_detect.rs"], NO_COUNT_EFFECT, "live detector fills its input tensor on the GPU when 1; same windows, event and recording counts unchanged"),
    ("LIVE_NVRTC", &["crates/unievent-cli/src/live_detect.rs"], NO_COUNT_EFFECT, "NVRTC library paths for the live detector GPU fill; kernel loading only, event counts unchanged"),
    ("REPLAY_SPIN", &["crates/unievent-cli/src/replay.rs"], NO_COUNT_EFFECT, "replay busy-waits between packets when set; pacing only, event counts unchanged"),
    ("REPLAY_SRC_CPU", &["crates/unievent-cli/src/replay.rs"], NO_COUNT_EFFECT, "CPU number the replay source thread pins to; scheduling only, event counts unchanged"),
    ("REPLAY_SRC_QUEUE", &["crates/unievent-cli/src/replay.rs"], NO_COUNT_EFFECT, "queue depth between the replay source thread and the sender; pacing only, event counts unchanged"),
    ("REPLAY_DROPS", &["crates/unievent-cli/src/replay.rs"], NO_COUNT_EFFECT, "file listing packets the replay skips to emulate a measured drop log; a test replay input, the reader and its counts unchanged"),
        ("EVS_GPU_CACHE_DIR", &["crates/unievent-gpu/src/cuda.rs"], NO_COUNT_EFFECT, "fallback directory for compiled GPU kernels; kernel loading only, event counts unchanged"),
    ("EVS_GPU_CHUNK_MB", &["crates/unievent-gpu/src/stream.rs"], NO_COUNT_EFFECT, "streaming GPU input chunk size in MiB; chunking granularity only, the same tensors"),
    ("EVS_GPU_SPARSE", &["crates/unievent-gpu/src/stream_sparse.rs"], NO_COUNT_EFFECT, "sparse schedule interval filter toggle for streaming GPU builder; scheduling only, the same tensors"),
    ("EVS_GPU_FILEPAR", &["crates/unievent-gpu/src/stream.rs"], NO_COUNT_EFFECT, "parallel file-reading toggle for streaming GPU builder; scheduling only, the same tensors"),
    ("EVENT_VISION_SDK_KERNEL_CACHE", &["crates/unievent-gpu/src/cuda.rs"], NO_COUNT_EFFECT, "directory for compiled GPU kernels, 0 turns the disk cache off; kernel loading only, event counts unchanged"),
    ("XDG_CACHE_HOME", &["crates/unievent-gpu/src/cuda.rs"], NO_COUNT_EFFECT, "default parent of the compiled GPU kernel cache; kernel loading only, event counts unchanged"),
    ("LOCALAPPDATA", &["crates/unievent-gpu/src/cuda.rs"], NO_COUNT_EFFECT, "Windows parent of the compiled GPU kernel cache; kernel loading only, event counts unchanged"),
    ("EVENT_VISION_SDK_PTX", &["crates/unievent-gpu/src/cuda.rs"], NO_COUNT_EFFECT, "forces the embedded PTX instead of NVRTC when 1; the same kernel source, event counts unchanged"),
    ("EVENT_VISION_SDK_PLANE_THREADS", &["crates/unievent-gpu/src/lib.rs"], NO_COUNT_EFFECT, "GPU plane fill block size, power of two from 64 to 1024; launch shape only, the same tensors"),
    ("LIVE_GPU_PROF", &["crates/unievent-gpu/src/live.rs"], NO_COUNT_EFFECT, "prints per-stage GPU timings of the live fill when 1; timing output only, event counts unchanged"),
    ("NVRTC", &["crates/unievent-gpu/src/tests.rs"], NO_COUNT_EFFECT, "NVRTC library path for the GPU unit tests; kernel loading only, event counts unchanged"),
    ("<non-literal>", &["crates/unievent-gpu/src/tests.rs"], NO_COUNT_EFFECT, "GPU unit test tuning knobs read through env_or (repetitions and sizes of timing loops); test parameters only"),
    ("FMT", &["crates/unievent-gpu/src/tests.rs"], NO_COUNT_EFFECT, "recording format for an opt-in GPU measurement test; selects the decoder for the named files, counts follow the file"),
    ("LIST", &["crates/unievent-gpu/src/tests.rs"], NO_COUNT_EFFECT, "file of recording paths for an opt-in GPU measurement test; test input only, the reader unchanged"),
    ("OLD_SRC", &["crates/unievent-gpu/src/tests.rs"], NO_COUNT_EFFECT, "earlier rvt.cu for an opt-in GPU refactor equality test; test input only, the reader unchanged"),
    ("PAIRS", &["crates/unievent-gpu/src/tests.rs"], NO_COUNT_EFFECT, "which kernel pairs an opt-in GPU equality test compares; test selection only"),
    ("OUT", &["crates/unievent-gpu/src/tests.rs"], NO_COUNT_EFFECT, "output file of an opt-in GPU measurement test; reporting only, event counts unchanged"),
    ("CORNERS_GPU_REQUIRED", &["crates/unievent-gpu/tests/corners_gpu.rs"], NO_COUNT_EFFECT, "makes the corner GPU tests fail instead of skip when no GPU loads; test strictness only"),
    ("CORNERS_RAW", &["crates/unievent-gpu/tests/corners_gpu.rs"], NO_COUNT_EFFECT, "recording for the opt-in corner GPU test on real data; test input only"),
    ("EVENT_VISION_SDK_RAW_INDEX_STEP", &["crates/unievent-py/src/windows.rs"], NO_COUNT_EFFECT, "byte spacing of the RAW seek index, even and at least 4096; index granularity only, the same events read"),
    ("EVENT_VISION_SDK_OPENEB_REF", &["crates/unievent-raw/src/locate.rs", "crates/unievent-raw/tests/locate_grid.rs"], NO_COUNT_EFFECT, "folder of reference recordings for the opt-in locate tests; test input only"),
    ("EVENT_VISION_SDK_LOCATE_FILES", &["crates/unievent-raw/src/locate.rs", "crates/unievent-raw/tests/locate_grid.rs"], NO_COUNT_EFFECT, "recording list for the opt-in locate tests; test input only"),
    ("EVENT_VISION_SDK_BAND_BYTES", &["crates/unievent-repr/src/band.rs"], NO_COUNT_EFFECT, "row band size of the CPU tensor fill, at least 4096; work split only, the same tensors"),
    ("ROS_DOMAIN_ID", &["crates/unievent-ros2/src/bin/pf_rsub.rs"], NO_COUNT_EFFECT, "ROS 2 domain of the packet fill benchmark subscriber; transport only, event counts unchanged"),
    ("PF_LIVE", &["crates/unievent-ros2/src/bin/pf_rsub.rs"], NO_COUNT_EFFECT, "live block count of the packet fill benchmark subscriber; scheduling only, the same windows"),
    ("OPENEVENT_NVRTC", &["crates/unievent-ros2/src/lib.rs"], NO_COUNT_EFFECT, "NVRTC library path for the ROS 2 packet fill; kernel loading only, event counts unchanged"),
    ("SIM_GPU_NVRTC", &["crates/unievent-sim-gpu/tests/parity.rs"], NO_COUNT_EFFECT, "NVRTC library path for the GPU simulator parity tests; kernel loading only"),
    ("SIM_GPU_REQUIRE", &["crates/unievent-sim-gpu/tests/parity.rs"], NO_COUNT_EFFECT, "makes the GPU simulator parity tests fail instead of skip when no GPU loads; test strictness only"),
    ("<non-literal>", &["crates/unievent-corners/examples/efast_bench.rs"], NO_COUNT_EFFECT, "benchmark thread and tile counts (EFAST_THREADS, EFAST_TILES); benchmark scheduling only, corner flags unchanged"),
    ("THREADS", &["crates/unievent-evt/examples/evt3_block_bench.rs", "crates/unievent-evt/examples/evt3_exact_bench.rs"], NO_COUNT_EFFECT, "benchmark thread count; benchmark scheduling only, decoded events unchanged"),
    ("ARM_BENCH_FILE", &["crates/unievent-raw/src/arm_bench_tests.rs"], NO_COUNT_EFFECT, "recording for the ignored one-core phase benchmark test; test input only"),
    ("ARM_BENCH_REPS", &["crates/unievent-raw/src/arm_bench_tests.rs"], NO_COUNT_EFFECT, "repetitions of the ignored one-core phase benchmark test; benchmark only"),
    ("ARM_BENCH_LEDGER", &["crates/unievent-raw/src/arm_bench_tests.rs"], NO_COUNT_EFFECT, "enables ledger scan in the ignored one-core phase benchmark test; benchmark only"),
    ("UE_VOXEL_OLD", &["crates/unievent-repr/src/band.rs"], NO_COUNT_EFFECT, "falls back from the chained-block tiled voxel path to the earlier tiled path; identical tensor values"),
    ("CARGO_CFG_TARGET_FEATURE", &["crates/unievent-store/build.rs"], NO_COUNT_EFFECT, "build script: selects target SIMD flags for the store C codec; decoded events unchanged"),
    ("CARGO_CFG_TARGET_ARCH", &["crates/unievent-lz4/build.rs"], NO_COUNT_EFFECT, "build script: selects target architecture for the native AEDAT4 LZ4 decoder; decoded events unchanged"),
    ("CARGO_CFG_TARGET_OS", &["crates/unievent-lz4/build.rs"], NO_COUNT_EFFECT, "build script: selects target OS for the native AEDAT4 LZ4 decoder; decoded events unchanged"),
    ("W", &["crates/unievent-evt/examples/evt3_exact_bench.rs"], NO_COUNT_EFFECT, "benchmark sensor width override for headerless EVT3 inputs; benchmark input only"),
    ("H", &["crates/unievent-evt/examples/evt3_exact_bench.rs"], NO_COUNT_EFFECT, "benchmark sensor height override for headerless EVT3 inputs; benchmark input only"),
    ("LAYOUTS", &["crates/unievent-evt/examples/evt3_exact_bench.rs"], NO_COUNT_EFFECT, "benchmark layout iteration count; benchmark scheduling only"),
    ("EVT3_EXACT_SCALAR", &["crates/unievent-evt/src/evt3_exact.rs", "crates/unievent-evt/src/evt3_win.rs"], NO_COUNT_EFFECT, "forces the scalar fallback over AVX-512 in exact parallel EVT3 decode; decoded events identical"),
    ("UE_WIN_PAR", &["crates/unievent-raw/src/ueidx4.rs"], NO_COUNT_EFFECT, "selects the indexed window worker path; decoded columns and counts agree"),
    ("UE_THP", &["crates/unievent-raw/src/ueidx4.rs"], NO_COUNT_EFFECT, "controls transparent huge page advice for indexed reads; memory placement only"),
    ("UE_RAW_IO", &["crates/unievent-raw/src/ueidx4.rs"], NO_COUNT_EFFECT, "selects how indexed reads fetch RAW bytes; the decoded range is the same"),
    ("UE_IDX_IO", &["crates/unievent-raw/src/ueidx4.rs"], NO_COUNT_EFFECT, "selects mapped or positioned sidecar reads; sidecar bytes are the same"),
    ("UE_IDX_PATH", &["crates/unievent-raw/examples/ue_win_bench.rs"], NO_COUNT_EFFECT, "benchmark sidecar path for the specified recording"),
    ("NVCC", &["crates/unievent-sim-gpu/build.rs"], NO_COUNT_EFFECT, "build script selects the CUDA compiler"),
    ("OUT_DIR", &["crates/unievent-sim-gpu/build.rs"], NO_COUNT_EFFECT, "Cargo-provided build output directory"),
    ("OPENEVENT_CUDA_ARCH", &["crates/unievent-sim-gpu/build.rs"], NO_COUNT_EFFECT, "build script selects the target GPU architecture"),
    ("HDF5_PLUGIN_PATH", &["crates/unievent-datasets/src/hdf5.rs"], NO_COUNT_EFFECT, "directory of the HDF5 Blosc plug-in, as the HDF5 library itself reads it; decoded event values are unchanged"),
    ("<non-literal>", &["crates/unievent-py/src/windows.rs"], NO_COUNT_EFFECT, "the index cache directory lookup (EVENT_VISION_SDK_INDEX_DIR, XDG_CACHE_HOME, HOME); a cache location only, event values and counts unchanged"),
    ("EVENT_VISION_SDK_SEAL", &["crates/unievent-py/src/seal.rs"], NO_COUNT_EFFECT, "opt-in page-protected event storage; a column access hands out a copy unless set, event values and counts unchanged"),
    ("EVENT_VISION_SDK_FORK_FILE", &["crates/unievent-py/src/buf.rs"], NO_COUNT_EFFECT, "test-only: RAW recording for the ignored real-fill fork tests; event decoding and counts unchanged"),
    ("UE_SOURCE_MANIFEST_DIR", &["crates/unievent-open/tests/source_manifest.rs"], NO_COUNT_EFFECT, "test-only: the source manifest test child reads the directory its parent made; event decoding and counts unchanged"),
    ("STUDIO_VIEW_FRESH_PACKETS", &["apps/studio/src/live.rs"], NO_COUNT_EFFECT, "Studio picture freshness slack in packets (default 32); display only, source and recording event counts unchanged"),
    ("STUDIO_IMX636_RECORD", &["apps/studio/src/live.rs"], NO_COUNT_EFFECT, "diagnostic: Studio also writes the IMX636 live stream to PATH_gN.raw through its own record lane; the view and ledger lanes decode and count as before"),
    ("STUDIO_IMX636_PACKET_DUMP", &["apps/studio/src/live.rs"], NO_COUNT_EFFECT, "diagnostic: the IMX636 picture writes one line per packet (seq, events, hash) to PATH_gN.tsv; the view and ledger lanes decode and count as before"),
    ("STUDIO_IMX636_AGE_DUMP", &["apps/studio/src/live.rs"], NO_COUNT_EFFECT, "diagnostic: the IMX636 picture writes each frame's age to PATH_gN.tsv; event and recording counts unchanged"),
    ("STUDIO_SMALL_TMPFS", &["apps/studio/src/viewpool.rs"], NO_COUNT_EFFECT, "test-only: the recording disk-failure tests re-run themselves on the small tmpfs this names; event decoding and counts unchanged"),
    ("STUDIO_PIC_DUMP", &["apps/studio/src/live.rs"], NO_COUNT_EFFECT, "test-only: the IMX636 picture test writes its frames to this path for inspection; event and recording counts unchanged"),
    ("EVENT_VISION_SDK_SLOT_LOCKED_CHILD", &["crates/unievent-session/src/lib.rs"], NO_COUNT_EFFECT, "test-only: enter the isolated mlockall slot-memory child"),
    ("EVENT_VISION_SDK_SLAB", &["crates/unievent-py/src/slab.rs"], NO_COUNT_EFFECT, "opt-in private huge-page slabs for streamed RAW and DAT chunks (unset or 0 is off); it selects where decoded columns are written, decoded events and counts unchanged"),
    ("EVENT_VISION_SDK_SLAB_THP", &["crates/unievent-py/src/slab.rs"], NO_COUNT_EFFECT, "slab mode: 0 skips the transparent huge page request; memory placement only, decoded events and counts unchanged"),
    ("EVENT_VISION_SDK_SLAB_HOLD_US", &["crates/unievent-py/src/slab.rs"], NO_COUNT_EFFECT, "slab mode: a hold in microseconds before slab pages are reused (default 0); memory reuse timing only, decoded events and counts unchanged"),
    ("EVENT_VISION_SDK_TEST_SLAB_FULL", &["crates/unievent-py/src/slab.rs"], NO_COUNT_EFFECT, "test-seams builds only: the slab pool reports itself full, so chunks fall back to ordinary buffers; decoded events and counts unchanged"),
    ("EVENT_VISION_SDK_TEST_SLAB_NOPROT", &["crates/unievent-py/src/slab.rs"], NO_COUNT_EFFECT, "test-seams builds only: skip the slab page protection calls; decoded events and counts unchanged"),
    ("EVENT_VISION_SDK_TEST_PACE_US", &["crates/unievent-py/src/reader.rs"], NO_COUNT_EFFECT, "test-seams builds only: pace the chunk source by the listed microsecond delays; decoded events and counts unchanged"),
    ("EVENT_VISION_SDK_TEST_INHERIT", &["crates/unievent-py/src/reader.rs"], NO_COUNT_EFFECT, "test-seams builds only: a forked child may use a reader its parent opened, for the fork tests; decoded events and counts unchanged"),
    ("EVENT_VISION_SDK_FIX_DIR", &["crates/unievent-raw/tests/evt3_checks.rs"], NO_COUNT_EFFECT, "test-only: where the damaged-file fixtures are read from, skipped when absent; decoding and event counts unchanged"),
    ("EVENT_VISION_SDK_IMX636_DIR", &["crates/unievent-raw/tests/evt3_checks.rs"], NO_COUNT_EFFECT, "test-only: where the IMX636 lamp recordings are read from, skipped when absent; decoding and event counts unchanged"),
    ("EVENT_VISION_SDK_REF_DIR", &["crates/unievent-hdf5/tests/bench_defect_cut_hdf5.rs"], NO_COUNT_EFFECT, "test-only: where the cut HDF5 test finds its reference recording, skipped when absent; decoding and event counts unchanged"),
    ("EVENT_VISION_SDK_RECEIPT_FAULT", &["crates/unievent-cli/src/receipt.rs"], NO_COUNT_EFFECT, "test-only: the receipt tests inject a panic at a named point after the evidence is kept; decoding and event counts unchanged"),
    (
        "EVENT_VISION_SDK_OPENEB_REF",
        &[
            "crates/unievent-conformance/tests/aedat4_vs_dv.rs",
            "crates/unievent-conformance/tests/dat_vs_openeb.rs",
            "crates/unievent-conformance/tests/hdf5_vs_libhdf5.rs",
            "crates/unievent-conformance/tests/speed1.rs",
            "crates/unievent-c/tests/c_api.rs",
            "crates/unievent-backend-imx636/tests/fake.rs",
            "crates/unievent-raw/tests/truncated_tail.rs",
            "crates/unievent-raw/tests/word_aligned_cut.rs",
            "crates/unievent-raw/tests/evidence.rs",
            "crates/unievent-raw/tests/positions.rs",
            "crates/unievent-aedat/tests/positions.rs",
            "crates/unievent-aedat/tests/cut_packet.rs",
            "crates/unievent-raw/tests/evt3_checks.rs",
        ],
        NO_COUNT_EFFECT,
        "test-only: where the reference fixtures are read from; xtask sets it from fixtures.toml",
    ),
    ("CARGO_CFG_TARGET_OS", &["crates/unievent-c/build.rs", "crates/unievent-datasets/build.rs"], NO_COUNT_EFFECT, "build script: the target's OS, so the C library's SONAME is set only for Linux targets and the LZF C source spells _int64 for windows-gnu; decoding and event counts are unchanged"),
    ("CARGO_CFG_TARGET_ENV", &["crates/unievent-datasets/build.rs"], NO_COUNT_EFFECT, "build script: the target's C environment, so the LZF C source spells _int64 for windows-gnu; decoding and event counts are unchanged"),
    ("EVENT_VISION_SDK_AEDAT_POLICY_CHILD",&["crates/unievent-aedat/src/policy_tests.rs"], NO_COUNT_EFFECT, "test-only: enter the isolated AEDAT default-worker policy child"),
    ("EVENT_VISION_SDK_RECORDINGS", &["crates/unievent-capture/tests/accounting.rs"], NO_COUNT_EFFECT, "test-only: which recordings the test replays; synthetic stream otherwise"),
    ("HOME", &["crates/unievent-gpu/src/cuda.rs", "crates/unievent-capture/tests/accounting.rs", "apps/studio/src/noise.rs", "crates/unievent-cli/src/diagnose.rs", "crates/unievent-hdf5/tests/bench_defect_cut_hdf5.rs"], NO_COUNT_EFFECT, "read-only diagnostics report; recording fixture fallback; Studio imports the old viewer's display-only pixel mask; the cut HDF5 test's reference fallback (recording counts unchanged)"),
    ("EVENT_VISION_SDK_AEDAT_CONTRACT_CHILD", &["crates/unievent-aedat/src/persistent_tests.rs"], NO_COUNT_EFFECT, "test-only: enter the isolated AEDAT persistent-execution contract child"),
    ("EVENT_VISION_SDK_OPEN_PLAIN_HDF5_CHILD", &["crates/unievent-open/src/tests.rs"], NO_COUNT_EFFECT, "test-only: enter the HDF5 round-trip child that runs without libhdf5"),
    ("EVENT_VISION_SDK_AEDAT_RUNTIME_CHILD", &["crates/unievent-aedat/tests/persistent_runtime.rs"], NO_COUNT_EFFECT, "test-only: enter the isolated AEDAT affinity and fork child"),
    ("EVENT_VISION_SDK_HDF5_CONTRACT_CHILD", &["crates/unievent-hdf5/src/whole_tests.rs"], NO_COUNT_EFFECT, "test-only: enter the isolated HDF5 execution-contract child"),
    ("STUDIO_SHUTDOWN_EXIT_CASE", &["apps/studio/src/main.rs"], NO_COUNT_EFFECT, "test-only: select the isolated shutdown child process's exit result"),
    ("EVENT_VISION_SDK_FFMPEG", &["crates/unievent-backend-video/src/frames.rs", "crates/unievent-backend-video/tests/tools.rs"], NO_COUNT_EFFECT, "the ffmpeg program the video simulator decodes video and JPEG frames with; the simulator counts every event it makes from those frames"),
    ("EVENT_VISION_SDK_FFPROBE", &["crates/unievent-backend-video/src/frames.rs", "crates/unievent-backend-video/tests/tools.rs"], NO_COUNT_EFFECT, "the ffprobe program the video simulator reads a video's declared frame count with; a decode short of that count, or a probe that cannot run, is recorded in the capture's loss ledger"),
    ("STUDIO_NOISE_RAW", &["apps/studio/src/noise.rs"], NO_COUNT_EFFECT, "ignored test-only: recording used to measure the display filter"),
    ("STUDIO_NOISE_MASK", &["apps/studio/src/noise.rs"], NO_COUNT_EFFECT, "ignored test-only: display mask for that measurement"),
    ("HOSTNAME", &["apps/studio/src/guard.rs"], NO_COUNT_EFFECT, "Studio names this machine in the hosts it answers to when the system call for the host name is not available (display and access check only)"),
    ("COMPUTERNAME", &["apps/studio/src/guard.rs"], NO_COUNT_EFFECT, "the same fallback on Windows"),
    ("EVENT_VISION_SDK_TEST_CSI_PATH", &["crates/unievent-cli/tests/live_receiver.rs", "crates/unievent-cli/tests/live_polling_timeout.rs", "crates/unievent-cli/tests/live_receiver_span.rs"], NO_COUNT_EFFECT, "test-only: receiver path for the isolated helper opt-in probe"),
    ("EVENT_VISION_SDK_TEST_CSI_ALLOW", &["crates/unievent-cli/tests/live_receiver.rs"], NO_COUNT_EFFECT, "test-only: select the explicit helper opt-in case"),
    ("EVENT_VISION_SDK_LATENCY_CSI_PATH", &["crates/unievent-cli/tests/latency_regressions.rs"], NO_COUNT_EFFECT, "test-only: receiver path for the isolated latency helper probe"),
    ("EVENT_VISION_SDK_LATENCY_CSI_ALLOW", &["crates/unievent-cli/tests/latency_regressions.rs"], NO_COUNT_EFFECT, "test-only: select the explicit latency helper opt-in case"),
    ("EVENT_VISION_SDK_LIVE_DRAIN_GEOMETRY", &["crates/unievent-backend-genx320/tests/live.rs"], NO_COUNT_EFFECT, "test-only: parent passes checked receiver geometry to the isolated live certifier; bounds the drain observation without changing event counts"),
    ("PATH", &["crates/unievent-cli/tests/live_receiver.rs", "crates/unievent-cli/tests/latency_regressions.rs", "crates/unievent-cli/tests/live_polling_timeout.rs", "crates/unievent-cli/tests/live_receiver_span.rs", "crates/unievent-c/tests/c_api.rs"], NO_COUNT_EFFECT, "test-only: prepend the fake sudo directory in child-process probes, and the C library directory on Windows"),
    ("OPENEVENT_TILES_REAL_EVT3", &["crates/unievent-evt/src/evt3_tiles.rs"], NO_COUNT_EFFECT, "test-only: real EVT3 recording for the tile counter parity test"),
    ("OPENEVENT_TILES_REAL_GEOMETRY", &["crates/unievent-evt/src/evt3_tiles.rs"], NO_COUNT_EFFECT, "test-only: sensor geometry of that recording"),
    ("CARGO", &["crates/unievent-backend-genx320/tests/seam_visibility.rs", "crates/unievent-conformance/tests/api_extensibility.rs", "crates/unievent-conformance/tests/inv_i9.rs"], NO_COUNT_EFFECT, "test-only: run cargo check on a scratch consumer crate; a test binary run outside cargo falls back to cargo on PATH"),
];
const NO_COUNT_EFFECT: &str = "no count effect";
/// The variables Cargo sets for crates at compile time (the Cargo book, "Environment variables Cargo sets for crates"),
/// which `env!` and `option_env!` may read anywhere; `CARGO_BIN_EXE_<name>` only for a binary target in the workspace.
const CARGO_VARS: [&str; 21] = [
    "CARGO",
    "CARGO_MANIFEST_DIR",
    "CARGO_MANIFEST_PATH",
    "CARGO_PKG_VERSION",
    "CARGO_PKG_VERSION_MAJOR",
    "CARGO_PKG_VERSION_MINOR",
    "CARGO_PKG_VERSION_PATCH",
    "CARGO_PKG_VERSION_PRE",
    "CARGO_PKG_AUTHORS",
    "CARGO_PKG_NAME",
    "CARGO_PKG_DESCRIPTION",
    "CARGO_PKG_HOMEPAGE",
    "CARGO_PKG_REPOSITORY",
    "CARGO_PKG_LICENSE",
    "CARGO_PKG_LICENSE_FILE",
    "CARGO_PKG_RUST_VERSION",
    "CARGO_PKG_README",
    "CARGO_CRATE_NAME",
    "CARGO_BIN_NAME",
    "OUT_DIR",
    // Not CARGO_PRIMARY_PACKAGE: set only for the selected package, so code could branch on how it is built.
    "CARGO_TARGET_TMPDIR",
];
const READ_FNS: [&str; 4] = ["var", "var_os", "vars", "vars_os"];
/// Packages whose build scripts may emit native-link directives, and why.
const LINK_ALLOW: &[(&str, &str)] = &[
    ("zstd-sys", "links the zstd C library it compiles from source, statically (AEDAT4 ZSTD; XDC1 columns and archive codec 2)"),
    ("unievent-lz4", "links LZ4 1.10's block decoder, compiled from its own copy of lz4.c (BSD 2-Clause) that also counts matches with offset 0, statically (AEDAT4 LZ4 blocks, unievent-aedat feature native-lz4)"),
    ("pyo3", "Python bindings: interpreter rpath for Rust test binaries; maturin builds abi3 extension wheels"),
    ("pyo3-ffi", "Python bindings: libpython for Rust test binaries; maturin's extension-module build omits this link"),
    ("unievent-c", "C interface: names the cdylib's SONAME libevent-vision-sdk.so.<ABI> (-Wl,-soname) on Linux; links nothing"),
];
/// Runtime library loading allowed: package or workspace file, and why.
const LOAD_ALLOW: &[(&str, &str)] = &[
    ("libloading", "dataset-only libhdf5, sqlite3 and libbz2 C ABIs; no OpenEB dependency"),
    ("crates/unievent-datasets/src/hdf5.rs", "explicit/system libhdf5 for dataset event-list layouts"),
    ("crates/unievent-open/src/hdf5w.rs", "explicit/system libhdf5 for the HDF5 event-list writer (events/x,y,t,p), the library the dataset reader loads"),
    ("crates/unievent-datasets/src/sqlite.rs", "read-only sqlite3 API for ROS2 event messages"),
    ("crates/unievent-datasets/src/lib.rs", "the one loader the dataset readers share; on Windows a library named by absolute path loads its dependencies from its own directory"),
    ("crates/unievent-datasets/src/ros.rs", "libbz2 decoder for ROS1 bag chunks"),
    ("crates/unievent-datasets/src/tests.rs", "test-only: RTLD_NOLOAD query that the dataset reader keeps its libhdf5 mapped; loads nothing new"),
];
/// Workspace files whose `#[link(...)]` attributes are allowed, and why. None today.
const LINK_ATTR_ALLOW: &[(&str, &str)] = &[];
const LOADER_CRATES: [&str; 4] = ["libloading", "dlopen", "dlopen2", "dlib"];
const LOADER_FNS: [&str; 6] = ["dlopen", "dlmopen", "LoadLibraryA", "LoadLibraryW", "LoadLibraryExA", "LoadLibraryExW"];
const LICENCES: &[&str] =
    &["Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unicode-3.0", "Unicode-DFS-2016", "Zlib", "MPL-2.0", "CC0-1.0"];
const SPDX_EXCEPTIONS: [&str; 1] = ["LLVM-exception"];
const T0_CRATES: [&str; 7] = ["unievent-clock", "unievent-core", "unievent-stream", "unievent-evidence", "unievent-evt", "unievent-contract", "unievent-filter-k"];
const T0_TARGETS: [&str; 3] = ["thumbv7em-none-eabihf", "riscv32imac-unknown-none-elf", "wasm32-unknown-unknown"];
const RED_CRATE: &str = "unievent-conformance";
/// A mutated test still running after this long is hung, which is no panic at its assertion.
const MUTANT_SECS: u64 = 300;
const HOST_TEST_SECS: u64 = 120;
const MIRI_SECS: u64 = 900;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixtures {
    required: Vec<String>,
    external: External,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct External {
    files: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Red {
    red: Vec<String>,
}
/// One planted defect of MUTATIONS.toml, which states the format.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mutation {
    test: String,
    /// Defaults to the conformance package; test-only regressions may live in another workspace package.
    package: Option<String>,
    python_test: Option<String>,
    test_file: Option<String>,
    file: Option<String>,
    old: String,
    new: String,
    at: String,
    /// The instruction set the planted code runs only with (`avx2` or `avx512`); on a host without it the plant is NOT RUN.
    isa: Option<String>,
    device: Option<String>,
    requires: Option<String>,
    #[serde(skip)]
    id: usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mutations {
    mutation: Vec<Mutation>,
}
/// One entry of OBLIGATIONS.toml, which states the format.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Obligation {
    id: String,
    inv: Option<String>,
    class: String,
    due: String,
    #[serde(default)]
    tests: Vec<String>,
    statement: String,
    reason: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Obligations {
    obligation: Vec<Obligation>,
}
/// Milestones in order: phase A, phase B's milestones, then the later phases (C to F4), which an obligation is due at
/// only with a reason.
const MILESTONES: [&str; 18] = ["A", "B0", "B1", "B2", "B3a", "B3", "B4", "B5a", "B5", "B6", "B7", "C", "D", "E", "F1", "F2", "F3", "F4"];
const B1: usize = 2;
const B7: usize = 10;
/// The class of acceptance checks that no invariant obligation covers.
const ACCEPTANCE: &str = "acceptance";
/// The obligations a row of the gate itself proves, and the row; no other obligation may name a row.
const XTASK_EVIDENCE: [(&str, &str); 2] = [("I10-env-reads", "xtask::I10 env reads"), ("I10-open-build", "xtask::I10 no OpenEB")];

/// The milestones whose entries milestone `m` requires: B1 and the sub-phases that run in parallel after it (B2, B3a,
/// B5a) require phase A, B1 and themselves; any other milestone requires every one before it, so B3 and B4 require
/// B0's storage result and B7 all of phase B.
fn gate(m: usize) -> Vec<usize> {
    match MILESTONES[m] {
        "B1" | "B2" | "B3a" | "B5a" => BTreeSet::from([0, B1, m]).into_iter().collect(),
        _ => (0..=m).collect(),
    }
}

type Step = Result<String, String>;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut quick, mut host_only, mut data_root, mut milestone, mut perf_base, mut it) = (false, false, None, None, None::<PathBuf>, args.iter());
    let command = it.next().map(String::as_str);
    if !matches!(command, Some("ci" | "examples" | "sanitize" | "perf" | "wheel")) {
        die("usage: cargo xtask ci [--quick] [--host-only] [--data-root <dir>] [--milestone <M>] [--perf-base <dir>] | cargo xtask examples [--data-root <dir>] | cargo xtask sanitize | cargo xtask perf [--data-root <dir>] [--refresh <commit>] [--base <dir>] [--head <dir>] | cargo xtask wheel [--out <dir>] [--target <triple>]... [--check <wheel>]...");
    }
    if command == Some("sanitize") {
        if it.next().is_some() { die("usage: cargo xtask sanitize"); }
        let ws = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask is in the workspace");
        let result = sanitize::check(ws);
        if let Err(error) = &result { eprintln!("sanitize FAIL: {error}"); }
        std::process::exit(result.is_err() as i32);
    }
    if command == Some("wheel") {
        let ws = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask is in the workspace");
        let (mut out, mut targets, mut checks) = (ws.join("target/wheels"), Vec::new(), Vec::new());
        while let Some(a) = it.next() {
            let v = || it.clone().next().cloned().unwrap_or_else(|| die(&format!("{a} needs a value")));
            match a.as_str() {
                "--out" => out = std::env::current_dir().unwrap_or_default().join(v()),
                "--target" => targets.push(v()),
                "--check" => checks.push(std::env::current_dir().unwrap_or_default().join(v())),
                _ => die(&format!("unknown wheel argument {a}")),
            }
            it.next();
        }
        let target = targets.first().cloned();
        if checks.is_empty() {
            if targets.is_empty() { targets.push(wheel::host_target()); }
            match wheel::build(ws, &out, &targets) {
                Ok(w) if w.is_empty() => die("maturin produced no new wheel"),
                Ok(w) => checks = w,
                Err(e) => { eprintln!("wheel FAIL: {e}"); std::process::exit(1); }
            }
        }
        let mut failed = false;
        for w in &checks {
            match wheel::check(w, if targets.len() == 1 { target.as_deref() } else { None }) {
                Ok(d) => println!("wheel PASS: {d}"),
                Err(errs) => { failed = true; for e in errs { eprintln!("wheel FAIL: {e}"); } }
            }
        }
        std::process::exit(failed as i32);
    }
    if command == Some("perf") {
        let (mut root, mut refresh, mut base, mut head) = (None, None, None, None);
        let dir = |d: Option<&String>, what: &str| std::env::current_dir().unwrap_or_default().join(d.unwrap_or_else(|| die(&format!("{what} needs a directory"))));
        while let Some(a) = it.next() {
            match a.as_str() {
                "--data-root" => root = Some(dir(it.next(), "--data-root")),
                "--base" => base = Some(dir(it.next(), "--base")),
                "--head" => head = Some(dir(it.next(), "--head")),
                "--refresh" => refresh = Some(it.next().unwrap_or_else(|| die("--refresh needs the commit the tree is")).clone()),
                _ => die(&format!("unknown perf argument {a}")),
            }
        }
        let ws = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask is in the workspace");
        let result = perf::check(ws, root.as_deref(), refresh.as_deref(), perf::Trees { head: head.as_deref(), base: base.as_deref() });
        let code = match &result {
            Ok(perf::Speed::Judged(detail)) => { println!("speed PASS: {detail}"); 0 }
            Ok(perf::Speed::NotRun(why)) => { println!("speed NOT RUN: {why}"); 2 }
            Err(detail) => { eprintln!("speed FAIL: {detail}"); 1 }
        };
        std::process::exit(code);
    }
    let examples_only = command == Some("examples");
    while let Some(a) = it.next() {
        if examples_only && a != "--data-root" { die(&format!("unknown examples argument {a}")); }
        match a.as_str() {
            "--full" => {}, // legacy spelling: explicit roots are always complete now
            "--host-only" => host_only = true,
            "--quick" => quick = true,
            "--data-root" => data_root = Some(PathBuf::from(it.next().unwrap_or_else(|| die("--data-root needs a directory")))),
            "--perf-base" if !examples_only => perf_base = Some(PathBuf::from(it.next().unwrap_or_else(|| die("--perf-base needs a directory")))),
            "--milestone" => {
                let m = it.next().and_then(|m| MILESTONES.iter().position(|x| x == m));
                milestone = Some(m.unwrap_or_else(|| die(&format!("--milestone needs one of {}", MILESTONES.join(", ")))));
            }
            _ => die(&format!("unknown argument {a}")),
        }
    }
    if examples_only {
        let ws = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask is in the workspace");
        let root = data_root.map(|d| std::env::current_dir().unwrap_or_default().join(d));
        let result = examples::check(ws, root.as_deref());
        match &result {
            Ok(detail) => println!("examples PASS: {detail}"),
            Err(detail) => eprintln!("examples FAIL: {detail}"),
        }
        std::process::exit(result.is_err() as i32);
    }
    let meta = MetadataCommand::new().features(CargoOpt::AllFeatures).exec().unwrap_or_else(|e| die(&format!("cargo metadata: {e}")));
    let ws = meta.workspace_root.clone().into_std_path_buf();
    let manifest: Fixtures = read_toml(&ws.join("fixtures.toml"));
    let root = data_root.map(|d| std::env::current_dir().unwrap_or_default().join(d));
    // Every fixture-aware child receives this override. /dev/null cannot contain reference files, so a host-only
    // run cannot silently discover a developer's local default through an individual test's fallback.
    let child_root = root.as_deref().unwrap_or(Path::new("/dev/null"));
    let scan = scan_sources(&ws, &meta);
    let python = PythonGate::prepare(&ws, &ws.join("target/gate-python")).unwrap_or_else(|e| die(&format!("gate Python: {e}")));
    let path = path_first(python.python.parent().unwrap(), std::env::var_os("PATH")).unwrap_or_else(|e| die(&e));
    TEST_PATH.set(path).expect("TEST_PATH is set once");

    let host = combine_steps([("Rust host tests", host_tests(&ws, child_root)), ("wheel pytest", python_wheel_tests(&ws, root.as_deref()))]);
    let mut rows: Vec<(String, Option<Step>)> = vec![("host tests".into(), Some(host))];
    // Group the two MCU architectures while keeping WebAssembly visible in the fourteen-row summary.
    for (name, targets) in [("T0 MCU builds", &T0_TARGETS[..2]), ("T0 build wasm32-unknown-unknown", &T0_TARGETS[2..])] {
        rows.push((name.into(), (!host_only).then(|| t0_builds(&ws, targets))));
    }
    rows.push(("Miri soa_sink, Slot/term, EVT2".into(), (!host_only).then(|| miri_soa_sink(&ws))));
    rows.push(("examples".into(), Some(examples::check(&ws, root.as_deref()))));
    rows.push(("C ABI".into(), Some(c_abi(&ws, root.as_deref()))));
    rows.push(("fixtures".into(), Some(fixtures(&ws, &manifest, root.as_deref()))));
    rows.push(("I10 env reads".into(), Some(env_reads(&scan, &meta))));
    rows.push(("I10 no OpenEB".into(), Some(no_openeb(&ws, &meta, &scan))));
    rows.push(("I10 licences".into(), Some(combine_steps([("licences", licences(&meta)), ("declared MSRV", declared_msrv(&ws, &meta)), ("MSRV execution", declared_toolchain_build(&ws, host_only))]))));
    let perf_base = perf_base.map(|d| std::env::current_dir().unwrap_or_default().join(d));
    let (speed, speed_not_run) = speed_row(perf::check(&ws, root.as_deref(), None, perf::Trees { head: None, base: perf_base.as_deref() }));
    let not_run: BTreeMap<&str, String> = speed_not_run.map(|why| ("speed", why)).into_iter().collect();
    rows.push(("speed".into(), speed));
    rows.push(("red registry".into(), Some(red_registry(&ws, &meta, child_root))));
    rows.push(("mutations".into(), (!quick).then(|| mutations(&ws, root.as_deref()))));
    let ob = obligations(&ws, child_root, &rows, milestone);
    rows.push(("obligations".into(), Some(ob)));

    println!("\n{:<32} {:<7} detail", "step", "result");
    for (name, r) in &rows {
        let (s, d) = match r {
            Some(Ok(d)) => ("PASS", d.as_str()),
            Some(Err(d)) => ("FAIL", d.as_str()),
            None if not_run.contains_key(name.as_str()) => ("NOT RUN", not_run[name.as_str()].as_str()),
            None => ("NOT RUN", if name == "mutations" { "skipped by --quick" } else { "cross-target/Miri check omitted by --host-only; full Linux gate required for acceptance" }),
        };
        for (i, line) in d.lines().enumerate() {
            println!("{:<32} {:<7} {line}", if i == 0 { name } else { "" }, if i == 0 { s } else { "" });
        }
    }
    let failed = rows.iter().filter(|r| matches!(r.1, Some(Err(_)))).count();
    let skipped = rows.iter().filter(|r| r.1.is_none()).count();
    println!("\n{failed} of {} steps failed, {skipped} not run", rows.len());
    if root.is_none() {
        println!("comparison tests NOT RUN: no --data-root supplied; external reference comparisons are not acceptance evidence");
    }
    std::process::exit((failed > 0) as i32);
}

fn speed_row(result: Result<perf::Speed, String>) -> (Option<Step>, Option<String>) {
    match result {
        Ok(perf::Speed::NotRun(why)) => (None, Some(why)),
        Ok(perf::Speed::Judged(detail)) => (Some(Ok(detail)), None),
        Err(detail) => (Some(Err(detail)), None),
    }
}

fn die(msg: &str) -> ! {
    eprintln!("xtask: {msg}");
    std::process::exit(2)
}

fn read_toml<T: serde::de::DeserializeOwned>(p: &Path) -> T {
    let s = std::fs::read_to_string(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display())));
    toml::from_str(&s).unwrap_or_else(|e| die(&format!("{}: {e}", p.display())))
}

fn cargo(ws: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(std::env::var_os("CARGO").unwrap_or("cargo".into()));
    c.current_dir(ws).args(args);
    c
}

fn run(mut c: Command) -> Result<(), String> {
    let cmd = format!("cargo {}", c.get_args().map(|a| a.to_string_lossy()).collect::<Vec<_>>().join(" "));
    match c.status() {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(format!("`{cmd}` failed ({s})")),
        Err(e) => Err(format!("`{cmd}`: {e}")),
    }
}

/// The messages of `cargo test --no-run <args>` in `ws`, built into `target` (default: the workspace's own); a failed
/// build or an unreadable message is an error.
fn test_build(ws: &Path, args: &[&str], target: Option<&Path>) -> Result<Vec<Message>, String> {
    let mut c = cargo(ws, &[&["test", "--no-run", "--message-format=json-render-diagnostics"][..], args].concat());
    if let Some(t) = target {
        c.env("CARGO_TARGET_DIR", t);
    }
    let out = c.stdout(Stdio::piped()).stderr(Stdio::piped()).output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = err.lines().filter(|l| !l.trim().is_empty()).collect();
        return Err(format!("`cargo test --no-run {}` failed ({}): {}", args.join(" "), out.status, tail[tail.len().saturating_sub(3)..].join(" | ")));
    }
    Message::parse_stream(&out.stdout[..]).collect::<Result<_, _>>().map_err(|e| format!("cargo message stream: {e}"))
}

fn host_tests(ws: &Path, root: &Path) -> Step {
    if !cfg!(target_os = "linux") {
        return Err(format!("acceptance needs Linux (host: {}); run cargo test directly to develop", std::env::consts::OS));
    }
    let log_dir = ws.join("target/gate-tests");
    std::fs::create_dir_all(&log_dir).map_err(|e| e.to_string())?;
    let mut count = 0;
    let mut bad = Vec::new();
    // Cargo builds only. Each libtest case gets a separate child and its own deadline, so one hang cannot hide
    // behind another case's progress or prevent the rest of the gate from reporting. The AEDAT4 reader's tests run
    // also without its default features: its LZ4 blocks then take the Rust decoder in place of the C one.
    let builds: [&[&str]; 2] = [&["--workspace"], &["-p", "unievent-aedat", "--no-default-features"]];
    for message in builds.iter().map(|args| test_build(ws, args, None)).collect::<Result<Vec<_>, _>>()?.into_iter().flatten() {
        let Message::CompilerArtifact(a) = message else { continue };
        let (Some(exe), true) = (a.executable, a.profile.test) else { continue };
        let cwd = a.manifest_path.parent().ok_or("test artifact has no manifest parent")?.as_std_path();
        let list = |ignored: bool| -> Result<Vec<String>, String> {
            let mut c = Command::new(&exe);
            c.arg("--list").current_dir(cwd).env("EVENT_VISION_SDK_OPENEB_REF", root);
            if ignored { c.arg("--ignored"); }
            let (code, out) = run_with_deadline(c, &log_dir.join("list.log"), std::time::Duration::from_secs(HOST_TEST_SECS))?;
            if code != Some(0) { return Err(format!("{}: test listing failed: {out}", a.target.name)); }
            Ok(out.lines().filter_map(|l| l.strip_suffix(": test")).map(String::from).collect())
        };
        let ignored = list(true)?;
        for name in list(false)?.into_iter().filter(|n| !ignored.contains(n)) {
            count += 1;
            let mut c = Command::new(&exe);
            c.args(["--exact", &name, "--test-threads=1"]).current_dir(cwd).env("EVENT_VISION_SDK_OPENEB_REF", root);
            c.envs(TEST_PATH.get().map(|p| ("PATH", p)));
            let (code, out) = run_with_deadline(c, &log_dir.join(format!("test-{count}.log")), std::time::Duration::from_secs(HOST_TEST_SECS))?;
            match run_results(code, &out, &[&name]) {
                Ok(r) if r.get(&name) == Some(&true) => {}
                _ => {
                    eprintln!("{}::{name} failed: {out}", a.target.name);
                    bad.push(format!("{}::{name}: failed or exceeded {HOST_TEST_SECS}s; target/gate-tests/test-{count}.log", a.target.name));
                }
            }
        }
    }
    if count == 0 { return Err("no host tests discovered".into()); }
    // rustdoc owns its generated test executables; bound the complete doctest group as well.
    let mut docs = cargo(ws, &["test", "--workspace", "--doc"]);
    docs.env("EVENT_VISION_SDK_OPENEB_REF", root);
    let (code, out) = run_with_deadline(docs, &log_dir.join("doctests.log"), std::time::Duration::from_secs(MUTANT_SECS))?;
    if code != Some(0) { bad.push(format!("doctests failed or exceeded {MUTANT_SECS}s: {out}")); }
    let mut summary = format!("{count} host cases (unievent-aedat's also without default features), separate {HOST_TEST_SECS}s deadline per case; doctests bounded at {MUTANT_SECS}s");
    for check in studio_web_tests(ws) {
        match check {
            Ok(detail) => { summary.push('\n'); summary.push_str(&detail); }
            Err(detail) => bad.push(detail),
        }
    }
    if bad.is_empty() { Ok(summary) } else { Err(std::iter::once(summary).chain(bad).collect::<Vec<_>>().join("\n")) }
}

/// Browser and Node dependencies are optional on development hosts. Availability is checked separately and
/// printed as NOT RUN; an installed runtime whose suite fails fails the existing host-tests row.
fn studio_web_tests(ws: &Path) -> [Step; 2] {
    let logs = ws.join("target/gate-tests");
    let javascript = match Command::new("node").arg("--version").output() {
        Ok(out) if out.status.success() => {
            let c = cargo(ws, &["test", "-p", "event-vision-sdk-studio", "--test", "meters_web", "--", "--ignored", "--nocapture"]);
            match run_with_deadline(c, &logs.join("studio-javascript.log"), std::time::Duration::from_secs(HOST_TEST_SECS)) {
                Ok((Some(0), _)) => Ok("Studio JavaScript: PASS (behavior cases; target/gate-tests/studio-javascript.log)".into()),
                Ok((code, out)) => Err(format!("Studio JavaScript: FAIL ({code:?}): {out}")),
                Err(e) => Err(format!("Studio JavaScript: FAIL {e}")),
            }
        }
        Ok(out) => Err(format!("Studio JavaScript: FAIL node --version: {}", String::from_utf8_lossy(&out.stderr))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok("Studio JavaScript: NOT RUN (Node unavailable)".into()),
        Err(e) => Err(format!("Studio JavaScript: FAIL checking Node: {e}")),
    };
    let browser = (|| {
        let driver = ws.join("apps/studio/tests/browser/run.py");
        let mut probe = Command::new("python3");
        probe.arg(&driver).arg("--check").current_dir(ws);
        let (code, out) = run_with_deadline(probe, &logs.join("studio-browser-availability.log"), std::time::Duration::from_secs(30))?;
        if code == Some(77) { return Ok(format!("Studio browser file suites: NOT RUN ({})", out.trim())); }
        if code != Some(0) { return Err(format!("Studio browser file suites: FAIL availability check ({code:?}): {out}")); }
        let mut command = Command::new("python3");
        command.arg(driver).arg(target_dir(ws).join("debug/event-vision-sdk-studio")).arg(logs.join("studio-browser")).current_dir(ws);
        let (code, out) = run_with_deadline(command, &logs.join("studio-browser.log"), std::time::Duration::from_secs(1800))?;
        if code == Some(0) { Ok("Studio browser file suites: PASS (calm, classic, reachability; target/gate-tests/studio-browser.log)".into()) }
        else { Err(format!("Studio browser file suites: FAIL ({code:?}): {out}")) }
    })();
    [javascript, browser]
}

const C_ABI_SECS: u64 = 1800;

fn c_abi(ws: &Path, root: Option<&Path>) -> Step {
    let log = ws.join("target/gate-tests/c-abi.log");
    std::fs::create_dir_all(log.parent().unwrap()).map_err(|e| e.to_string())?;
    let mut c = cargo(ws, &["test", "--release", "-p", "unievent-c", "--test", "c_api", "--", "--test-threads=1", "--skip", "asan"]);
    if let Some(root) = root {
        c.arg("--include-ignored").env("EVENT_VISION_SDK_OPENEB_REF", root);
    }
    c.envs(TEST_PATH.get().map(|p| ("PATH", p)));
    let (code, out) = run_with_deadline(c, &log, std::time::Duration::from_secs(C_ABI_SECS))?;
    let result = out.lines().rev().find(|l| l.starts_with("test result:")).unwrap_or("no test result").to_string();
    if code != Some(0) || !result.starts_with("test result: ok.") {
        return Err(format!("cdylib build and C tests failed ({code:?}): {result}; target/gate-tests/c-abi.log"));
    }
    let fixtures = if root.is_some() { "23 reference recordings through the C API equal the Rust reader" } else { "reference recordings NOT RUN (no --data-root)" };
    Ok(format!("cdylib, header, SONAME, pkg-config, gcc/clang C11 and C++17 examples, misuse codes; {fixtures}; {result}"))
}

fn combine_steps<const N: usize>(steps: [(&str, Step); N]) -> Step {
    let failed = steps.iter().any(|(_, r)| r.is_err());
    let detail = steps.into_iter().map(|(name, r)| match r {
        Ok(s) => format!("{name}: PASS {s}"),
        Err(s) => format!("{name}: FAIL {s}"),
    }).collect::<Vec<_>>().join("\n");
    if failed { Err(detail) } else { Ok(detail) }
}

fn miri_soa_sink(ws: &Path) -> Step {
    let log_dir = ws.join("target/gate-tests");
    std::fs::create_dir_all(&log_dir).map_err(|e| e.to_string())?;
    let mut checks = Vec::new();
    for (name, args) in miri_cases() {
        let mut c = Command::new("rustup");
        c.args(["run", "nightly", "cargo", "miri", "test"]).args(args).current_dir(ws);
        let (code, out) = run_with_deadline(c, &log_dir.join(format!("miri-{name}.log")), std::time::Duration::from_secs(MIRI_SECS))?;
        checks.push(if code == Some(0) { Ok(format!("{name} checked under Miri ({MIRI_SECS}s deadline)")) }
            else { Err(format!("{name}: Miri unavailable, failed or timed out ({code:?}); install nightly miri and rust-src when unavailable: {out}")) });
    }
    combine_steps([("soa_sink", checks.remove(0)), ("session Slot", checks.remove(0)), ("session term", checks.remove(0)), ("EVT2 decode", checks.remove(0)), ("EVT3 lent runs", checks.remove(0))])
}

fn miri_cases() -> [(&'static str, &'static [&'static str]); 5] {
    [("soa_sink", &["-p", "unievent-stream", "--test", "soa_sink"]),
     ("slot_miri", &["-p", "unievent-session", "--lib", "slot_miri::", "--", "--test-threads=1"]),
     ("term_miri", &["-p", "unievent-session", "--lib", "term_miri::", "--", "--test-threads=1"]),
     ("evt2_miri", &["-p", "unievent-evt", "--lib", "evt2::simd_ledger_tests::today_refused_evt2_blocks_hand_their_runs_to_the_plain_loop_with_the_same_ledger", "--", "--exact"]),
     ("evt3_miri", &["-p", "unievent-evt", "--test", "evt3_runs", "today_evt3_wide_window_with_a_lone_vect_8_is_cut_without_overflow", "--", "--exact"])]
}

fn fixtures(ws: &Path, m: &Fixtures, root: Option<&Path>) -> Step {
    let bad = |f: &String| Path::new(f).is_absolute() || f.contains('\\') || f.split('/').any(|s| s == "..");
    if let Some(f) = m.required.iter().chain(&m.external.files).find(|f| bad(f)) {
        return Err(format!("fixtures.toml: {f} must be a relative path inside its root"));
    }
    for (name, files) in [("required", &m.required), ("external", &m.external.files)] {
        let unique: BTreeSet<_> = files.iter().collect();
        if unique.len() != files.len() { return Err(format!("fixtures.toml: duplicate {name} fixture")); }
    }
    let missing_req: Vec<_> = m.required.iter().filter(|f| !ws.join(f).is_file()).collect();
    let mut out = vec![format!("{} required repository fixtures", m.required.len())];
    out.extend(missing_req.iter().map(|f| format!("MISSING required {f}")));
    let external_ok = match root {
        Some(root) => {
            let missing: Vec<_> = m.external.files.iter().filter(|f| !root.join(f).is_file()).collect();
            out.push(format!("{}/{} external present under {}", m.external.files.len() - missing.len(), m.external.files.len(), root.display()));
            out.extend(missing.iter().map(|f| format!("MISSING external {f}")));
            missing.is_empty()
        }
        None => {
            out.push(format!("comparison tests NOT RUN: no --data-root supplied ({} external fixtures)", m.external.files.len()));
            true
        }
    };
    if missing_req.is_empty() && external_ok { Ok(out.join("\n")) } else { Err(out.join("\n")) }
}

fn python_wheel_tests(ws: &Path, root: Option<&Path>) -> Step {
    std::fs::create_dir_all(ws.join("target/gate-tests")).map_err(|e| e.to_string())?;
    checked_command(cargo(ws, &["build", "-p", "unievent-cli", "-p", "event-vision-sdk-studio"]), &ws.join("target/gate-tests/python-cli.log"))?;
    let env = PythonGate::prepare(ws, &ws.join("target/gate-python"))?;
    env.build_install(ws, &ws.join("target/gate-wheel"))?;
    let log = ws.join("target/gate-tests/pytest.log");
    let mut c = env.pytest(ws, root);
    c.args(["-ra", "-q", "tests"]);
    let (code, out) = run_with_deadline(c, &log, std::time::Duration::from_secs(MIRI_SECS))?;
    println!("wheel pytest output:\n{out}");
    if code == Some(0) { Ok(format!("built and installed this tree's wheel; pytest passed; named skips in {}\n{}", log.display(), out.lines().rev().take(20).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n"))) }
    else { Err(format!("wheel pytest failed ({code:?}); {}: {out}", log.display())) }
}

/// PATH for test children. They run `python3`, and the comparison tests import NumPy, so the gate's own Python
/// environment (the one the wheel tests use) comes first; venv creation keeps the caller's PATH and interpreter.
static TEST_PATH: std::sync::OnceLock<std::ffi::OsString> = std::sync::OnceLock::new();

/// `dir`, then the entries of `path`.
fn path_first(dir: &Path, path: Option<std::ffi::OsString>) -> Result<std::ffi::OsString, String> {
    let rest = path.map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default();
    std::env::join_paths(std::iter::once(dir.to_path_buf()).chain(rest)).map_err(|e| format!("PATH: {e}"))
}

struct PythonGate { python: PathBuf }
impl PythonGate {
    fn prepare(ws: &Path, dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(ws.join("target/gate-tests")).map_err(|e| e.to_string())?;
        let mut create = Command::new("python3");
        create.args(["-m", "venv"]).arg(dir).current_dir(ws);
        checked_command(create, &ws.join("target/gate-tests/python-venv.log"))?;
        let env = Self { python: dir.join("bin/python") };
        let mut install = Command::new(&env.python);
        install.args(["-m", "pip", "install", "maturin>=1.9,<2", "numpy>=1.23", "pytest>=7", "h5py>=3"]);
        checked_command(install, &ws.join("target/gate-tests/python-tools.log"))?;
        Ok(env)
    }

    fn install_torch(&self, ws: &Path) -> Result<(), String> {
        let mut install = Command::new(&self.python);
        install.args(["-m", "pip", "install", "torch>=2.4"]);
        checked_command(install, &ws.join("target/gate-tests/python-torch.log"))
    }

    fn cuda_preflight(&self, ws: &Path) -> Result<(), String> {
        let mut preflight = Command::new(&self.python);
        preflight.args(["-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)"]);
        checked_command(preflight, &ws.join("target/gate-tests/python-cuda.log")).map_err(|e| format!("CUDA preflight: {e}"))
    }

    fn build_install(&self, ws: &Path, out: &Path) -> Result<(), String> {
        std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
        // Remove stale wheels: selecting a wheel from another source tree is never evidence for this build.
        for file in std::fs::read_dir(out).map_err(|e| e.to_string())? {
            let p = file.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|e| e == "whl") { std::fs::remove_file(p).map_err(|e| e.to_string())?; }
        }
        let mut build = Command::new(&self.python);
        build.args(["-m", "maturin", "build", "--profile", "dev", "--manifest-path"]).arg(ws.join("crates/unievent-py/Cargo.toml"))
            .args(["--features", "test-seams", "--interpreter"]).arg(&self.python).arg("--out").arg(out).current_dir(ws);
        checked_command(build, &ws.join("target/gate-tests/python-wheel.log"))?;
        let wheels = std::fs::read_dir(out).map_err(|e| e.to_string())?.filter_map(Result::ok).map(|f| f.path())
            .filter(|p| p.extension().is_some_and(|e| e == "whl")).collect::<Vec<_>>();
        let [wheel] = wheels.as_slice() else { return Err(format!("expected one fresh wheel, found {}", wheels.len())) };
        let mut install = Command::new(&self.python);
        install.args(["-m", "pip", "install", "--force-reinstall", "--no-deps"]).arg(wheel);
        checked_command(install, &ws.join("target/gate-tests/python-install.log"))
    }

    fn pytest(&self, ws: &Path, root: Option<&Path>) -> Command {
        let mut c = Command::new(&self.python);
        c.args(["-m", "pytest", "--color=no"]).current_dir(ws.join("crates/unievent-py"))
            .env("COLUMNS", "240").env_remove("PYTEST_ADDOPTS").env("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
            .env_remove("PYTHONPATH").env_remove("PYTHONHOME")
            .env("EVENT_VISION_SDK_REF_DIR", root.unwrap_or(Path::new("/dev/null")))
            .env("EVENT_VISION_SDK_RAW_DIR", "/dev/null").env_remove("EVENT_VISION_SDK_LIVE")
            .env("EVENT_VISION_SDK_CLI", target_dir(&ws).join("debug/event-vision-sdk")).env("OPENBLAS_NUM_THREADS", "1");
        c
    }
}

fn checked_command(command: Command, log: &Path) -> Result<(), String> {
    let (code, out) = run_with_deadline(command, log, std::time::Duration::from_secs(MIRI_SECS))?;
    if code == Some(0) { Ok(()) } else { Err(format!("command failed ({code:?}); {}: {out}", log.display())) }
}

#[derive(Debug, PartialEq)]
enum Tok {
    Id(String),
    P(char),
    Str(String),
}

/// A source position, `(line, column)`, both 1-based, the column in characters as panic locations count it.
type Pos = (usize, usize);

/// Rust source as `(position, token)`: comments dropped, character literals dropped, each string literal one `Str`.
fn lex(src: &str) -> Vec<(Pos, Tok)> {
    let c: Vec<char> = src.chars().collect();
    let at = |i: usize| c.get(i).copied().unwrap_or('\0');
    let starts: Vec<usize> = std::iter::once(0).chain((0..c.len()).filter(|&i| c[i] == '\n').map(|i| i + 1)).collect();
    let pos = |line: usize, i: usize| (line, i - starts[line - 1] + 1);
    let (mut i, mut line, mut out) = (0, 1, Vec::new());
    while i < c.len() {
        let (ch, first) = (c[i], line);
        if ch == '/' && at(i + 1) == '/' {
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
        } else if ch == '/' && at(i + 1) == '*' {
            let mut depth = 0;
            while i < c.len() {
                if c[i] == '/' && at(i + 1) == '*' {
                    (depth, i) = (depth + 1, i + 2);
                } else if c[i] == '*' && at(i + 1) == '/' {
                    (depth, i) = (depth - 1, i + 2);
                    if depth == 0 {
                        break;
                    }
                } else {
                    line += (c[i] == '\n') as usize;
                    i += 1;
                }
            }
        } else if ch == '"' {
            let s = i + 1;
            i += 1;
            while i < c.len() && c[i] != '"' {
                i += (c[i] == '\\') as usize;
                line += (at(i) == '\n') as usize;
                i += 1;
            }
            out.push((pos(first, s - 1), Tok::Str(c[s..i.min(c.len())].iter().collect())));
            i += 1;
        } else if ch == '\'' {
            if at(i + 1) == '\\' {
                i += 3;
                while i < c.len() && c[i] != '\'' {
                    i += 1;
                }
                i += 1;
            } else if at(i + 2) == '\'' {
                i += 3;
            } else {
                out.push((pos(line, i), Tok::P('\''))); // a lifetime or label
                i += 1;
            }
        } else if ch.is_alphanumeric() || ch == '_' {
            let s = i;
            while at(i).is_alphanumeric() || at(i) == '_' {
                i += 1;
            }
            let (id, here): (String, _) = (c[s..i].iter().collect(), pos(first, s));
            let h = (i..).find(|&h| at(h) != '#').unwrap();
            if matches!(id.as_str(), "r" | "br" | "cr") && at(h) == '"' {
                let n = h - i;
                i = h + 1;
                let s = i;
                while i < c.len() && !(c[i] == '"' && (1..=n).all(|k| at(i + k) == '#')) {
                    line += (c[i] == '\n') as usize;
                    i += 1;
                }
                out.push((here, Tok::Str(c[s..i.min(c.len())].iter().collect())));
                i += 1 + n;
            } else if id == "r" && h == i + 1 && (at(h).is_alphanumeric() || at(h) == '_') {
                i = h; // raw identifier: the name is lexed next
            } else if !(matches!(id.as_str(), "b" | "c") && matches!(at(i), '"' | '\'')) {
                out.push((here, Tok::Id(id)));
            }
        } else {
            line += (ch == '\n') as usize;
            if !ch.is_whitespace() {
                out.push((pos(line, i), Tok::P(ch)));
            }
            i += 1;
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
enum Hit {
    /// `env::var`-family call or `env!`/`option_env!` macro, and the variable (`<non-literal>`, `<every variable>`).
    Read(String, String),
    /// A `use` item that imports from `env` or renames it.
    Import(String),
    /// A runtime library-loading function.
    Load(String),
    /// An attribute holding `link(...)`: a native library linked into the crate.
    Link(String),
}

/// The environment reads, `env` and `option_env` imports, runtime library loading and native-link attributes in one
/// file's tokens.
fn scan(t: &[(Pos, Tok)]) -> Vec<(usize, Hit)> {
    let w = |k: usize| match t.get(k) { Some((_, Tok::Id(x))) => x.as_str(), _ => "" };
    let p = |k: usize, ch: char| matches!(t.get(k), Some((_, Tok::P(x))) if *x == ch);
    let open = |k: usize| matches!(t.get(k), Some((_, Tok::P('(' | '[' | '{'))));
    let lit = |k: usize| match (open(k), t.get(k + 1), t.get(k + 2)) {
        (true, Some((_, Tok::Str(s))), Some((_, Tok::P(')' | ']' | '}' | ',')))) => s.clone(),
        _ => "<non-literal>".into(),
    };
    let text = |a: usize, e: usize| {
        let mut s = String::new();
        for (j, (_, tok)) in t[a..e].iter().enumerate() {
            match tok {
                Tok::Id(x) => s += &format!("{}{x}", if j > 0 && w(a + j - 1) != "" { " " } else { "" }),
                Tok::P(ch) => s.push(*ch),
                Tok::Str(x) => s += &format!("{x:?}"),
            }
        }
        s
    };
    let (mut k, mut out) = (0, Vec::new());
    while k < t.len() {
        let line = t[k].0 .0;
        if w(k) == "use" {
            let e = (k..t.len()).find(|&j| p(j, ';')).unwrap_or(t.len());
            // From `env`, or renaming `env` or `option_env`: reads the call and macro patterns below would miss.
            if (k..e).any(|j| (w(j) == "env" && p(j + 1, ':')) || (matches!(w(j), "env" | "option_env") && w(j + 1) == "as")) {
                out.push((line, Hit::Import(text(k, e))));
            }
            k = e;
        } else if p(k, '#') && (p(k + 1, '[') || (p(k + 1, '!') && p(k + 2, '['))) {
            // An attribute, `cfg_attr` included: a `link(` anywhere inside it links a native library.
            let (mut depth, mut e) = (0, k + 1);
            while e < t.len() {
                depth += p(e, '[') as i32 - p(e, ']') as i32;
                e += 1;
                if depth == 0 && p(e - 1, ']') {
                    break;
                }
            }
            if (k..e).any(|j| w(j) == "link" && p(j + 1, '(')) {
                out.push((line, Hit::Link(text(k, e))));
            }
        } else if w(k) == "env" && p(k + 1, ':') && p(k + 2, ':') && READ_FNS.contains(&w(k + 3)) {
            let f = w(k + 3);
            let var = if f.starts_with("vars") { "<every variable>".into() } else { lit(k + 4) };
            out.push((line, Hit::Read(format!("env::{f}"), var)));
            k += 3;
        } else if matches!(w(k), "env" | "option_env") && p(k + 1, '!') && open(k + 2) {
            out.push((line, Hit::Read(format!("{}!", w(k)), lit(k + 2))));
        } else if matches!(w(k), "getenv" | "secure_getenv") {
            out.push((line, Hit::Read(w(k).into(), "<non-literal>".into())));
        } else if LOADER_FNS.contains(&w(k)) || w(k) == "libloading" {
            out.push((line, Hit::Load(w(k).into())));
        }
        k += 1;
    }
    out
}

#[derive(Clone)]
struct Scan {
    files: usize,
    hits: Vec<(String, usize, Hit)>,
}

/// Scans every `.rs` file under each workspace member other than xtask (a developer tool, never shipped).
fn scan_sources(ws: &Path, meta: &Metadata) -> Result<Scan, String> {
    let mut files = BTreeSet::new();
    for p in meta.workspace_packages().into_iter().filter(|p| p.name.as_str() != "xtask") {
        rs_files(p.manifest_path.parent().unwrap().as_std_path(), &mut files)?;
    }
    let mut hits = Vec::new();
    for f in &files {
        let rel = f.strip_prefix(ws).unwrap_or(f).to_string_lossy().replace('\\', "/");
        let src = std::fs::read_to_string(f).map_err(|e| format!("{rel}: {e}"))?;
        hits.extend(scan(&lex(&src)).into_iter().map(|(n, h)| (rel.clone(), n, h)));
    }
    Ok(Scan { files: files.len(), hits })
}

fn rs_files(dir: &Path, out: &mut BTreeSet<PathBuf>) -> Result<(), String> {
    let err = |e: std::io::Error| format!("{}: {e}", dir.display());
    for e in std::fs::read_dir(dir).map_err(err)? {
        let p = e.map_err(err)?.path();
        if p.is_dir() {
            if p.file_name() != Some("target".as_ref()) {
                rs_files(&p, out)?;
            }
        } else if p.extension() == Some("rs".as_ref()) {
            out.insert(p);
        }
    }
    Ok(())
}

/// Whether Cargo sets `v` for a crate at compile time; `bins` are the workspace's binary targets.
fn cargo_var(v: &str, bins: &[String]) -> bool {
    CARGO_VARS.contains(&v) || v.strip_prefix("CARGO_BIN_EXE_").is_some_and(|b| bins.iter().any(|x| x == b))
}

fn env_reads(scan: &Result<Scan, String>, meta: &Metadata) -> Step {
    env_reads_with_allow(scan, meta, ENV_ALLOW)
}

fn env_reads_with_allow(scan: &Result<Scan, String>, meta: &Metadata, allow: &[(&str, &[&str], &str, &str)]) -> Step {
    let s = scan.as_ref().map_err(Clone::clone)?;
    let (mut bad, mut used, mut cargo_vars) = (Vec::new(), BTreeSet::new(), 0);
    let bins: Vec<String> =
        meta.workspace_packages().iter().flat_map(|p| &p.targets).filter(|t| t.is_bin()).map(|t| t.name.clone()).collect();
    let is_cargo = |v: &str| cargo_var(v, &bins);
    for (rel, n, hit) in &s.hits {
        let (what, key) = match hit {
            Hit::Read(form, v) if form.ends_with('!') && is_cargo(v) => {
                cargo_vars += 1;
                continue;
            }
            Hit::Read(form, v) => (format!("{form} {v}"), v),
            Hit::Import(u) => (u.clone(), u),
            Hit::Load(_) | Hit::Link(_) => continue,
        };
        match allow.iter().position(|(v, fs, _, _)| v == key && fs.contains(&rel.as_str())) {
            Some(i) => {
                used.insert((i, rel.clone()));
            }
            None => bad.push(format!("{rel}:{n}: {what} not in the xtask allowlist")),
        }
    }
    for (i, (v, fs, effect, _)) in allow.iter().enumerate() {
        if *effect != NO_COUNT_EFFECT {
            bad.push(format!("allowlist entry {v} declares \"{effect}\"; I10 forbids an environment read that changes event counts"));
        }
        bad.extend(fs.iter().filter(|f| !used.contains(&(i, f.to_string()))).map(|f| format!("stale allowlist entry {v} in {f}")));
    }
    let summary = format!("{} files, {} allowed reads of {} variables, {cargo_vars} Cargo compile-time reads", s.files, used.len(), allow.len());
    if bad.is_empty() { Ok(summary) } else { Err(bad.join("\n")) }
}

fn resolved(meta: &Metadata) -> impl Iterator<Item = &cargo_metadata::Package> {
    let ids: BTreeSet<_> = meta.resolve.as_ref().map(|r| r.nodes.iter().map(|n| &n.id).collect()).unwrap_or_default();
    meta.packages.iter().filter(move |p| ids.contains(&p.id))
}

/// No OpenEB or Metavision package; native-link directives only from allowlisted build scripts, `#[link]` attributes
/// and runtime library loading only where allowlisted.
fn no_openeb(ws: &Path, meta: &Metadata, scan: &Result<Scan, String>) -> Step {
    let hit = |s: &str| ["metavision", "openeb"].iter().any(|k| s.to_ascii_lowercase().contains(k));
    let load_ok = |s: &str| LOAD_ALLOW.iter().any(|(n, _)| *n == s);
    let mut bad: Vec<_> = resolved(meta)
        .filter(|p| hit(&p.name) || p.links.as_deref().is_some_and(hit))
        .map(|p| format!("{} {} in the resolved graph", p.name, p.version))
        .collect();
    bad.extend(
        resolved(meta)
            .filter(|p| LOADER_CRATES.contains(&p.name.as_str()) && !load_ok(&p.name))
            .map(|p| format!("{} {}: runtime library loading, not in the xtask allowlist", p.name, p.version)),
    );
    match scan {
        Ok(s) => bad.extend(s.hits.iter().filter_map(|(rel, n, h)| match h {
            Hit::Load(f) if !load_ok(rel) => Some(format!("{rel}:{n}: {f} (runtime library loading) not in the xtask allowlist")),
            Hit::Link(a) if !LINK_ATTR_ALLOW.iter().any(|(f, _)| f == rel) => {
                Some(format!("{rel}:{n}: {a} (native link) not in the xtask allowlist"))
            }
            _ => None,
        })),
        Err(e) => bad.push(e.clone()),
    }
    let mut linking = BTreeSet::new();
    match test_build(ws, &["--workspace"], None) {
        Err(e) => bad.push(e),
        Ok(msgs) => {
            for m in msgs {
                let Message::BuildScriptExecuted(b) = m else { continue };
                let name = meta.packages.iter().find(|p| p.id == b.package_id).map_or(b.package_id.repr.clone(), |p| p.name.to_string());
                let out = b.out_dir.parent().map(|d| d.join("output")).unwrap_or_default();
                let text = std::fs::read_to_string(&out).map_err(|e| format!("{out}: {e}"))?;
                for d in text.lines().filter_map(|l| l.strip_prefix("cargo::").or_else(|| l.strip_prefix("cargo:"))) {
                    let key = d.split('=').next().unwrap_or("");
                    if key.starts_with("rustc-link") || key == "rustc-flags" || key == "rustc-cdylib-link-arg" {
                        if LINK_ALLOW.iter().any(|(p, _)| *p == name) {
                            linking.insert(name.clone());
                        } else {
                            bad.push(format!("{name} build script: {d} not in the xtask allowlist"));
                        }
                    }
                }
            }
        }
    }
    let n = resolved(meta).count();
    let links = if linking.is_empty() { "none".into() } else { linking.into_iter().collect::<Vec<_>>().join(", ") };
    let summary =
        format!("{n} packages, none Metavision or OpenEB; native links (default features, host): {links}; no #[link] attribute; runtime loading confined to the explicit allowlist");
    if bad.is_empty() { Ok(summary) } else { Err(bad.join("\n")) }
}

fn licences(meta: &Metadata) -> Step {
    let mut bad = Vec::new();
    let mut unlicensed = Vec::new();
    for p in resolved(meta) {
        match (&p.license, meta.workspace_members.contains(&p.id)) {
            (Some(l), _) if spdx_ok(l) => {}
            (None, true) if p.publish.as_ref().is_some_and(|r| r.is_empty()) => {
                unlicensed.push(format!("{} {}: workspace package without a license field (publish=false), no redistribution grant declared", p.name, p.version));
            }
            (l, _) => bad.push(format!("{} {}: {}", p.name, p.version, l.as_deref().unwrap_or("no SPDX licence; publishable packages require an owner-declared grant"))),
        }
    }
    let summary = format!("{} packages audited including all {} workspace members; {} unlicensed packages have no redistribution grant\n{}", resolved(meta).count(), meta.workspace_members.len(), unlicensed.len(), unlicensed.join("\n"));
    if bad.is_empty() { Ok(summary) } else { Err(std::iter::once(summary).chain(bad).collect::<Vec<_>>().join("\n")) }
}

fn t0_builds(ws: &Path, targets: &[&str]) -> Step {
    let checks = targets.iter().map(|target| {
        let mut c = cargo(ws, &["build", "--locked", "--no-default-features", "--target", target]);
        for package in T0_CRATES { c.args(["-p", package]); }
        (*target, run(c))
    }).collect::<Vec<_>>();
    let failed = checks.iter().any(|(_, result)| result.is_err());
    let detail = checks.into_iter().map(|(target, result)| match result {
        Ok(()) => format!("{target}: PASS {}", T0_CRATES.join(", ")),
        Err(error) => format!("{target}: FAIL {error}"),
    }).collect::<Vec<_>>().join("\n");
    if failed { Err(detail) } else { Ok(detail) }
}

fn workspace_msrv(ws: &Path) -> Result<String, String> {
    let source = std::fs::read_to_string(ws.join("Cargo.toml")).map_err(|e| e.to_string())?;
    let doc: toml::Value = toml::from_str(&source).map_err(|e| e.to_string())?;
    doc["workspace"]["package"]["rust-version"].as_str().map(String::from).ok_or("workspace rust-version missing".into())
}

/// The full Linux gate compiles code and test targets with the compiler promised by Cargo.toml.
/// A private target directory prevents later stable and nightly steps from rebuilding the same artifacts.
fn msrv_build_commands(ws: &Path, declared: &str, host_only: bool) -> Option<[Command; 2]> {
    if host_only { return None; }
    Some([
        &["check", "--workspace", "--all-targets", "--locked"][..],
        &["test", "--workspace", "--locked", "--no-run"][..],
    ].map(|args| {
        let mut c = Command::new("rustup");
        c.args(["run", declared, "cargo"]).args(args).current_dir(ws).env("CARGO_TARGET_DIR", ws.join("target/msrv"));
        c
    }))
}

fn declared_toolchain_build(ws: &Path, host_only: bool) -> Step {
    let declared = workspace_msrv(ws)?;
    let Some([check, tests]) = msrv_build_commands(ws, &declared, host_only) else {
        return Ok(format!("NOT RUN: Rust {declared} execution omitted by --host-only; pinned MSRV CI job and full Linux gate cover it"));
    };
    let logs = ws.join("target/gate-tests");
    std::fs::create_dir_all(&logs).map_err(|e| e.to_string())?;
    combine_steps([
        ("locked workspace/all-target check", checked_command(check, &logs.join("msrv-check.log")).map(|_| format!("Rust {declared}; target/gate-tests/msrv-check.log"))),
        ("locked workspace test build", checked_command(tests, &logs.join("msrv-test-build.log")).map(|_| format!("Rust {declared}; target/gate-tests/msrv-test-build.log"))),
    ])
}

fn declared_msrv(ws: &Path, meta: &Metadata) -> Step {
    let declared = workspace_msrv(ws)?;
    let version = |s: &str| -> Option<(u64, u64, u64)> {
        let mut n = s.split('.');
        Some((n.next()?.parse().ok()?, n.next().unwrap_or("0").parse().ok()?, n.next().unwrap_or("0").parse().ok()?))
    };
    let declared_version = version(&declared).ok_or("invalid workspace rust-version")?;
    let mut bad = Vec::new();
    for p in resolved(meta) {
        if let Some(required) = &p.rust_version {
            if version(&required.to_string()).is_some_and(|v| v > declared_version) {
                bad.push(format!("{} {} requires Rust {required}", p.name, p.version));
            }
        }
    }
    let summary = format!("workspace declares Rust {declared}; checked every locked all-features dependency");
    if bad.is_empty() { Ok(summary) } else { Err(std::iter::once(summary).chain(bad).collect::<Vec<_>>().join("\n")) }
}

/// True when the SPDX expression is well formed, every `WITH` names a listed exception, and the expression can be
/// satisfied with allowed licences (`OR`: any branch, `AND`: every term).
fn spdx_ok(expr: &str) -> bool {
    let s = expr.replace('(', " ( ").replace(')', " ) ").replace('/', " OR ");
    let t: Vec<&str> = s.split_whitespace().collect();
    let mut i = 0;
    spdx_or(&t, &mut i) == Some(true) && i == t.len()
}
fn spdx_or(t: &[&str], i: &mut usize) -> Option<bool> {
    let mut v = spdx_and(t, i)?;
    while t.get(*i).is_some_and(|w| w.eq_ignore_ascii_case("OR")) {
        *i += 1;
        v |= spdx_and(t, i)?;
    }
    Some(v)
}
fn spdx_and(t: &[&str], i: &mut usize) -> Option<bool> {
    let mut v = spdx_atom(t, i)?;
    while t.get(*i).is_some_and(|w| w.eq_ignore_ascii_case("AND")) {
        *i += 1;
        v &= spdx_atom(t, i)?;
    }
    Some(v)
}
fn spdx_atom(t: &[&str], i: &mut usize) -> Option<bool> {
    let w = *t.get(*i)?;
    *i += 1;
    if [")", "OR", "AND", "WITH"].iter().any(|k| w.eq_ignore_ascii_case(k)) {
        return None;
    }
    if w == "(" {
        let v = spdx_or(t, i)?;
        (t.get(*i) == Some(&")")).then(|| *i += 1)?;
        return Some(v);
    }
    if t.get(*i).is_some_and(|x| x.eq_ignore_ascii_case("WITH")) {
        SPDX_EXCEPTIONS.contains(t.get(*i + 1)?).then(|| *i += 2)?;
    }
    Some(LICENCES.contains(&w))
}

enum Outcome {
    Pass,
    Red,
    Setup(String),
    Incomplete,
}

/// Where test `name`'s own thread last panicked, `(file, line, column)`, from the test harness's output.
fn panic_at(out: &str, name: &str) -> Option<(String, usize, usize)> {
    let sec = out.split_once(&format!("---- {name} stdout ----"))?.1;
    let sec = sec.split("\n---- ").next().unwrap_or("");
    let thread = format!("thread '{name}'");
    let loc = sec.lines().filter(|l| l.starts_with(&thread)).filter_map(|l| Some(l.split_once(" panicked at ")?.1.trim_end_matches(':'))).last()?;
    let mut it = loc.rsplitn(3, ':');
    let (col, line) = (it.next()?.parse().ok()?, it.next()?.parse().ok()?);
    Some((it.next()?.to_string(), line, col))
}

/// The verdict for a test that failed away from its registered assertion, keeping what its own thread said (the
/// panic message and any report it printed) on the one line, so a load-induced failure can be told from a defect.
fn wrong_location(out: &str, name: &str, want_file: &str, want: (usize, usize)) -> String {
    let said = out.split_once(&format!("---- {name} stdout ----")).map_or("", |s| s.1.split("\n---- ").next().unwrap_or("").split("\nfailures:").next().unwrap_or(""));
    let said: String = said.lines().map(str::trim_end).filter(|l| !l.is_empty() && !l.starts_with("note: run with")).collect::<Vec<_>>().join(" | ").chars().take(6000).collect();
    match panic_at(out, name) {
        Some((f, l, c)) => format!("WRONG LOCATION: panicked at {f}:{l}:{c}, expected the assertion at {want_file}:{}:{}; the test said: {said}", want.0, want.1),
        None => format!("WRONG LOCATION: no panic message; the test said: {said}"),
    }
}

/// Where an assertion macro is invoked in `t`: the position of its name, which a failing assertion's panic names.
fn asserts(t: &[(Pos, Tok)]) -> Vec<Pos> {
    const NAMES: [&str; 6] = ["assert", "assert_eq", "assert_ne", "debug_assert", "debug_assert_eq", "debug_assert_ne"];
    t.windows(2)
        .filter_map(|w| match w {
            [(at, Tok::Id(n)), (_, Tok::P('!'))] if NAMES.contains(&n.as_str()) => Some(*at),
            _ => None,
        })
        .collect()
}

/// Whether the panic location, relative to `ws`, is an assertion macro's name. Any other panic, such as `unwrap`,
/// `expect`, indexing, overflow, `todo!` or a `#[track_caller]` helper, points elsewhere.
fn at_assert(ws: &Path, (file, line, col): &(String, usize, usize)) -> bool {
    std::fs::read_to_string(ws.join(file)).is_ok_and(|s| asserts(&lex(&s)).contains(&(*line, *col)))
}

/// A failing test is red only when its own thread panicked at an `assert*!` in the conformance crate's sources.
fn classify(failures: &str, name: &str, ws: &Path, dir: &Path) -> Outcome {
    match panic_at(failures, name) {
        None => Outcome::Setup("no panic message".into()),
        Some(loc) if ws.join(&loc.0).starts_with(dir) && at_assert(ws, &loc) => Outcome::Red,
        Some((f, l, c)) => Outcome::Setup(format!("panicked at {f}:{l}:{c}")),
    }
}

fn red_registry(ws: &Path, meta: &Metadata, root: &Path) -> Step {
    let dir = ws.join("crates").join(RED_CRATE);
    let reg: Red = toml::from_str(&std::fs::read_to_string(dir.join("RED.toml")).map_err(|e| format!("RED.toml: {e}"))?)
        .map_err(|e| format!("RED.toml: {e}"))?;
    let pkg = meta.packages.iter().find(|p| p.name.as_str() == RED_CRATE).ok_or("conformance crate not in the workspace")?;
    let mut exes = Vec::new();
    for m in test_build(ws, &["-p", RED_CRATE], None)? {
        let Message::CompilerArtifact(a) = m else { continue };
        if let (Some(exe), true, true) = (a.executable, a.profile.test, a.package_id == pkg.id) {
            exes.push((a.target.name, exe));
        }
    }
    if exes.is_empty() {
        return Err(format!("no {RED_CRATE} test executables built"));
    }
    let (mut ran, mut bad) = (BTreeMap::new(), Vec::new());
    for (target, exe) in &exes {
        let run = |args: &[&str]| {
            {
                let mut c = Command::new(exe);
                c.args(args).current_dir(&dir).env("EVENT_VISION_SDK_OPENEB_REF", root);
                run_with_deadline(c, &ws.join("target/gate-tests/red.log"), std::time::Duration::from_secs(MUTANT_SECS))
            }
        };
        let list = run(&["--list", "--ignored"])?;
        if list.0 != Some(0) {
            bad.push(format!("{target}: listing ignored tests failed ({})", format!("{:?}", list.0)));
            continue;
        }
        let listed: Vec<String> = list.1.lines().filter_map(|l| l.strip_suffix(": test")).map(String::from).collect();
        if listed.is_empty() {
            continue;
        }
        let o = run(&["--ignored"])?;
        let text = o.1;
        let (head, failures) = text.split_once("\nfailures:\n").unwrap_or((&text, ""));
        let res: BTreeMap<&str, &str> = head.lines().filter_map(|l| l.strip_prefix("test ")?.split_once(" ... ")).collect();
        let failed = res.values().any(|r| *r == "FAILED");
        if !text.lines().any(|l| l.starts_with("test result: ")) || o.0 != Some(if failed { 101 } else { 0 }) {
            bad.push(format!("{target}: test executable ended abnormally ({}), {} of {} ignored tests reported", format!("{:?}", o.0), res.len(), listed.len()));
        }
        bad.extend(res.keys().filter(|n| !listed.iter().any(|l| l == *n)).map(|n| format!("{target}::{n}: result for a test not listed as ignored")));
        for n in &listed {
            let outcome = match res.get(n.as_str()) {
                Some(&"ok") => Outcome::Pass,
                Some(&"FAILED") => classify(failures, n, ws, &dir),
                _ => Outcome::Incomplete,
            };
            ran.insert(format!("{target}::{n}"), outcome);
        }
    }
    for r in &reg.red {
        match ran.get(r) {
            None => bad.push(format!("registered {r}: no such ignored test")),
            Some(Outcome::Pass) => bad.push(format!("registered {r}: now passes, promote it")),
            Some(Outcome::Setup(d)) => bad.push(format!("registered {r}: setup failure, {d}, not at an assertion")),
            Some(Outcome::Red | Outcome::Incomplete) => {}
        }
    }
    for (n, o) in &ran {
        match o {
            Outcome::Incomplete => bad.push(format!("ignored {n}: no completed result")),
            Outcome::Red | Outcome::Setup(_) if !reg.red.contains(n) => bad.push(format!("ignored {n} fails but is not in RED.toml")),
            _ => {}
        }
    }
    let summary = format!("{} ignored tests in {} executables, {} registered red, each failing at an assertion", ran.len(), exes.len(), reg.red.len());
    if bad.is_empty() { Ok(summary) } else { Err(bad.join("\n")) }
}

/// Test results by `<target>::<name>`: `Some(passed)`, or `None` for an ignored test. A name not here is no test.
type Results = BTreeMap<String, Option<bool>>;

/// The obligation registry against the conformance crate's tests (registered ones run) and the rows of the gate's
/// earlier steps, which a registry entry names as `xtask::<step>`. A run that does not complete fails.
fn obligations(ws: &Path, root: &Path, rows: &[(String, Option<Step>)], milestone: Option<usize>) -> Step {
    let dir = ws.join("crates").join(RED_CRATE);
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).map_err(|e| format!("{f}: {e}"));
    let reg: Obligations = toml::from_str(&read("OBLIGATIONS.toml")?).map_err(|e| format!("OBLIGATIONS.toml: {e}"))?;
    let named: BTreeSet<&str> = reg.obligation.iter().flat_map(|o| &o.tests).map(String::as_str).collect();
    let mut results: Results = rows.iter().map(|(n, r)| (format!("xtask::{n}"), Some(matches!(r, Some(Ok(_)))))).collect();
    let mut broken = Vec::new();
    for (target, exe) in test_exes(test_build(ws, &["-p", RED_CRATE], None)?, &Path::new("crates").join(RED_CRATE).join("Cargo.toml")) {
        let run = |args: &[&str]| {
            {
                let mut c = Command::new(&exe);
                c.args(args).current_dir(&dir).env("EVENT_VISION_SDK_OPENEB_REF", root);
                run_with_deadline(c, &ws.join("target/gate-tests/obligations.log"), std::time::Duration::from_secs(MUTANT_SECS))
            }
        };
        let list = |args: &[&str]| -> Result<Vec<String>, String> {
            let o = run(args)?;
            if o.0 != Some(0) {
                return Err(format!("{target}: listing tests failed ({})", format!("{:?}", o.0)));
            }
            Ok(o.1.lines().filter_map(|l| l.strip_suffix(": test")).map(String::from).collect())
        };
        let (all, ignored) = (list(&["--list"])?, list(&["--list", "--ignored"])?);
        let mine: Vec<&str> =
            all.iter().map(String::as_str).filter(|n| named.contains(format!("{target}::{n}").as_str()) && !ignored.iter().any(|i| i == n)).collect();
        let mut passed = BTreeMap::new();
        if !mine.is_empty() {
            let o = run(&[&["--exact"][..], &mine].concat())?;
            match run_results(o.0, &o.1, &mine) {
                Ok(r) => passed = r,
                Err(e) => broken.push(format!("{target}: {e}")),
            }
        }
        for n in &all {
            results.insert(format!("{target}::{n}"), (!ignored.contains(n)).then(|| passed.get(n.as_str()) == Some(&true)));
        }
    }
    let judged = judge(&reg.obligation, &results, milestone);
    if broken.is_empty() {
        return judged;
    }
    Err(broken.into_iter().chain([judged.unwrap_or_else(|e| e)]).collect::<Vec<_>>().join("\n"))
}

/// Each named test's result from one `--exact` run of a test executable, read from the harness's own records only:
/// one `test <name> ... ok|FAILED` line per name before the failures section (which repeats the tests' captured
/// output), a closing `test result:` line whose counts match those records, and the exit code they imply. Anything
/// else is an error, never a pass.
fn run_results(code: Option<i32>, out: &str, names: &[&str]) -> Result<BTreeMap<String, bool>, String> {
    let head = out.split_once("\nfailures:\n").map_or(out, |h| h.0);
    let mut res = BTreeMap::new();
    for (n, r) in head.lines().filter_map(|l| l.strip_prefix("test ")?.split_once(" ... ")) {
        let ok = match r {
            "ok" => true,
            "FAILED" => false,
            _ => return Err(format!("test {n}: result {r:?}")),
        };
        if !names.contains(&n) || res.insert(n.to_string(), ok).is_some() {
            return Err(format!("a record for {n} beyond one per named test"));
        }
    }
    let (p, f) = (res.values().filter(|ok| **ok).count(), res.values().filter(|ok| !**ok).count());
    let summary = out.lines().filter_map(|l| l.strip_prefix("test result: ")).last();
    let counts = summary.and_then(|s| {
        let mut it = s.split_once(". ")?.1.split("; ");
        let mut n = |w: &str| it.next()?.strip_suffix(w)?.parse::<usize>().ok();
        Some((n(" passed")?, n(" failed")?))
    });
    if res.len() != names.len() || counts != Some((p, f)) || code != Some(if f == 0 { 0 } else { 101 }) {
        return Err(format!("run did not complete (exit {code:?}): {} of {} results, summary {summary:?}", res.len(), names.len()));
    }
    Ok(res)
}

/// The obligation step. Each registry entry has one id, a one-line statement, a known due milestone and an invariant
/// (none for an acceptance check). Evidence is bound: an entry's tests are `inv_iN::today_iN_*` tests of its own
/// invariant (`today_*` for an acceptance check), each proving one entry; a row of the gate proves only its
/// `XTASK_EVIDENCE` obligation. A milestone is complete when
/// an entry is due at it and every entry it requires (`gate`) has tests, each existing, not ignored and passing.
/// `--milestone M` fails unless M is complete; without it the step holds phase A and lists the complete milestones.
fn judge(reg: &[Obligation], results: &Results, milestone: Option<usize>) -> Step {
    let mut bad = Vec::new();
    let due = |o: &Obligation| MILESTONES.iter().position(|m| *m == o.due);
    let (mut ids, mut bound) = (BTreeSet::new(), BTreeMap::new());
    for o in reg {
        let id = o.id.as_str();
        if !ids.insert(id) {
            bad.push(format!("{id}: registered twice"));
        }
        if o.statement.trim().is_empty() || o.statement.contains('\n') {
            bad.push(format!("{id}: the statement is not one line"));
        }
        match due(o) {
            None => bad.push(format!("{id}: due {:?} is no milestone", o.due)),
            Some(d) if d > B7 && o.reason.as_deref().map_or(true, |r| r.trim().is_empty()) => bad.push(format!("{id}: due {} without a reason", o.due)),
            _ => {}
        }
        if o.inv.is_none() && o.class != ACCEPTANCE {
            bad.push(format!("{id}: no invariant"));
        }
        let inv = o.inv.as_deref().unwrap_or("").to_lowercase();
        for t in &o.tests {
            if let Some(other) = bound.insert(t.as_str(), id) {
                bad.push(format!("{t}: evidence for both {other} and {id}"));
            }
            let fits = match (XTASK_EVIDENCE.iter().find(|(_, s)| *s == t.as_str()), t.split_once("::")) {
                (Some((owner, _)), _) => *owner == id,
                (None, Some((target, n))) if target != "xtask" && n.starts_with("today_") => {
                    o.class == ACCEPTANCE || (target == format!("inv_{inv}") && n.starts_with(&format!("today_{inv}_")))
                }
                _ => false,
            };
            if !fits {
                bad.push(format!("{id}: {t} cannot prove it"));
            } else if !results.contains_key(t) {
                bad.push(format!("{id}: no test {t}"));
            }
        }
        if let Some((_, s)) = XTASK_EVIDENCE.iter().find(|(owner, _)| *owner == id) {
            if o.tests != [s.to_string()] {
                bad.push(format!("{id}: its evidence is {s} alone"));
            }
        }
    }

    let lacks = |o: &Obligation| -> Vec<String> {
        if o.tests.is_empty() {
            return vec![(if o.class == ACCEPTANCE { "acceptance pending, no test" } else { "no test" }).into()];
        }
        o.tests
            .iter()
            .filter_map(|t| match results.get(t) {
                None => Some(format!("no test {t}")),
                Some(None) => Some(format!("{t} ignored")),
                Some(Some(false)) => Some(format!("{t} failing")),
                Some(Some(true)) => None,
            })
            .collect()
    };
    let held = |m: usize| -> Vec<&Obligation> { reg.iter().filter(|o| due(o).is_some_and(|d| gate(m).contains(&d))).collect() };
    let own = |m: usize| reg.iter().any(|o| due(o) == Some(m));
    let met = |m: usize, acc: bool| held(m).iter().filter(|o| acc || o.class != ACCEPTANCE).all(|o| lacks(o).is_empty());
    let list = |f: &dyn Fn(usize) -> bool| {
        let ms: Vec<&str> = (0..MILESTONES.len()).filter(|&m| f(m)).map(|m| MILESTONES[m]).collect();
        if ms.is_empty() { "none".into() } else { ms.join(", ") }
    };
    let at = milestone.unwrap_or(0);
    let verdict = match (own(at), met(at, true), met(at, false)) {
        (false, _, _) => {
            bad.push(format!("nothing registered is due at {}", MILESTONES[at]));
            "nothing due"
        }
        (true, true, _) => "complete",
        (true, false, true) => "baseline obligations satisfied, acceptance pending: not complete",
        (true, false, false) => "not complete",
    };
    let h = held(at);
    bad.extend(h.iter().flat_map(|o| lacks(o).into_iter().map(move |l| format!("{}: due {}, {l}", o.id, o.due))));
    let mut by_due = BTreeMap::new();
    for o in reg {
        *by_due.entry(due(o).unwrap_or(usize::MAX)).or_insert(0) += 1;
    }
    let summary = format!(
        "{} registered ({} acceptance checks), due {}\ncomplete: {}\nbaseline obligations satisfied, acceptance pending: {}\nmilestone {}{}: {} required, {} met; {verdict}",
        reg.len(),
        reg.iter().filter(|o| o.class == ACCEPTANCE).count(),
        by_due.iter().map(|(d, n)| format!("{} {n}", MILESTONES.get(*d).unwrap_or(&"?"))).collect::<Vec<_>>().join(", "),
        list(&|m| own(m) && met(m, true)),
        list(&|m| own(m) && !met(m, true) && met(m, false)),
        MILESTONES[at],
        if milestone.is_some() { "" } else { " (default)" },
        h.len(),
        h.iter().filter(|o| lacks(o).is_empty()).count(),
    );
    if bad.is_empty() { Ok(summary) } else { Err([summary].into_iter().chain(bad).collect::<Vec<_>>().join("\n")) }
}

/// The test executables in a test build's messages of the package whose manifest path ends with `manifest`, by target.
fn test_exes(msgs: Vec<Message>, manifest: &Path) -> BTreeMap<String, PathBuf> {
    let mut exes = BTreeMap::new();
    for m in msgs {
        let Message::CompilerArtifact(a) = m else { continue };
        if let (Some(exe), true, true) = (a.executable, a.profile.test, a.manifest_path.as_std_path().ends_with(manifest)) {
            exes.insert(a.target.name.clone(), exe.into_std_path_buf());
        }
    }
    exes
}

/// Explicit mutation registrations execute their named test even when ordinary discovery ignores it.
fn registered_external_test_args(name: &str) -> Vec<&str> {
    vec!["--exact", "--include-ignored", name]
}

/// Runs a test executable to its end, or kills it after `MUTANT_SECS`: `(exit code, output)`, the code `None` when
/// the process was killed or ended by a signal.
fn run_test(exe: &Path, args: &[&str], cwd: &Path, log: &Path, root: &Path) -> Result<(Option<i32>, String), String> {
    let mut c = Command::new(exe);
    c.args(args).current_dir(cwd).env("EVENT_VISION_SDK_OPENEB_REF", root).envs(TEST_PATH.get().map(|p| ("PATH", p)));
    run_with_deadline(c, log, std::time::Duration::from_secs(MUTANT_SECS))
}

/// Capture output in a file (never a full pipe), reap the child, and kill only its own process group on timeout.
fn run_with_deadline(command: Command, log: &Path, limit: std::time::Duration) -> Result<(Option<i32>, String), String> {
    run_with_deadline_check(command, log, limit, |start| start.elapsed())
}

fn run_with_deadline_check(mut command: Command, log: &Path, limit: std::time::Duration, mut elapsed: impl FnMut(std::time::Instant) -> std::time::Duration) -> Result<(Option<i32>, String), String> {
    let f = std::fs::File::create(log).map_err(|e| format!("{}: {e}", log.display()))?;
    let g = f.try_clone().map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.stdout(f).stderr(g).spawn().map_err(|e| e.to_string())?;
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().map_err(|e| e.to_string())? { break Some(s); }
        if elapsed(start) >= limit {
            #[cfg(unix)]
            { let _ = Command::new("kill").args(["-KILL", "--", &format!("-{}", child.id())]).status(); }
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    let mut out = std::fs::read_to_string(log).map_err(|e| format!("{}: {e}", log.display()))?;
    if status.is_none() { out.push_str(&format!("\nTIMEOUT after {}ms\n", limit.as_millis())); }
    Ok((status.and_then(|s| s.code()), out))
}

/// Copies the workspace's sources to `to`, leaving out `.git` and every `target` directory.
fn copy_tree(from: &Path, to: &Path) -> Result<(), String> {
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    std::fs::create_dir_all(to).map_err(|e| err(to, e))?;
    for e in std::fs::read_dir(from).map_err(|e| err(from, e))? {
        let p = e.map_err(|e| err(from, e))?.path();
        let name = p.file_name().unwrap_or_default();
        if p.is_dir() {
            if name != "target" && name != ".git" && name != "evidence" && name != "memcap" {
                copy_tree(&p, &to.join(name))?;
            }
        } else {
            std::fs::copy(&p, to.join(name)).map_err(|e| err(&p, e))?;
        }
    }
    Ok(())
}

/// The registered assertion: the last assertion macro invoked at or before `at`, text on exactly one line of `src`.
fn registered(src: &str, at: &str) -> Result<Pos, String> {
    let hits: Vec<Pos> = src.lines().enumerate().filter_map(|(i, l)| l.find(at).map(|b| (i + 1, l[..b].chars().count() + 1))).collect();
    let [here] = hits[..] else { return Err(format!("`at` text on {} lines", hits.len())) };
    asserts(&lex(src)).into_iter().filter(|a| *a <= here).last().ok_or_else(|| "no assertion at or before `at`".into())
}

/// Whether bytes `b..b + len` of `src` reach into a `#[test]` function body, braces included.
fn in_test_body(src: &str, b: usize, len: usize) -> bool {
    let pos = |b: usize| {
        let before = &src[..b];
        (before.matches('\n').count() + 1, before.rsplit('\n').next().unwrap_or("").chars().count() + 1)
    };
    let (from, to) = (pos(b), pos(b + len));
    let t = lex(src);
    let p = |k: usize, ch: char| matches!(t.get(k), Some((_, Tok::P(x))) if *x == ch);
    let id = |k: usize, f: &dyn Fn(&str) -> bool| matches!(t.get(k), Some((_, Tok::Id(x))) if f(x));
    // A `#[test]` function, or any function named like a checked test whatever attribute makes it one
    // (`#[cfg_attr(test, test)]`, a macro): the mutation step covers only `plant_*` and `today_*` tests.
    let test_fn = |k: usize| {
        (p(k, '#') && p(k + 1, '[') && id(k + 2, &|x| x == "test") && p(k + 3, ']'))
            || (id(k, &|x| x == "fn") && id(k + 1, &|x| x.starts_with("plant_") || x.starts_with("today_")))
    };
    (0..t.len()).filter(|&k| test_fn(k)).any(|k| {
        let Some(open) = (k + 4..t.len()).find(|&j| p(j, '{')) else { return false };
        let mut depth = 0;
        let close = (open..t.len()).find(|&j| {
            depth += p(j, '{') as i32 - p(j, '}') as i32;
            depth == 0
        });
        // An unclosed body runs to the end of the file.
        from <= close.map_or((usize::MAX, 0), |j| t[j].0) && t[open].0 < to
    })
}

fn mutation_key(m: &Mutation) -> String {
    format!("{}::{}", m.package.as_deref().unwrap_or(RED_CRATE), m.test)
}

fn number(mutations: &mut [Mutation]) {
    for (i, m) in mutations.iter_mut().enumerate() {
        m.id = i + 1;
    }
}

fn outcome(m: &Mutation, verdict: &Result<(), String>) -> String {
    match verdict {
        Ok(()) => format!("caught #{} {} at {:?}", m.id, m.test, m.at),
        Err(e) => format!("#{} {} ({:?} -> {:?}): {e}", m.id, m.test, m.old.trim(), m.new.trim()),
    }
}

fn oracle_path(file: &Path, test_file: &Path) -> bool {
    (file == test_file && file.components().any(|c| c.as_os_str() == "tests")) || file.ends_with("src/truth.rs") || file.ends_with("src/fake.rs")
}

// Registry anchors use LF even when a source archive has CRLF. Only the throwaway mutation copy
// is normalized; uniqueness, test-body protection and registered panic locations remain mandatory.
fn mutation_source(file: &Path) -> std::io::Result<String> {
    std::fs::read_to_string(file).map(|src| src.replace("\r\n", "\n"))
}

fn registered_python(source: &str, at: &str) -> Result<usize, String> {
    let hits = source.lines().enumerate().filter(|(_, l)| l.contains(at)).map(|(i, _)| i).collect::<Vec<_>>();
    let [line] = hits.as_slice() else { return Err(format!("Python at text occurs on {} lines", hits.len())) };
    source.lines().take(line + 1).enumerate().filter(|(_, l)| l.trim_start().starts_with("assert "))
        .map(|(i, _)| i + 1).last().ok_or_else(|| "no Python assertion at or before at".into())
}

fn python_assertion_failed(code: Option<i32>, out: &str, node: &str, line: usize) -> bool {
    let file = node.split("::").next().unwrap_or("");
    code == Some(1) && out.contains("AssertionError") && out.contains(&format!("FAILED {node}"))
        && out.contains(&format!("{file}:{line}:")) && out.contains("1 failed") && !out.contains("1 error")
}

/// The mutation check: every `plant_*` and green `today_*` test of the conformance crate has a planted defect in
/// MUTATIONS.toml, passes on the unmodified sources, and fails on each of its defects, planted outside every `#[test]`
/// function body, by a panic at the registered assertion's macro. Runs in a copy of the workspace under
/// `target/mutants`, so the tree under test is never edited.
fn comparison_mutation_test(test: &str) -> bool {
    test == "speed1::today_s1_real_files_sinks_equal_generic_path"
}

fn host_has_isa(isa: &str) -> Result<bool, String> {
    let known = matches!(isa, "avx2" | "avx512");
    if !known {
        return Err(format!("unknown isa {isa:?}: one of avx2, avx512"));
    }
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt");
        let avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vl");
        Ok(avx2 && (isa == "avx2" || avx512))
    }
    #[cfg(not(target_arch = "x86_64"))]
    Ok(false)
}

fn isa_not_run(reg: &mut Vec<Mutation>, has: impl Fn(&str) -> Result<bool, String>) -> Result<Vec<Mutation>, String> {
    let (mut kept, mut not_run) = (Vec::new(), Vec::new());
    for m in std::mem::take(reg) {
        match m.isa.as_deref() {
            Some(isa) if !has(isa).map_err(|e| format!("{}: {e}", m.test))? => not_run.push(m),
            _ => kept.push(m),
        }
    }
    *reg = kept;
    Ok(not_run)
}

fn isa_summary(not_run: &[Mutation]) -> String {
    if not_run.is_empty() {
        return String::new();
    }
    let rows: Vec<String> = not_run.iter().map(|m| format!("#{} {} needs {}: {:?} -> {:?}", m.id, m.test, m.isa.as_deref().unwrap_or(""), m.old.trim(), m.new.trim())).collect();
    format!("\nNOT RUN: {} ISA-bound plants, this host lacks the instruction set they need (neither caught nor missed; the gate of record runs them on an AVX-512 host):\n{}", not_run.len(), rows.join("\n"))
}

fn host_has_device(device: &str) -> Result<bool, String> {
    if device != "cuda" {
        return Err(format!("unknown device {device:?}: cuda"));
    }
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|v| v.is_empty() || v == "-1") {
        return Ok(false);
    }
    Ok(Command::new("nvidia-smi").arg("-L").output()
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).lines().any(|l| l.starts_with("GPU "))))
}

fn device_not_run(reg: &mut Vec<Mutation>, has: impl Fn(&str) -> Result<bool, String>) -> Result<Vec<Mutation>, String> {
    let (mut kept, mut not_run) = (Vec::new(), Vec::new());
    for m in std::mem::take(reg) {
        match m.device.as_deref() {
            Some(device) if !has(device).map_err(|e| format!("{}: {e}", m.test))? => not_run.push(m),
            _ => kept.push(m),
        }
    }
    *reg = kept;
    Ok(not_run)
}

fn known_requires(reg: &[Mutation]) -> Result<(), String> {
    match reg.iter().find(|m| m.requires.as_deref().is_some_and(|r| r != "torch")) {
        Some(m) => Err(format!("{}: unknown requires {:?}: torch", m.test, m.requires.as_deref().unwrap_or(""))),
        None => Ok(()),
    }
}

fn torch_not_run(reg: &mut Vec<Mutation>, install: impl FnOnce() -> Result<(), String>, cuda: impl FnOnce() -> Result<(), String>) -> (Vec<Mutation>, Option<String>) {
    let torch = |m: &Mutation| m.device.is_some() || m.requires.is_some();
    if !reg.iter().any(torch) {
        return (Vec::new(), None);
    }
    let (why, cut): (_, fn(&Mutation) -> bool) = match install() {
        Err(why) => (why, |m| m.device.is_some() || m.requires.is_some()),
        Ok(()) if !reg.iter().any(|m| m.device.is_some()) => return (Vec::new(), None),
        Ok(()) => match cuda() {
            Ok(()) => return (Vec::new(), None),
            Err(why) => (why, |m| m.device.is_some()),
        },
    };
    let (not_run, kept) = std::mem::take(reg).into_iter().partition(cut);
    *reg = kept;
    (not_run, Some(why))
}

fn device_rows(not_run: &[Mutation]) -> String {
    not_run.iter().map(|m| format!("#{} {} needs {}: {:?} -> {:?}", m.id, m.test, m.device.as_deref().or(m.requires.as_deref()).unwrap_or(""), m.old.trim(), m.new.trim())).collect::<Vec<_>>().join("\n")
}

fn device_summary(not_run: &[Mutation]) -> String {
    if not_run.is_empty() {
        return String::new();
    }
    format!("\nNOT RUN: {} CUDA-bound plants, this host has no CUDA device (neither caught nor missed; a gate on a host with a CUDA device runs them):\n{}", not_run.len(), device_rows(not_run))
}

fn torch_summary(not_run: &[Mutation], why: Option<&str>) -> String {
    match why {
        Some(why) if !not_run.is_empty() => format!("\nNOT RUN: {} torch plants (CUDA-bound, or needing torch on any host), torch or the CUDA preflight failed on this host (neither caught nor missed): {why}\n{}", not_run.len(), device_rows(not_run)),
        _ => String::new(),
    }
}

fn mutations(ws: &Path, root: Option<&Path>) -> Step { mutations_selected(ws, root, None) }

fn mutations_selected(ws: &Path, root: Option<&Path>, filter: Option<&str>) -> Step {
    let rel = Path::new("crates").join(RED_CRATE);
    let toml_path = ws.join(&rel).join("MUTATIONS.toml");
    let mut reg: Mutations = toml::from_str(&std::fs::read_to_string(&toml_path).map_err(|e| format!("MUTATIONS.toml: {e}"))?)
        .map_err(|e| format!("MUTATIONS.toml: {e}"))?;
    number(&mut reg.mutation);
    if let Some(filter) = filter { reg.mutation.retain(|m| mutation_key(m).contains(filter)); }
    known_requires(&reg.mutation)?;
    let omitted: Vec<_> = reg.mutation.iter().filter(|m| root.is_none() && comparison_mutation_test(&m.test))
        .map(|m| format!("#{} {} ({})", m.id, m.test, m.file.as_deref().unwrap_or("test model"))).collect();
    reg.mutation.retain(|m| root.is_some() || !comparison_mutation_test(&m.test));
    let isa_omitted = isa_not_run(&mut reg.mutation, host_has_isa)?;
    let device_omitted = device_not_run(&mut reg.mutation, host_has_device)?;
    let mut isa_keys: BTreeSet<String> = isa_omitted.iter().chain(&device_omitted).map(mutation_key).collect();
    let child_root = root.unwrap_or(Path::new("/dev/null"));
    let (base, copy) = (ws.join("target").join("mutants"), ws.join("target").join("mutants").join("ws"));
    let target = base.join("target");
    if copy.exists() {
        std::fs::remove_dir_all(&copy).map_err(|e| format!("{}: {e}", copy.display()))?;
    }
    copy_tree(ws, &copy)?;
    let (dir, manifest) = (copy.join(&rel), rel.join("Cargo.toml"));
    let metadata = MetadataCommand::new().current_dir(&copy).exec().map_err(|e| e.to_string())?;
    let location = |m: &Mutation| -> Result<(PathBuf, PathBuf, &'static str), String> {
        let package = m.package.as_deref().unwrap_or(RED_CRATE);
        let (target, _) = m.test.split_once("::").ok_or("test needs <target>::<name>")?;
        let pkg = metadata.workspace_packages().into_iter().find(|p| p.name.as_str() == package).ok_or("mutation package not in workspace")?;
        if let Some(node) = &m.python_test {
            let test = node.split("::").next().ok_or("Python mutation needs a pytest node")?;
            let source = pkg.manifest_path.parent().unwrap().as_std_path().join(test);
            let manifest = pkg.manifest_path.as_std_path().strip_prefix(&copy).map_err(|e| e.to_string())?.to_path_buf();
            return Ok((source.strip_prefix(&copy).map_err(|e| e.to_string())?.to_path_buf(), manifest, "--python"));
        }
        let t = pkg.targets.iter().find(|t| t.name == target && (t.is_test() || t.is_bin() || t.is_lib() || t.is_cdylib())).ok_or("mutation target not in package")?;
        let source = match &m.test_file {
            Some(file) => PathBuf::from(file),
            None => t.src_path.as_std_path().strip_prefix(&copy).map_err(|e| e.to_string())?.to_path_buf(),
        };
        let manifest = pkg.manifest_path.as_std_path().strip_prefix(&copy).map_err(|e| e.to_string())?.to_path_buf();
        let kind = if t.is_test() { "--test" } else if t.is_bin() { "--bin" } else { "--lib" };
        Ok((source, manifest, kind))
    };
    let log = base.join("test.log");

    // Discovery and baseline on the unmodified copy.
    let exes = test_exes(test_build(&copy, &["-p", RED_CRATE], Some(&target))?, &manifest);
    let mut tests = BTreeSet::new();
    for (t, exe) in &exes {
        let list = |args: &[&str]| -> Result<Vec<String>, String> {
            let (code, out) = run_test(exe, args, &dir, &log, child_root)?;
            if code != Some(0) {
                return Err(format!("{t}: listing tests failed ({code:?})"));
            }
            Ok(out.lines().filter_map(|l| l.strip_suffix(": test")).map(String::from).collect())
        };
        let ignored = list(&["--list", "--ignored"])?;
        let green: Vec<String> =
            list(&["--list"])?.into_iter().filter(|n| (n.starts_with("plant_") || n.starts_with("today_")) && !ignored.contains(n)
                && (root.is_some() || !comparison_mutation_test(&format!("{t}::{n}")))
                && filter.is_none_or(|f| format!("{RED_CRATE}::{t}::{n}").contains(f))).collect();
        if green.is_empty() {
            continue;
        }
        let names: Vec<&str> = green.iter().map(String::as_str).collect();
        let (code, out) = run_test(exe, &[&["--exact"][..], &names].concat(), &dir, &log, child_root)?;
        let failing: Vec<&str> = names.iter().copied().filter(|n| !out.contains(&format!("test {n} ... ok"))).collect();
        if code != Some(0) || !failing.is_empty() {
            return Err(format!("baseline: {t} fails on the unmodified sources ({code:?}): {}", failing.join(", ")));
        }
        tests.extend(green.into_iter().map(|n| format!("{RED_CRATE}::{t}::{n}")));
    }
    // Extra registrations use the same assertion-location contract, with their actual package and target.
    let python = if reg.mutation.iter().any(|m| m.python_test.is_some()) {
        Some(PythonGate::prepare(&copy, &base.join("python"))?)
    } else { None };
    let (torch_omitted, torch_why) = match &python {
        Some(env) => torch_not_run(&mut reg.mutation, || env.install_torch(&copy), || env.cuda_preflight(&copy)),
        None => (Vec::new(), None),
    };
    isa_keys.extend(torch_omitted.iter().map(mutation_key));
    if let Some(env) = &python {
        env.build_install(&copy, &base.join("wheels"))?;
    }
    let mut external = BTreeSet::new();
    for m in reg.mutation.iter().filter(|m| m.package.as_deref().is_some_and(|p| p != RED_CRATE)) {
        if !external.insert(mutation_key(m)) { continue; }
        let package = m.package.as_deref().unwrap();
        let (t, name) = m.test.split_once("::").ok_or("test needs <target>::<name>")?;
        let (_, package_manifest, kind) = location(m)?;
        if let Some(node) = &m.python_test {
            let mut c = python.as_ref().ok_or("Python mutation environment missing")?.pytest(&copy, root);
            c.args(["-q", "-ra", "--tb=short", node]);
            let (code, out) = run_with_deadline(c, &log, std::time::Duration::from_secs(MUTANT_SECS))?;
            if code != Some(0) || !out.contains("1 passed") {
                return Err(format!("baseline: {package}::{node} must run exactly one passing Python test: {out}"));
            }
            tests.insert(mutation_key(m));
            continue;
        }
        let mut args = vec!["-p", package, kind];
        if kind != "--lib" { args.push(t); }
        let exe = test_exes(test_build(&copy, &args, Some(&target))?, &package_manifest).remove(t).ok_or("no external mutation test executable")?;
        let cwd = copy.join(package_manifest.parent().ok_or("manifest has no parent")?);
        let (code, out) = run_test(&exe, &registered_external_test_args(name), &cwd, &log, child_root)?;
        if run_results(code, &out, &[name]).ok().and_then(|r| r.get(name).copied()) != Some(true) {
            return Err(format!("baseline: {package}::{t}::{name} fails: {out}"));
        }
        tests.insert(mutation_key(m));
    }
    let mut bad: Vec<String> = tests
        .iter()
        .filter(|n| !isa_keys.contains(*n) && !reg.mutation.iter().any(|m| mutation_key(m) == **n))
        .map(|n| format!("{n}: no registered mutation"))
        .collect();
    bad.extend(reg.mutation.iter().filter(|m| !tests.contains(&mutation_key(m))).map(|m| format!("#{} {}: registered, but not a plant_* or green today_* test", m.id, m.test)));

    let mut caught = 0;
    for m in reg.mutation.iter().filter(|m| tests.contains(&mutation_key(m))) {
        let (t, name) = m.test.split_once("::").ok_or_else(|| format!("{}: test is not <target>::<name>", m.test))?;
        let (test_rel, package_manifest, kind) = location(m)?;
        let package = m.package.as_deref().unwrap_or(RED_CRATE);
        let cwd = copy.join(package_manifest.parent().ok_or("manifest has no parent")?);
        let file = copy.join(m.file.as_deref().map_or(test_rel.clone(), PathBuf::from));
        let original = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let orig = mutation_source(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let verdict = (|| -> Result<(), String> {
            if orig.matches(&m.old).count() != 1 {
                return Err(format!("SETUP: `old` found {} times", orig.matches(&m.old).count()));
            }
            let code_test = name.rsplit("::").next().is_some_and(|n| n.starts_with("today_"));
            if code_test && oracle_path(file.strip_prefix(&copy).unwrap_or(&file), &test_rel) {
                return Err("SETUP: SDK plant targets a test oracle or test double".into());
            }
            // A defect is planted in a model or in the code, never in a test's own oracle.
            if in_test_body(&orig, orig.find(&m.old).unwrap_or(0), m.old.len()) {
                return Err("SETUP: `old` lies in a #[test] function body".into());
            }
            std::fs::write(&file, orig.replacen(&m.old, &m.new, 1)).map_err(|e| e.to_string())?;
            let src = std::fs::read_to_string(copy.join(&test_rel)).map_err(|e| e.to_string())?;
            if let Some(node) = &m.python_test {
                let want = registered_python(&src, &m.at).map_err(|e| format!("SETUP: {e}"))?;
                let env = python.as_ref().ok_or("Python mutation environment missing")?;
                env.build_install(&copy, &base.join("wheels")).map_err(|e| format!("BUILD ERROR: {e}"))?;
                let mut c = env.pytest(&copy, root);
                c.args(["-q", "-ra", "--tb=short", node]);
                let (code, out) = run_with_deadline(c, &log, std::time::Duration::from_secs(MUTANT_SECS))?;
                return if python_assertion_failed(code, &out, node, want) { Ok(()) }
                    else { Err(format!("MISSED OR WRONG LOCATION: pytest must fail at registered assertion line {want}: {out}")) };
            }
            let want = registered(&src, &m.at).map_err(|e| format!("SETUP: {e}"))?;
            let mut args = vec!["-p", package, kind];
            if kind != "--lib" { args.push(t); }
            let built = test_build(&copy, &args, Some(&target)).map_err(|e| format!("BUILD ERROR: {e}"))?;
            let exe = test_exes(built, &package_manifest).remove(t).ok_or("BUILD ERROR: no test executable")?;
            let (code, out) = run_test(&exe, &registered_external_test_args(name), &cwd, &log, child_root)?;
            let result = out.lines().find_map(|l| l.strip_prefix(&format!("test {name} ... ")));
            match result {
                Some("ok") => return Err("MISSED: the test passed".into()),
                Some("FAILED") if code == Some(101) && out.lines().any(|l| l.starts_with("test result: ")) => {}
                _ => return Err(format!("ABNORMAL EXIT ({code:?}), result {result:?}")),
            }
            let want_file = test_rel.to_string_lossy().replace('\\', "/");
            match panic_at(&out, name) {
                Some((f, l, c)) if f == want_file && (l, c) == want => Ok(()),
                _ => Err(wrong_location(&out, name, &want_file, want)),
            }
        })();
        std::fs::write(&file, &original).map_err(|e| format!("{}: {e}", file.display()))?;
        let line = outcome(m, &verdict);
        println!("{line}");
        if verdict.is_ok() { caught += 1; } else { bad.push(line); }
    }
    let plants = tests.iter().filter(|n| n.contains("::plant_")).count();
    let summary = format!(
        "{caught} of {} runnable planted defects caught, each at its registered assertion; {plants} plant_* and {} green today_* tests covered{}{}",
        reg.mutation.len(), tests.len() - plants,
        if omitted.is_empty() { String::new() } else { format!("\nPARTIAL: {} comparison plants NOT RUN without --data-root:\n{}", omitted.len(), omitted.join("\n")) },
        isa_summary(&isa_omitted) + &device_summary(&device_omitted) + &torch_summary(&torch_omitted, torch_why.as_deref())
    );
    if bad.is_empty() { Ok(summary) } else { Err([summary].into_iter().chain(bad).collect::<Vec<_>>().join("\n")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_checkout_keeps_the_committed_line_endings_on_every_os() {
        let ws = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask is in the workspace");
        let attrs = std::fs::read_to_string(ws.join(".gitattributes")).unwrap_or_default();
        assert!(attrs.lines().any(|l| l.trim() == "* -text"), "CHECKOUT_MUST_KEEP_COMMITTED_BYTES: .gitattributes must hold `* -text`");
        for f in ["docs/CAMERAS.md", "crates/unievent-c/include/event_vision_sdk.h", "crates/unievent-evt/src/evt3.rs", "xtask/src/main.rs"] {
            let b = std::fs::read(ws.join(f)).unwrap();
            assert!(!b.windows(2).any(|w| w == b"\r\n"), "CHECKOUT_MUST_KEEP_COMMITTED_BYTES: {f} was checked out with CRLF line endings");
        }
    }

    #[test]
    fn today_a_wrong_location_keeps_what_the_test_said() {
        let out = "running 1 test\ntest t::a ... FAILED\n\nfailures:\n\n---- t::a stdout ----\n\nthread 't::a' (7) panicked at tests/t.rs:9:5:\nsource=cut.mp4\nlane_lost=3\nnote: run with `RUST_BACKTRACE=1`\n\n\nfailures:\n    t::a\n\ntest result: FAILED. 0 passed; 1 failed\n";
        let why = super::wrong_location(out, "t::a", "tests/t.rs", (12, 5));
        assert!(why.starts_with("WRONG LOCATION: panicked at tests/t.rs:9:5, expected the assertion at tests/t.rs:12:5"), "{why}");
        assert!(why.contains("source=cut.mp4") && why.contains("lane_lost=3") && !why.contains('\n'), "WRONG_LOCATION_MUST_KEEP_THE_PANIC_MESSAGE: {why}");
    }

    #[test]
    fn today_speed_not_run_is_its_own_state_not_a_pass() {
        let (row, why) = speed_row(Ok(perf::Speed::NotRun("other CPU".into())));
        assert!(row.is_none() && why.as_deref() == Some("other CPU"), "SPEED_NOT_RUN_MUST_NOT_PASS");
        assert!(matches!(speed_row(Ok(perf::Speed::Judged("ok".into()))), (Some(Ok(_)), None)));
        assert!(matches!(speed_row(Err("slow".into())), (Some(Err(_)), None)));
    }

    #[test]
    fn today_registered_external_ignored_tests_must_execute() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let scratch = std::env::temp_dir().join(format!("event-vision-sdk-external-ignored-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&scratch).unwrap();
        let source = scratch.join("sentinel.rs");
        let exe = scratch.join(format!("sentinel{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(&source, r#"
#[test]
#[ignore = "explicit registry must execute this test"]
fn registered_ignored() { std::fs::write("executed.marker", b"ran").unwrap(); }
#[test]
fn registered_ignored_extra() { panic!("exact selection must exclude this test"); }
"#).unwrap();
        let compiled = Command::new("rustc").args(["--test", "--edition=2021"]).arg(&source).arg("-o").arg(&exe).output().unwrap();
        assert!(compiled.status.success(), "fixture build failed: {}", String::from_utf8_lossy(&compiled.stderr));
        let name = "registered_ignored";
        let (code, out) = run_test(&exe, &registered_external_test_args(name), &scratch, &scratch.join("run.log"), &scratch).unwrap();
        let passed = run_results(code, &out, &[name]).ok().and_then(|r| r.get(name).copied());
        assert!(passed == Some(true) && std::fs::read(scratch.join("executed.marker")).ok().as_deref() == Some(b"ran")
            && out.contains("1 passed; 0 failed; 0 ignored;"), "REGISTERED_EXTERNAL_IGNORED_TEST_MUST_EXECUTE: {out}");
    }

    #[test]
    fn today_gate_python_comes_first_on_test_path() {
        let rest = std::env::join_paths(["/usr/bin", "/bin"]).unwrap();
        let joined = path_first(Path::new("/gate/bin"), Some(rest)).unwrap();
        let entries: Vec<PathBuf> = std::env::split_paths(&joined).collect();
        assert_eq!(entries, [PathBuf::from("/gate/bin"), "/usr/bin".into(), "/bin".into()], "GATE_PYTHON_FIRST_ON_TEST_PATH");
    }

    #[test]
    fn today_i10_real_policy_rejects_undeclared_stale_and_count_changing_reads() {
        let meta = MetadataCommand::new().exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        let mut actual = scan_sources(ws, &meta).unwrap();
        if let Err(e) = env_reads(&Ok(actual.clone()), &meta) {
            panic!("workspace's declared environment inventory refused:\n{e}");
        }
        actual.hits.push(("src/hidden.rs".into(), 1, read("env::var", "HIDDEN_COUNT_SWITCH")));
        assert!(env_reads(&Ok(actual), &meta).is_err(), "real gate entry accepted hidden count switch");
        let allow = [("TEST_FIXTURE", &["tests/fixture.rs"][..], NO_COUNT_EFFECT, "test")];
        let reads = || Ok(Scan { files: 1, hits: vec![("tests/fixture.rs".into(), 1, read("env::var", "TEST_FIXTURE"))] });
        assert!(env_reads_with_allow(&reads(), &meta, &allow).is_ok(), "valid declared fixture read refused");
        assert!(env_reads_with_allow(&reads(), &meta, &[]).is_err(), "real I10 policy accepted undeclared read");
        let empty = Ok(Scan { files: 1, hits: vec![] });
        assert!(env_reads_with_allow(&empty, &meta, &allow).is_err(), "real I10 policy accepted stale declaration");
        let changes = [("TEST_FIXTURE", &["tests/fixture.rs"][..], "changes counts", "test")];
        assert!(env_reads_with_allow(&reads(), &meta, &changes).is_err(), "real I10 policy accepted count-changing declaration");
    }

    #[cfg(unix)]
    #[test]
    fn today_gate_kills_a_test_at_its_deadline() {
        let log = std::env::temp_dir().join(format!("event-vision-sdk-deadline-{}.log", std::process::id()));
        let mut c = Command::new("sh");
        c.args(["-c", "exec sleep 3600"]);
        let checks = std::cell::Cell::new(0u32);
        let result = run_with_deadline_check(c, &log, std::time::Duration::from_millis(20), |_| {
            let n = checks.get();
            checks.set(n + 1);
            std::time::Duration::from_millis(20 + u64::from(n) * 1000)
        }).unwrap();
        assert_eq!(checks.get(), 1, "GATE_MUST_KILL_AT_THE_FIRST_EXPIRED_OBSERVATION");
        let _ = std::fs::remove_file(&log);
        assert_eq!(result.0, None, "hung test was not terminated");
        assert!(result.1.contains("TIMEOUT"), "deadline missing from diagnostic");
    }


    #[test]
    fn today_explicit_fixture_root_requires_every_file() {
        let meta = MetadataCommand::new().exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        let manifest: Fixtures = read_toml(&ws.join("fixtures.toml"));
        let missing = ws.join("target/definitely-missing-comparison-fixtures");
        assert!(fixtures(ws, &manifest, Some(&missing)).is_err(), "EXPLICIT_FIXTURE_ROOT_MUST_FAIL");
    }

    #[test]
    fn today_required_fixtures_are_tracked_not_git_ignored() {
        let ignored = |rules: &str, path: &str| {
            let mut out = false;
            for rule in rules.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
                let (keep, pattern) = rule.strip_prefix('!').map_or((false, rule), |p| (true, p));
                let pattern = pattern.trim_start_matches('/');
                let hit = match (pattern.strip_suffix('/'), pattern.strip_prefix('*')) {
                    (Some(dir), _) => path.split('/').rev().skip(1).any(|c| c == dir) || path.starts_with(&format!("{dir}/")),
                    (None, Some(ext)) if !ext.contains('/') => path.ends_with(ext),
                    _ => path == pattern,
                };
                if hit { out = !keep; }
            }
            out
        };
        assert!(ignored("*.raw\n", "a/b.raw") && !ignored("*.raw\n!a/b.raw\n", "a/b.raw") && ignored("target/\n", "x/target/y"), "GITIGNORE_MODEL");
        let source = include_str!("../../fixtures.toml");
        let doc: toml::Value = toml::from_str(source).unwrap();
        let rules = include_str!("../../.gitignore");
        let ignored_required: Vec<&str> = doc["required"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).filter(|f| ignored(rules, f)).collect();
        assert!(ignored_required.is_empty(), "REQUIRED_FIXTURES_MUST_BE_TRACKED: .gitignore drops {ignored_required:?} from a git checkout");
        let required: Vec<&str> = doc["required"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        for f in ["crates/unievent-raw/fixtures/fault_detect_evt3_control.raw", "crates/unievent-raw/fixtures/fault_detect_evt3_duplicate_chunk.raw"] {
            assert!(required.contains(&f), "INCLUDED_FIXTURES_MUST_BE_REQUIRED: {f}");
        }
    }

    #[test]
    fn today_fixture_manifest_is_unique_and_has_no_default_root() {
        let source = include_str!("../../fixtures.toml");
        let doc: toml::Value = toml::from_str(source).unwrap();
        assert!(doc["external"].get("root").is_none(), "FIXTURE_ROOT_MUST_BE_EXPLICIT");
        let required = doc["required"].as_array().unwrap();
        let unique: BTreeSet<_> = required.iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(required.len(), unique.len(), "FIXTURE_LIST_MUST_BE_UNIQUE");
    }

    #[test]
    fn today_unlicensed_workspace_packages_are_audited() {
        let mut meta = MetadataCommand::new().exec().unwrap();
        let id = meta.workspace_members[0].clone();
        let p = meta.packages.iter_mut().find(|p| p.id == id).unwrap();
        p.license = None;
        p.publish = Some(vec![]);
        let name = p.name.to_string();
        let report = licences(&meta).unwrap();
        assert!(report.contains(&name) && report.contains("no redistribution grant"), "UNLICENSED_WORKSPACE_PACKAGE_MUST_BE_REPORTED: {report}");
        let p = meta.packages.iter_mut().find(|p| p.id == id).unwrap();
        p.publish = None;
        assert!(licences(&meta).is_err(), "PUBLISHABLE_WORKSPACE_REQUIRES_LICENCE");
    }

    #[test]
    fn today_gate_finds_built_binaries_where_cargo_put_them() {
        let source = include_str!("main.rs").split("#[cfg(test)]\nmod tests").next().unwrap();
        assert!(!source.contains("ws.join(\"target/debug"), "GATE_BINARIES_FOLLOW_CARGO_TARGET_DIR");
        assert!(!include_str!("examples.rs").contains(".arg(ws.join(\"target\"))"), "GATE_EXAMPLES_FOLLOW_CARGO_TARGET_DIR");
    }

    #[test]
    fn today_gate_target_dir_reads_cargo_target_dir() {
        let ws = Path::new("/w");
        assert_eq!(target_dir_from(ws, None), PathBuf::from("/w/target"));
        assert_eq!(target_dir_from(ws, Some("".into())), PathBuf::from("/w/target"));
        assert_eq!(target_dir_from(ws, Some("/elsewhere/t".into())), PathBuf::from("/elsewhere/t"), "GATE_READS_CARGO_TARGET_DIR");
        assert_eq!(target_dir_from(ws, Some("out".into())), PathBuf::from("/w/out"));
    }

    #[test]
    fn today_gate_builds_a_wheel_runs_pytest_and_checks_session_slot() {
        let source = include_str!("main.rs").split("#[cfg(test)]\nmod tests").next().unwrap();
        assert!(source.contains("python_wheel_tests(&ws"), "GATE_MUST_RUN_WHEEL_PYTEST");
        assert!(source.contains("unievent-session") && source.contains("slot_miri"), "GATE_MUST_CHECK_SESSION_SLOT");
    }

    #[test]
    fn today_host_ci_workflow_exists_and_genx_tests_are_separate() {
        let meta = MetadataCommand::new().exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        let workflow = std::fs::read_to_string(ws.join(".github/workflows/host-gate.yml")).unwrap_or_default();
        assert!(workflow.contains("cargo xtask ci --host-only --quick"), "HOST_GATE_CI_REQUIRED");
        let lib = std::fs::read_to_string(ws.join("crates/unievent-backend-genx320/src/lib.rs")).unwrap();
        assert!(!lib.contains("#[test]"), "GENX_LIBRARY_TESTS_MUST_BE_SEPARATE");
    }

    fn host_ci_runs_tests(host: &str) -> bool {
        host.lines().any(|line| line.trim() == "run: cargo test --workspace --locked")
    }

    #[test]
    fn today_host_ci_builds_and_tests_all_native_platforms() {
        let workflow = include_str!("../../.github/workflows/host-gate.yml").replace("\r\n", "\n");
        // Exercise the same guard after both Unix and Windows checkout line endings.
        for workflow in [workflow.clone(), workflow.replace('\n', "\r\n")] {
            let host = workflow.split("  msrv:").next().unwrap();
            for platform in ["ubuntu-latest", "windows-latest", "macos-latest"] {
                assert!(host.contains(platform), "HOST_CI_PLATFORM_REQUIRED: {platform}");
            }
            assert!(host.contains("runs-on: ${{ matrix.os }}"), "HOST_CI_MUST_USE_PLATFORM_MATRIX");
            assert!(host.contains("cargo build --workspace --all-targets --locked"), "HOST_CI_BUILD_REQUIRED");
            assert!(host_ci_runs_tests(host), "HOST_CI_TESTS_REQUIRED: CRLF={}", host.contains('\r'));
            assert!(host.contains("EVENT_VISION_SDK_OPENEB_REF: ${{ github.workspace }}/target/no-external-fixtures"), "HOST_CI_FIXTURES_MUST_BE_EXPLICIT");
        }
    }

    #[test]
    fn today_host_ci_runs_the_declared_msrv() {
        let manifest: toml::Value = toml::from_str(include_str!("../../Cargo.toml")).unwrap();
        let declared = manifest["workspace"]["package"]["rust-version"].as_str().unwrap();
        let workflow = include_str!("../../.github/workflows/host-gate.yml");
        let msrv = workflow.split("  msrv:").nth(1).unwrap_or_default();
        assert!(msrv.contains(&format!("dtolnay/rust-toolchain@{declared}")), "CI_MSRV_MUST_MATCH_DECLARATION");
        assert!(msrv.contains("cargo check --workspace --all-targets --locked"), "CI_MSRV_CHECK_REQUIRED");
        assert!(msrv.contains("cargo test --workspace --locked --no-run"), "CI_MSRV_TEST_BUILD_REQUIRED");
    }

    #[test]
    fn today_gate_runs_checks_with_the_declared_toolchain() {
        let source = include_str!("main.rs").split("#[cfg(test)]\nmod tests").next().unwrap();
        assert!(source.contains(concat!("declared_toolchain_", "build(&ws, host_only)")), "GATE_MSRV_EXECUTION_REQUIRED");
        let meta = MetadataCommand::new().exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        let declared = workspace_msrv(ws).unwrap();
        assert!(msrv_build_commands(ws, &declared, true).is_none(), "HOST_ONLY_MSRV_EXECUTION_MUST_BE_EXPLICITLY_SKIPPED");
        let commands = msrv_build_commands(ws, &declared, false);
        assert!(commands.is_some(), "FULL_GATE_MSRV_MUST_RUN");
        for (command, args) in commands.unwrap().into_iter().zip([
            vec!["run", &declared, "cargo", "check", "--workspace", "--all-targets", "--locked"],
            vec!["run", &declared, "cargo", "test", "--workspace", "--locked", "--no-run"],
        ]) {
            assert_eq!(command.get_program(), "rustup", "GATE_MSRV_MUST_SELECT_TOOLCHAIN");
            assert_eq!(command.get_args().collect::<Vec<_>>(), args, "GATE_MSRV_COMMAND_MUST_MATCH_DECLARATION");
        }
    }

    #[test]
    fn today_t0_gate_covers_riscv_without_default_features() {
        assert!(T0_TARGETS.contains(&"riscv32imac-unknown-none-elf"), "T0_RISCV_GATE_REQUIRED");
    }

    #[test]
    fn today_fixture_required_list_has_no_duplicates() {
        let manifest: Fixtures = toml::from_str(include_str!("../../fixtures.toml")).unwrap();
        let unique: BTreeSet<_> = manifest.required.iter().collect();
        assert_eq!(manifest.required.len(), unique.len(), "REQUIRED_FIXTURES_DEDUPLICATED");
    }

    #[test]
    fn today_session_slot_is_in_miri_commands() {
        let source = include_str!("main.rs").split("#[cfg(test)]\nmod tests").next().unwrap();
        assert!(source.contains("unievent-session") && source.contains("slot_miri"), "SESSION_SLOT_MIRI_REQUIRED");
        let cases = miri_cases();
        assert!(cases.iter().any(|(_, args)| args.contains(&"unievent-session") && args.contains(&"slot_miri::")), "SLOT_MIRI_COMMAND_MISSING");
    }

    #[test]
    fn today_evt2_decode_is_in_miri_commands() {
        let cases = miri_cases();
        assert!(cases.iter().any(|(_, args)| args.contains(&"unievent-evt") && args.iter().any(|a| a.contains("evt2::") && a.contains("plain_loop"))), "EVT2_DECODE_MIRI_COMMAND_MISSING");
    }

    #[test]
    fn today_evt3_lent_runs_are_in_miri_commands() {
        let cases = miri_cases();
        assert!(cases.iter().any(|(_, args)| args.contains(&"unievent-evt") && args.contains(&"evt3_runs")), "EVT3_RUN_MIRI_COMMAND_MISSING");
    }

    #[test]
    fn today_each_mutation_outcome_names_its_plant_id() {
        let mut reg: Mutations = toml::from_str(r#"mutation = [
            { test = "a::same", old = "x", new = "y", at = "A" },
            { test = "a::same", old = "x", new = "z", at = "A", isa = "avx512" },
        ]"#).unwrap();
        number(&mut reg.mutation);
        let (one, two) = (&reg.mutation[0], &reg.mutation[1]);
        assert!(outcome(one, &Ok(())) == "caught #1 a::same at \"A\"" && outcome(two, &Ok(())) == "caught #2 a::same at \"A\"", "PLANT_OUTCOME_MUST_NAME_ITS_ID");
        assert!(outcome(two, &Err("MISSED: the test passed".into())).starts_with("#2 a::same "), "MISSED_PLANT_MUST_NAME_ITS_ID");
        assert!(isa_summary(&reg.mutation[1..]).contains("#2 a::same needs avx512"), "NOT_RUN_PLANT_MUST_NAME_ITS_ID");
    }

    #[test]
    fn today_isa_bound_plants_are_not_run_on_hosts_without_the_isa() {
        let reg: Mutations = toml::from_str(r#"mutation = [
            { test = "a::wide512", old = "x", new = "y", at = "A", isa = "avx512" },
            { test = "a::wide", old = "x", new = "y", at = "B", isa = "avx2" },
            { test = "a::plain", old = "x", new = "y", at = "C" },
        ]"#).unwrap();
        let mut runnable = reg.mutation;
        let not_run = isa_not_run(&mut runnable, |isa| Ok(isa == "avx2")).unwrap();
        let names = |m: &[Mutation]| m.iter().map(|m| m.test.clone()).collect::<Vec<_>>();
        assert_eq!((names(&not_run), names(&runnable)), (vec!["a::wide512".to_string()], vec!["a::wide".to_string(), "a::plain".to_string()]), "ISA_PLANT_MUST_BE_NOT_RUN_WITHOUT_ITS_ISA");
        let summary = isa_summary(&not_run);
        assert!(summary.contains("NOT RUN: 1 ISA-bound plants") && summary.contains("a::wide512 needs avx512") && !summary.contains("MISSED"), "ISA_NOT_RUN_MUST_BE_ITS_OWN_STATE");
        assert!(host_has_isa("avx3").is_err(), "ISA_NAMES_MUST_BE_KNOWN");
        let real: Mutations = toml::from_str(include_str!("../../crates/unievent-conformance/MUTATIONS.toml")).unwrap();
        for m in &real.mutation {
            let need = if m.old.contains("m512") { Some(&["avx512"][..]) } else if m.old.contains("m256") { Some(&["avx2", "avx512"][..]) } else { None };
            assert!(need.is_none_or(|n| m.isa.as_deref().is_some_and(|i| n.contains(&i))), "ISA_PLANT_MUST_NAME_ITS_ISA: {}", m.test);
        }
    }

    #[test]
    fn today_cuda_bound_plants_are_not_run_on_hosts_without_a_cuda_device() {
        let reg: Mutations = toml::from_str(r#"mutation = [
            { test = "a::gpu", old = "x", new = "y", at = "A", device = "cuda" },
            { test = "a::plain", old = "x", new = "y", at = "B" },
        ]"#).unwrap();
        let mut runnable = reg.mutation;
        let not_run = device_not_run(&mut runnable, |_| Ok(false)).unwrap();
        let names = |m: &[Mutation]| m.iter().map(|m| m.test.clone()).collect::<Vec<_>>();
        assert_eq!((names(&not_run), names(&runnable)), (vec!["a::gpu".to_string()], vec!["a::plain".to_string()]), "CUDA_PLANT_MUST_BE_NOT_RUN_WITHOUT_A_DEVICE");
        let summary = device_summary(&not_run);
        assert!(summary.contains("NOT RUN: 1 CUDA-bound plants") && summary.contains("a::gpu needs cuda") && !summary.contains("MISSED"), "CUDA_NOT_RUN_MUST_BE_ITS_OWN_STATE");
        assert!(host_has_device("rocm").is_err(), "DEVICE_NAMES_MUST_BE_KNOWN");
        let mut prepared = toml::from_str::<Mutations>(r#"mutation = [{ test = "a::gpu", old = "x", new = "y", at = "A", device = "cuda" }, { test = "a::plain", old = "x", new = "y", at = "B" }]"#).unwrap().mutation;
        let (failed, why) = torch_not_run(&mut prepared, || Err("pip: no matching distribution found for torch>=2.4".into()), || panic!());
        assert_eq!((names(&failed), names(&prepared)), (vec!["a::gpu".to_string()], vec!["a::plain".to_string()]), "A_FAILED_TORCH_INSTALL_MUST_MAKE_THE_CUDA_PLANTS_NOT_RUN");
        let said = torch_summary(&failed, why.as_deref());
        assert!(said.contains("NOT RUN: 1 torch plants") && said.contains("no matching distribution") && said.contains("a::gpu needs cuda"), "A_FAILED_TORCH_INSTALL_MUST_SAY_WHY: {said}");
        let (none, _) = torch_not_run(&mut prepared, || panic!("NO_TORCH_INSTALL_WITHOUT_CUDA_PLANTS"), || panic!());
        assert!(none.is_empty() && prepared.len() == 1);
        let real: Mutations = toml::from_str(include_str!("../../crates/unievent-conformance/MUTATIONS.toml")).unwrap();
        let torch: Vec<&Mutation> = real.mutation.iter().filter(|m| m.file.as_deref().is_some_and(|f| f.ends_with("_ops_torch.py"))).collect();
        assert!(torch.len() >= 4 && torch.iter().all(|m| m.device.as_deref() == Some("cuda") || m.requires.as_deref() == Some("torch")), "TORCH_OPS_PLANTS_MUST_BE_CUDA_BOUND_OR_NEED_TORCH: {}", torch.len());
    }

    #[test]
    fn today_torch_requiring_plants_run_without_cuda_and_are_not_run_without_torch() {
        let parse = || toml::from_str::<Mutations>(r#"mutation = [
            { test = "a::gpu", old = "x", new = "y", at = "A", device = "cuda" },
            { test = "a::cpu", old = "x", new = "y", at = "B", requires = "torch" },
            { test = "a::plain", old = "x", new = "y", at = "C" },
        ]"#).unwrap().mutation;
        let names = |m: &[Mutation]| m.iter().map(|m| m.test.clone()).collect::<Vec<_>>();
        let mut reg = parse();
        let (not_run, why) = torch_not_run(&mut reg, || Ok(()), || Err("CUDA preflight: exit 3".into()));
        assert_eq!((names(&not_run), names(&reg)), (vec!["a::gpu".to_string()], vec!["a::cpu".to_string(), "a::plain".to_string()]), "A_TORCH_PLANT_MUST_RUN_WITHOUT_CUDA");
        assert!(torch_summary(&not_run, why.as_deref()).contains("a::gpu needs cuda"));
        let mut reg = parse();
        let (not_run, why) = torch_not_run(&mut reg, || Err("pip: no matching distribution found for torch>=2.4".into()), || panic!("NO_CUDA_PREFLIGHT_WITHOUT_TORCH"));
        assert_eq!((names(&not_run), names(&reg)), (vec!["a::gpu".to_string(), "a::cpu".to_string()], vec!["a::plain".to_string()]), "A_FAILED_TORCH_INSTALL_MUST_MAKE_THE_TORCH_PLANTS_NOT_RUN");
        let said = torch_summary(&not_run, why.as_deref());
        assert!(said.contains("NOT RUN: 2 torch plants") && said.contains("a::cpu needs torch") && said.contains("no matching distribution"), "TORCH_NOT_RUN_MUST_NAME_EACH_PLANT: {said}");
        let mut plain = parse().into_iter().filter(|m| m.device.is_none() && m.requires.is_none()).collect::<Vec<_>>();
        let (none, _) = torch_not_run(&mut plain, || panic!("NO_TORCH_INSTALL_WITHOUT_TORCH_PLANTS"), || panic!());
        assert!(none.is_empty() && plain.len() == 1);
        assert!(toml::from_str::<Mutations>(r#"mutation = [{ test = "a::x", old = "x", new = "y", at = "A", requires = "jax" }]"#).map_or(true, |r| known_requires(&r.mutation).is_err()), "REQUIRES_NAMES_MUST_BE_KNOWN");
        let real: Mutations = toml::from_str(include_str!("../../crates/unievent-conformance/MUTATIONS.toml")).unwrap();
        assert!(real.mutation.iter().any(|m| m.requires.as_deref() == Some("torch") && m.python_test.as_deref().is_some_and(|t| t.starts_with("tests/test_arrow_promises.py::"))), "THE_ARROW_CONSUMER_PLANT_MUST_BE_REGISTERED");
    }

    #[test]
    fn today_genx_unit_test_is_outside_library_file() {
        let meta = MetadataCommand::new().exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        let lib = std::fs::read_to_string(ws.join("crates/unievent-backend-genx320/src/lib.rs")).unwrap();
        assert!(!lib.contains("#[test]"), "GENX_UNIT_TEST_MOVED");
    }

    #[test]
    fn today_fixture_omission_is_explicit_and_required_files_still_fail() {
        let meta = MetadataCommand::new().exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        let mut manifest: Fixtures = read_toml(&ws.join("fixtures.toml"));
        assert!(fixtures(ws, &manifest, None).unwrap().contains("comparison tests NOT RUN"), "COMPARISONS_MUST_BE_REPORTED_NOT_RUN");
        manifest.required.push("missing-fixture-that-must-fail".into());
        assert!(fixtures(ws, &manifest, None).is_err(), "REPOSITORY_FIXTURES_ALWAYS_REQUIRED");
    }

    #[test]
    fn today_declared_msrv_covers_locked_dependencies() {
        let meta = MetadataCommand::new().features(CargoOpt::AllFeatures).exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        assert!(declared_msrv(ws, &meta).is_ok(), "DECLARED_MSRV_BELOW_LOCKED_DEPENDENCIES: {:?}", declared_msrv(ws, &meta));
    }

    #[test]
    fn today_examples_exhaustive_cause_registry() {
        let meta = MetadataCommand::new().exec().unwrap();
        let logs = examples::unique_log_root().unwrap();
        let result = examples::selected_in(meta.workspace_root.as_std_path(), None, Some("cause_codes_1"), &logs);
        if let Err(error) = &result {
            // Infrastructure errors are not successful mutation catches: they panic at this separate assertion.
            let output = std::fs::read_to_string(logs.join("cause_codes_1/output.log")).unwrap_or_default();
            assert!(error.contains("cause_codes_1: exit Some(101)")
                && output.contains("unknown cause VerifiedEmptyTail")
                && output.contains("update the example's known-cause list"),
                "unexpected examples failure: {error}; output: {output}");
        }
        assert!(result.is_ok(), "EXAMPLES_EXHAUSTIVE_CAUSE_MUST_BUILD: {result:?}");
    }

    #[test]
    fn today_examples_deterministic_book_stdout() {
        let meta = MetadataCommand::new().exec().unwrap();
        let result = examples::selected(meta.workspace_root.as_std_path(), None, Some("events_aos_1"));
        if let Err(error) = &result {
            assert!(error.contains("events_aos_1: book transcript mismatch"), "unexpected examples failure: {error}");
        }
        assert!(result.is_ok(), "EXAMPLES_DETERMINISTIC_STDOUT_MUST_MATCH_BOOK: {result:?}");
    }

    #[test]
    fn today_examples_session_sequence_accounting_matches_book() {
        let meta = MetadataCommand::new().exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        let logs = examples::unique_log_root().unwrap();
        let result = examples::selected_in(ws, None, Some("rust_api_12"), &logs);
        if let Err(error) = &result {
            assert!(error.contains("rust_api_12: book transcript mismatch"), "unexpected examples failure: {error}");
        }
        assert!(result.is_ok(), "EXAMPLES_SESSION_SEQUENCE_ACCOUNTING_MUST_MATCH_BOOK: {result:?}");
        let output = std::fs::read_to_string(logs.join("rust_api_12/output.log")).unwrap();
        assert!(output.starts_with("view: 56 sequence positions, 400 decoded events, 0 lost, then Ended(SourceEnded)\n"), "SESSION_ACCOUNTING_MUST_INCLUDE_EVERY_POSITION: {output}");
    }

    #[test]
    #[ignore = "builds and installs the wheel; run as an explicitly memcapped gate pilot"]
    fn gate_python_wheel_pilot() {
        let meta = MetadataCommand::new().exec().unwrap();
        let ws = meta.workspace_root.as_std_path();
        let root = std::env::var_os("EVENT_VISION_SDK_GATE_PILOT_DATA_ROOT").map(PathBuf::from);
        assert!(python_wheel_tests(ws, root.as_deref()).is_ok(), "WHEEL_PYTEST_PILOT_FAILED");
    }

    #[test]
    #[ignore = "executes declared MSRV builds; full gate or explicitly memcapped pilot"]
    fn gate_declared_msrv_pilot() {
        let meta = MetadataCommand::new().exec().unwrap();
        let result = declared_toolchain_build(meta.workspace_root.as_std_path(), false);
        println!("{result:?}");
        assert!(result.is_ok(), "DECLARED_MSRV_PILOT_FAILED");
    }

    #[test]
    #[ignore = "runs actual Miri; full gate or explicitly memcapped pilot"]
    fn gate_miri_slot_pilot() {
        let meta = MetadataCommand::new().exec().unwrap();
        assert!(miri_soa_sink(meta.workspace_root.as_std_path()).is_ok(), "MIRI_PILOT_FAILED");
    }

    #[test]
    fn today_python_mutations_require_the_registered_assertion() {
        let src = "def test_x():\n    assert value == 2, 'unique marker'\n";
        assert_eq!(registered_python(src, "unique marker").unwrap(), 2);
        let output = "tests/test_x.py:2: AssertionError\nFAILED tests/test_x.py::test_x - AssertionError\n1 failed";
        assert!(python_assertion_failed(Some(1), output, "tests/test_x.py::test_x", 2), "PYTHON_ASSERTION_NOT_CAUGHT");
        assert!(!python_assertion_failed(Some(1), output, "tests/test_x.py::test_x", 3));
        assert!(!python_assertion_failed(Some(2), output, "tests/test_x.py::test_x", 2));
        assert!(!python_assertion_failed(Some(1), "tests/test_x.py:2: RuntimeError\nFAILED tests/test_x.py::test_x\n1 failed", "tests/test_x.py::test_x", 2));
    }

    #[test]
    fn today_no_root_mutations_report_only_fixture_dependent_plants() {
        assert!(comparison_mutation_test("speed1::today_s1_real_files_sinks_equal_generic_path"), "COMPARISON_MUTATION_MUST_BE_NAMED");
        assert!(!comparison_mutation_test("inv_i11::today_i11_copies_declared_and_exercised"));
    }

    #[test]
    #[ignore = "runs selected real gate mutations; caller supplies EVENT_VISION_SDK_GATE_MUTATION_FILTER"]
    fn gate_mutation_pilot() {
        let meta = MetadataCommand::new().exec().unwrap();
        let root = std::env::var_os("EVENT_VISION_SDK_GATE_PILOT_DATA_ROOT").map(PathBuf::from);
        let filter = std::env::var("EVENT_VISION_SDK_GATE_MUTATION_FILTER").expect("explicit filter required");
        let result = mutations_selected(meta.workspace_root.as_std_path(), root.as_deref(), Some(&filter));
        println!("{result:?}");
        assert!(result.is_ok(), "SELECTED_GATE_MUTATIONS_FAILED");
    }

    #[test]
    fn spdx() {
        for ok in ["MIT", "MIT OR Apache-2.0", "MIT/Apache-2.0", "(MIT OR Apache-2.0) AND Unicode-3.0", "Apache-2.0 WITH LLVM-exception", "Unlicense OR MIT"] {
            assert!(spdx_ok(ok), "{ok}");
        }
        for bad in ["GPL-3.0-only", "MIT AND GPL-2.0", "(MIT OR Apache-2.0", "MIT OR", "MIT OR OR", "LGPL-2.1-or-later OR GPL-3.0-only", ""] {
            assert!(!spdx_ok(bad), "{bad}");
        }
        // Malformed or unlisted exceptions fail, even in a branch the expression would not need.
        for bad in [
            "MIT WITH",
            "MIT WITH AND",
            "MIT WITH OR Apache-2.0",
            "Apache-2.0 WITH Classpath-exception-2.0",
            "MIT OR GPL-2.0 WITH Bogus-exception",
            "Apache-2.0 WITH LLVM-exception WITH LLVM-exception",
            "WITH LLVM-exception",
            "(MIT) WITH LLVM-exception",
            "MIT Apache-2.0",
            "()",
        ] {
            assert!(!spdx_ok(bad), "{bad}");
        }
    }

    fn hits(src: &str) -> Vec<(usize, Hit)> {
        scan(&lex(src))
    }
    fn read(f: &str, v: &str) -> Hit {
        Hit::Read(f.into(), v.into())
    }

    #[test]
    fn env_scan() {
        // Split lines, macros, whole-module reads, raw identifiers.
        let src = "let a = std::env::var(\n    \"A\"\n);\nlet b = env!(\"B\");\nlet c = option_env!(\"CARGO_PKG_NAME\");\nfor _ in std::env::vars() {}\nlet d = env::r#var_os(name);";
        assert_eq!(
            hits(src),
            [(1, read("env::var", "A")), (4, read("env!", "B")), (5, read("option_env!", "CARGO_PKG_NAME")), (6, read("env::vars", "<every variable>")), (7, read("env::var_os", "<non-literal>"))]
        );
        // Imports from env, or renaming it, are hits; a plain module import is not.
        assert_eq!(hits("use std::env::var as v;\nuse std::{env as e, fs};\nuse std::env;\nuse std::{env, io};"), [
            (1, Hit::Import("use std::env::var as v".into())),
            (2, Hit::Import("use std::{env as e,fs}".into())),
        ]);
        // Comments, strings, raw strings and character literals hide nothing and invent nothing.
        let quiet = "// env::var(\"X\")\n/* /* env::var(\"X\") */ env!(\"X\") */\nlet s = \"std::env::var(\\\"X\\\")\";\nlet r = r#\"env::var(\"X\")\"#;\nlet q = '\"'; let l: &'static str = \"\";";
        assert_eq!(hits(quiet), []);
        assert_eq!(hits("let q = '\"'; let x = std::env::var(\"Q\");"), [(1, read("env::var", "Q"))]);
        assert_eq!(hits("extern \"C\" { fn dlopen(f: *const u8, m: i32) -> *mut u8; }"), [(1, Hit::Load("dlopen".into()))]);
        // A macro renamed on import, and `env` renamed.
        assert_eq!(hits("use std::option_env as setting;\nlet d = setting!(\"DROP_EVENTS\");\nuse std::env as e;"), [
            (1, Hit::Import("use std::option_env as setting".into())),
            (3, Hit::Import("use std::env as e".into())),
        ]);
    }

    #[test]
    fn cargo_vars_exact() {
        let bins = ["event-vision-sdk".to_string()];
        assert!(cargo_var("CARGO_PKG_NAME", &bins) && cargo_var("CARGO_BIN_EXE_event-vision-sdk", &bins));
        assert!(!cargo_var("CARGO_PKG_DROP_EVENTS", &bins));
        assert!(!cargo_var("CARGO_BIN_EXE_other", &bins));
    }

    #[test]
    fn mutation_source_accepts_crlf_anchors() {
        let path = std::env::temp_dir().join(format!("event_vision_sdk_mutation_crlf_{}", std::process::id()));
        let raw = "fn model() -> bool {\r\n    true\r\n}\r\n";
        std::fs::write(&path, raw).unwrap();
        let src = mutation_source(&path).unwrap();
        assert_eq!(src.matches("    true\n}").count(), 1);
        assert!(!in_test_body(&src, src.find("true").unwrap(), 4));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn mutation_scope_and_assertion() {
        let entry = |package: &str| Mutation { package: Some(package.into()), python_test: None, test_file: None, test: "regressions::today_same_name".into(), file: None, old: String::new(), new: String::new(), at: String::new(), isa: None, device: None, requires: None, id: 0 };
        assert_ne!(mutation_key(&entry("unievent-raw")), mutation_key(&entry("unievent-aedat")), "packages with the same target/test must remain independent");
        let test = Path::new("crates/unievent-conformance/tests/source_harness.rs");
        assert!(oracle_path(test, test));
        assert!(oracle_path(Path::new("crates/unievent-backend-synthetic/src/truth.rs"), test));
        assert!(oracle_path(Path::new("crates/unievent-backend-genx320/src/fake.rs"), test));
        assert!(!oracle_path(Path::new("crates/unievent-capture/src/lib.rs"), test));
        let src = "fn model() -> bool {\n    true\n}\n\n#[track_caller]\nfn assert_setup(x: Option<u8>) -> u8 {\n    x.unwrap()\n}\n\n#[test]\n#[ignore = \"{\"]\nfn plant_x() {\n    assert_setup(None); assert!(model()); // guard\n    /* assert!(a) */ let _ = \"assert!(b)\"; debug_assert_eq!(1, 1);\n}\n";
        // Only assertion macros count: not a helper named like one, a comment or a string.
        assert_eq!(asserts(&lex(src)), [(13, 25), (14, 44)]);
        assert_eq!(registered(src, "// guard"), Ok((13, 25)));
        // A defect in the model is planted outside the test; one in the test's own oracle is not.
        let at = |old: &str| in_test_body(src, src.find(old).unwrap(), old.len());
        assert!(!at("true") && !at("x.unwrap()") && !at("#[ignore"));
        assert!(at("assert!(model())") && at("fn plant_x() {") && at("1, 1);\n}"));
        // A test made by another attribute spelling is protected by its name.
        let src = "fn model() -> bool { true }\n#[cfg_attr(test, test)]\nfn plant_vacuous() {\n    assert!(true); // guard\n}\n";
        let at = |old: &str| in_test_body(src, src.find(old).unwrap(), old.len());
        assert!(at("assert!(true)") && !at("true }"));
    }

    #[test]
    fn obligation_registry() {
        let reg = r#"obligation = [
            { id = "cut", inv = "I1", class = "red", due = "B1", tests = ["inv_i1::today_i1_cut"], statement = "s" },
            { id = "wraps", inv = "I4", class = "green", due = "A", tests = ["inv_i4::today_i4_wraps"], statement = "s" },
            { id = "gap", inv = "I7", class = "green", due = "A", tests = ["inv_i7::today_i7_gap", "inv_i7::today_i7_silent_gap"], statement = "s" },
            { id = "epoch", inv = "I4", class = "missing interface", due = "B1", statement = "s" },
            { id = "I10-env-reads", inv = "I10", class = "xtask", due = "A", tests = ["xtask::I10 env reads"], statement = "s" },
            { id = "I10-open-build", inv = "I10", class = "xtask", due = "A", tests = ["xtask::I10 no OpenEB"], statement = "s" },
            { id = "barriers", inv = "I5", class = "not modeled", due = "B4", statement = "s" },
            { id = "contracts", inv = "I7", class = "not modeled", due = "B2", statement = "s" },
            { id = "windows", inv = "I7", class = "not modeled", due = "D", statement = "s", reason = "r" },
            { id = "kill", class = "acceptance", due = "B0", statement = "s" },
            { id = "harness", class = "acceptance", due = "B2", statement = "s" },
            { id = "spec", class = "acceptance", due = "B3a", statement = "s" },
        ]"#;
        let ok: Results = [
            ("inv_i1::today_i1_cut", None),
            ("inv_i1::today_i1_other", Some(true)),
            ("inv_i4::today_i4_wraps", Some(true)),
            ("inv_i4::today_i4_epoch", Some(true)),
            ("inv_i4::plant_i4_wrap", Some(true)),
            ("inv_i7::today_i7_gap", Some(true)),
            ("inv_i7::today_i7_silent_gap", Some(true)),
            ("xtask::I10 env reads", Some(true)),
            ("xtask::I10 no OpenEB", Some(true)),
        ]
        .map(|(n, r)| (n.to_string(), r))
        .into();
        let judged = |reg: &str, results: &Results, m: Option<&str>| {
            let m = m.map(|m| MILESTONES.iter().position(|x| *x == m).unwrap());
            judge(&toml::from_str::<Obligations>(reg).unwrap().obligation, results, m)
        };
        let r = judged(reg, &ok, None);
        assert!(r.as_ref().is_ok_and(|s| s.contains("complete: A\n") && s.contains("acceptance pending: B0\n")), "{r:?}");
        // Each planted defect fails the step with its own message.
        let epoch = |t: &str| format!("class = \"missing interface\", due = \"B1\", tests = [\"{t}\"],");
        let mut failing = ok.clone();
        failing.insert("inv_i7::today_i7_silent_gap".into(), Some(false));
        let plants: [(&str, &str, &Results, Option<&str>, &str); 17] = [
            // The registry's own entries.
            ("id = \"windows\"", "id = \"contracts\"", &ok, None, "contracts: registered twice"),
            ("due = \"B4\"", "due = \"B9\"", &ok, None, "due \"B9\" is no milestone"),
            (", reason = \"r\"", "", &ok, None, "windows: due D without a reason"),
            ("\"barriers\", inv = \"I5\",", "\"barriers\",", &ok, None, "barriers: no invariant"),
            ("due = \"B4\", statement = \"s\"", "due = \"B4\", statement = \"s\\nt\"", &ok, None, "barriers: the statement is not one line"),
            // Evidence binding.
            ("\"inv_i7::today_i7_gap\",", "\"inv_i7::today_i7_gapz\",", &ok, None, "gap: no test inv_i7::today_i7_gapz"),
            ("class = \"missing interface\", due = \"B1\",", &epoch("inv_i4::plant_i4_wrap"), &ok, None, "epoch: inv_i4::plant_i4_wrap cannot prove it"),
            ("class = \"missing interface\", due = \"B1\",", &epoch("inv_i1::today_i1_other"), &ok, None, "epoch: inv_i1::today_i1_other cannot prove it"),
            ("class = \"missing interface\", due = \"B1\",", &epoch("inv_i4::today_i4_wraps"), &ok, None, "inv_i4::today_i4_wraps: evidence for both wraps and epoch"),
            ("class = \"missing interface\", due = \"B1\",", &epoch("xtask::I10 env reads"), &ok, None, "epoch: xtask::I10 env reads cannot prove it"),
            ("tests = [\"xtask::I10 env reads\"], ", "", &ok, None, "I10-env-reads: its evidence is xtask::I10 env reads alone"),
            // Milestones: every listed test, each required entry, acceptance included.
            ("", "", &failing, None, "gap: due A, inv_i7::today_i7_silent_gap failing"),
            ("", "", &ok, Some("B1"), "cut: due B1, inv_i1::today_i1_cut ignored"),
            ("", "", &ok, Some("B1"), "epoch: due B1, no test"),
            ("", "", &ok, Some("B0"), "kill: due B0, acceptance pending, no test"),
            ("", "", &ok, Some("B7"), "barriers: due B4, no test"),
            ("", "", &ok, Some("E"), "nothing registered is due at E"),
        ];
        for (old, new, results, m, msg) in plants {
            let r = judged(&reg.replacen(old, new, 1), results, m);
            assert!(r.as_ref().is_err_and(|e| e.contains(msg)), "{msg}: {r:?}");
        }
        // Branch gates: B1, B2 and B3a hold phase A, B1 and themselves; B3 holds all before it, B0 and B2 included. With
        // the baseline met, a pending acceptance check keeps its milestone from complete.
        let reg = reg.replacen("class = \"missing interface\", due = \"B1\",", &epoch("inv_i4::today_i4_epoch"), 1);
        let mut pass = ok.clone();
        pass.insert("inv_i1::today_i1_cut".into(), Some(true));
        let r = judged(&reg, &pass, None);
        assert!(r.as_ref().is_ok_and(|s| s.contains("complete: A, B1\n") && s.contains("acceptance pending: B0, B3a\n")), "{r:?}");
        assert!(judged(&reg, &pass, Some("B1")).is_ok_and(|s| s.contains("milestone B1: 6 required, 6 met; complete")));
        let r = judged(&reg, &pass, Some("B3a")).unwrap_err();
        assert!(r.contains("baseline obligations satisfied, acceptance pending: not complete") && r.contains("spec: due B3a, acceptance pending"), "{r}");
        assert!(!r.contains("kill") && !r.contains("contracts") && !r.contains("harness"), "{r}");
        let r = judged(&reg, &pass, Some("B2")).unwrap_err();
        assert!(r.contains("contracts: due B2, no test") && !r.contains("kill") && !r.contains("spec"), "{r}");
        let r = judged(&reg, &pass, Some("B3")).unwrap_err();
        assert!(r.contains("kill: due B0") && r.contains("contracts: due B2") && r.contains("spec: due B3a"), "{r}");
    }

    #[test]
    fn test_run_records() {
        let names = ["a", "b"];
        let ok = "running 2 tests\ntest a ... ok\ntest b ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out; finished in 0.00s\n\n";
        assert_eq!(run_results(Some(0), ok, &names), Ok(BTreeMap::from([("a".into(), true), ("b".into(), true)])));
        // A failed test's captured output, here a forged record and summary, is no result.
        let failed = "running 2 tests\ntest a ... ok\ntest b ... FAILED\n\nfailures:\n\n---- b stdout ----\ntest b ... ok\ntest result: ok. 2 passed; 0 failed;\n\n\
                      failures:\n    b\n\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 3 filtered out; finished in 0.00s\n\n";
        assert_eq!(run_results(Some(101), failed, &names), Ok(BTreeMap::from([("a".into(), true), ("b".into(), false)])));
        // Each planted defect is an error, never a pass.
        for (code, out) in [
            (None, ok.to_string()),                                                              // killed after its records
            (Some(101), ok.to_string()),                                                         // an exit the records do not imply
            (Some(0), "running 2 tests\ntest a ... ok\ntest b ... ok\n".to_string()),            // cut short: no summary
            (Some(0), ok.replace("test b ... ok\n", "")),                                       // a record missing
            (Some(0), ok.replace("test a ... ok\n", "test a ... ok\ntest a ... ok\n")),           // a second record
            (Some(0), ok.replace("2 passed", "3 passed")),                                      // summary and records disagree
            (Some(0), ok.replace("test b ... ok", "test b ... ignored")),                       // not run
        ] {
            assert!(run_results(code, &out, &names).is_err(), "{code:?} {out}");
        }
    }

    #[test]
    fn link_attributes() {
        assert_eq!(hits("#[link(name = \"metavision_hal\")]\nextern \"C\" { fn f(); }"), [(1, Hit::Link("#[link(name=\"metavision_hal\")]".into()))]);
        assert_eq!(hits("#[cfg_attr(unix, link(name = \"m\"))] extern \"C\" {}"), [(1, Hit::Link("#[cfg_attr(unix,link(name=\"m\"))]".into()))]);
        assert_eq!(hits("#[link_name = \"f\"] fn f(); #[cfg(feature = \"link\")] fn g() {}"), []);
    }
}
