//! `event_vision_sdk._native`: the native half of the `event_vision_sdk` Python package.
//!
//! Every reader (RAW EVT 2.0/2.1/3.0, `.dat`, AEDAT4, HDF5/ECF, the MCAP archive), streaming slices by time or by
//! event count with numpy zero copy, the loss ledger as Python objects, the representations, the filters, the RAW,
//! `.dat` and archive writers and live GenX320 capture through the session. See `docs/src/reference/python-api.md`
//! for the Python API overview; the Python-facing docstrings are the Rust doc comments on each item.

use pyo3::prelude::*;

pub mod archive;
pub mod cert;
pub mod arrow;
pub mod atomic;
mod usb;
mod buf;
pub mod seal;
pub mod slab;
pub mod events;
pub mod filter;
pub mod gpu;
pub mod motion;
pub mod corners;
pub mod journal;
pub mod formats;
pub mod ledger;
pub mod io_error;
pub mod hdf5_io;
pub mod dataset_io;
pub mod live;
pub mod into;
pub mod reader;
pub mod path_source;
pub mod ops;
pub mod collate;
pub mod registry;
pub mod represent;
pub mod hist;
pub mod http_range;
pub mod windows;
pub mod augment;
pub mod show;
pub mod sinks;
pub mod slicer;
pub mod source;
pub mod writers;
pub mod video;
pub mod signals;
pub mod interruptible_encode;
pub mod writer_io;
pub mod store;
pub mod tiles;
pub mod dlpack;
pub mod tonic_kernels;
pub mod serve_engine;
#[cfg(unix)]
pub mod shm_stream;
pub mod ros2_stream;
#[cfg(feature = "test-seams")]
pub mod test_control;

pyo3::create_exception!(event_vision_sdk, ReadError, pyo3::exceptions::PyOSError, "A file or archive that cannot be read, or a read that failed part way.");

pyo3::create_exception!(event_vision_sdk, WriteError, pyo3::exceptions::PyOSError, "A file or archive that cannot be written, or a write that failed part way.");

pub use io_error::{io_message, read_error, read_io_error, write_error, write_io_error};

#[pyfunction]
#[pyo3(signature = (n=None))]
fn set_threads(n: Option<usize>) {
    unievent_parallel::set_threads(n.unwrap_or(0));
}

#[pyfunction]
fn get_threads() -> usize {
    unievent_parallel::threads()
}

#[pyfunction]
fn _cli(py: Python<'_>, argv: Vec<String>, own: Vec<String>) -> i32 {
    py.detach(move || {
        let own = own.into_iter().map(std::ffi::OsString::from).collect();
        std::panic::catch_unwind(|| unievent_cli::cli_main(&argv, Some(own))).unwrap_or(101)
    })
}

#[pymodule]
fn _native(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    unievent_datasets::set_column_provider(crate::buf::pooled_columns);
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_threads, m)?)?;
    m.add_function(wrap_pyfunction!(_cli, m)?)?;
    #[cfg(feature = "test-seams")]
    test_control::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("EVENT_DTYPE", events::record_dtype(py)?)?;
    m.add("ReadError", py.get_type::<ReadError>())?;
    m.add("WriteError", py.get_type::<WriteError>())?;

    show::register(m)?;
    store::register(m)?;
    tiles::register(m)?;
    dlpack::register(m)?;
    tonic_kernels::register(m)?;
    serve_engine::register(m)?;
    #[cfg(unix)]
    shm_stream::register(m)?;
    ros2_stream::register(m)?;
    m.add_class::<events::Events>()?;
    m.add_class::<reader::Recording>()?;
    m.add_class::<reader::EventStream>()?;
    m.add_class::<ledger::PyLedger>()?;
    m.add_class::<ledger::PyLossRecord>()?;
    m.add_class::<ledger::Interval>()?;
    m.add_class::<ledger::PyIncident>()?;
    m.add_class::<ledger::PyWitness>()?;
    m.add_class::<filter::PyFilter>()?;
    m.add_class::<represent::PySparse>()?;
    m.add_class::<hist::PyStacked>()?;
    m.add_class::<hist::PyWindowReader>()?;
    m.add_class::<windows::PyEventWindows>()?;
    m.add_class::<gpu::RvtGpu>()?;
    m.add_class::<gpu::GpuRecording>()?;
    m.add_class::<gpu::DeviceArray>()?;
    m.add_class::<motion::CmaxGpu>()?;
    m.add_class::<corners::PyEfast>()?;
    m.add_function(wrap_pyfunction!(corners::efast_cpu_tiled, m)?)?;
    m.add_function(wrap_pyfunction!(corners::efast_file, m)?)?;
    m.add_class::<corners::PyHarris>()?;
    m.add_class::<corners::PyTracker>()?;
    m.add_class::<corners::PyCornersGpu>()?;
    m.add_class::<journal::NormalFlowCpu>()?;
    m.add_class::<journal::SimulatorGpu>()?;
    m.add_function(wrap_pyfunction!(journal::kernel_source, m)?)?;
    m.add_function(wrap_pyfunction!(journal::rvt_cpu, m)?)?;
    m.add_class::<gpu::StreamGpu>()?;
    m.add_class::<augment::PyTransform>()?;
    m.add_class::<augment::PyCompose>()?;
    m.add_function(wrap_pyfunction!(augment::flip_x, m)?)?;
    m.add_function(wrap_pyfunction!(augment::flip_y, m)?)?;
    m.add_function(wrap_pyfunction!(augment::crop, m)?)?;
    m.add_function(wrap_pyfunction!(augment::time_shift, m)?)?;
    m.add_function(wrap_pyfunction!(augment::polarity_flip, m)?)?;
    m.add_function(wrap_pyfunction!(augment::drop_events, m)?)?;
    m.add_function(wrap_pyfunction!(augment::denoise, m)?)?;

    m.add_function(wrap_pyfunction!(dataset_io::open_recording, m)?)?;
    m.add_function(wrap_pyfunction!(reader::read_path, m)?)?;
    m.add_function(wrap_pyfunction!(cert::seal, m)?)?;
    m.add_function(wrap_pyfunction!(cert::certify, m)?)?;
    m.add_function(wrap_pyfunction!(slab::_slab_stats, m)?)?;
    m.add_function(wrap_pyfunction!(slab::_slab_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(slab::_slab_retention, m)?)?;
    m.add_function(wrap_pyfunction!(slab::_slab_owns, m)?)?;
    m.add_function(wrap_pyfunction!(slab::_slab_mode, m)?)?;
    #[cfg(feature = "test-seams")]
    m.add_function(wrap_pyfunction!(slab::_slab_prof, m)?)?;
    #[cfg(feature = "test-seams")]
    m.add_function(wrap_pyfunction!(slab::_slab_holds, m)?)?;
    m.add_function(wrap_pyfunction!(video::_simulate, m)?)?;
    m.add_function(wrap_pyfunction!(represent::represent, m)?)?;
    m.add_function(wrap_pyfunction!(hist::stacked_histogram, m)?)?;
    m.add_function(wrap_pyfunction!(hist::time_index, m)?)?;
    m.add_function(wrap_pyfunction!(collate::collate_events, m)?)?;
    m.add_function(wrap_pyfunction!(registry::fetch_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(registry::fetch_dataset_all, m)?)?;
    m.add_function(wrap_pyfunction!(registry::dataset_names, m)?)?;
    m.add_function(wrap_pyfunction!(registry::dataset_read_options, m)?)?;
    m.add_function(wrap_pyfunction!(represent::_representation_kinds, m)?)?;
    m.add_function(wrap_pyfunction!(ops::_op, m)?)?;
    m.add_function(wrap_pyfunction!(ops::_hats, m)?)?;
    m.add_function(wrap_pyfunction!(writers::write_raw, m)?)?;
    m.add_function(wrap_pyfunction!(writers::write_dat, m)?)?;
    m.add_function(wrap_pyfunction!(formats::formats, m)?)?;
    m.add_function(wrap_pyfunction!(usb::usb_preflight, m)?)?;
    m.add_function(wrap_pyfunction!(usb::_usb_helper, m)?)?;
    m.add_function(wrap_pyfunction!(formats::write, m)?)?;
    m.add_function(wrap_pyfunction!(formats::register_format, m)?)?;
    m.add_function(wrap_pyfunction!(writers::encode, m)?)?;
    m.add_function(wrap_pyfunction!(writers::decode, m)?)?;
    m.add_function(wrap_pyfunction!(writers::xdc1_encode, m)?)?;
    m.add_function(wrap_pyfunction!(writers::xdc1_decode, m)?)?;

    let arch = PyModule::new(py, "archive")?;
    arch.add_function(wrap_pyfunction!(archive::archive_write, &arch)?)?;
    arch.add_function(wrap_pyfunction!(archive::archive_inspect, &arch)?)?;
    m.add_submodule(&arch)?;

    let live_mod = PyModule::new(py, "live")?;
    live::register(&live_mod)?;
    m.add_submodule(&live_mod)?;
    Ok(())
}

/// The Python sinks take every path a reader writes by (blocks of columns, lent column rows, lent
/// record slots committed in part) with the same events and the same per-chunk time-order flag as one `cd` each, across
/// chunks sealed in between. Falsifies: "routing Python through the readers' in-place paths changes a chunk".
#[cfg(test)]
mod speed1_tests {
    use crate::buf::{ChunkData, Cols};
    use crate::sinks::{AosOut, OutSink, SoaOut, WholeAosOut};
    use unievent_core::{put_cd, Sink};

    type Ev = (u16, u16, u8, i64);

    fn rows(c: &ChunkData) -> Vec<Ev> {
        match &c.cols {
            Cols::Aos(b) => b.as_slice().iter().map(|r| (r.x, r.y, r.p as u8, r.t)).collect(),
            Cols::Soa { x, y, p, t } => (0..t.len()).map(|i| (x.as_slice()[i], y.as_slice()[i], p.as_slice()[i], t.as_slice()[i])).collect(),
        }
    }

    /// `ev` in blocks of 37 through entry point `how` (0: one `cd` each; 1: columns; 2: lent rows; 3: lent slots, at
    /// most 10 committed per lend), a chunk taken every third block: each chunk's events and time-order flag.
    fn run<O: OutSink>(ev: &[Ev], how: usize) -> Vec<(Vec<Ev>, bool)> {
        let mut o = O::create((640, 480), 0);
        let mut out = Vec::new();
        for (k, part) in ev.chunks(37).enumerate() {
            let mut done = 0;
            match how {
                1 => {
                    let xs: Vec<u16> = part.iter().map(|e| e.0).collect();
                    let ys: Vec<u16> = part.iter().map(|e| e.1).collect();
                    let ps: Vec<u8> = part.iter().map(|e| e.2).collect();
                    let ts: Vec<i64> = part.iter().map(|e| e.3).collect();
                    o.cd_columns(&xs, &ys, &ps, &ts);
                    done = part.len();
                }
                2 => {
                    if let Some(mut sp) = o.cd_spare(part.len() + 5) {
                        for &(x, y, p, t) in part {
                            sp.push(x, y, p, t);
                        }
                        done = part.len();
                    }
                }
                3 => {
                    while done < part.len() {
                        let Some(slots) = o.cd_slots(part.len() - done + 3) else { break };
                        let n = (part.len() - done).min(slots.len()).min(10);
                        for (s, &(x, y, p, t)) in slots.iter_mut().zip(&part[done..done + n]) {
                            put_cd(s, x, y, p, t);
                        }
                        o.cd_commit(n);
                        done += n;
                    }
                }
                _ => {}
            }
            for &(x, y, p, t) in &part[done..] {
                o.cd(x, y, p, t);
            }
            o.flush();
            if k % 3 == 2 {
                let c = o.take(16);
                out.push((rows(&c), c.mono));
            }
        }
        let c = o.take(0);
        out.push((rows(&c), c.mono));
        out
    }

    #[test]
    fn today_s1_out_sinks_in_place_paths_equal_cd() {
        let ev: Vec<Ev> = (0..1000u32).map(|i| ((i * 7 % 640) as u16, (i * 3 % 480) as u16, (i % 2) as u8, 1000 + i as i64 / 3 - if i % 211 == 100 { 7 } else { 0 })).collect();
        let (mut aos, mut soa) = (AosOut::create((640, 480), 0), SoaOut::create((640, 480), 0));
        assert!(aos.cd_slots(4).is_some_and(|s| s.len() == 4) && soa.cd_spare(4).is_some_and(|s| s.room() == 4), "the Python sinks lend no records or rows: readers fall back to one cd each");
        for how in 1..4 {
            assert!(run::<AosOut>(&ev, how) == run::<AosOut>(&ev, 0), "AosOut entry point {how}: events or time order differ from one cd each");
            assert!(run::<SoaOut>(&ev, how) == run::<SoaOut>(&ev, 0), "SoaOut entry point {how}: events or time order differ from one cd each");
        }
    }

    #[test]
    fn whole_aos_factory_reuses_initialized_loans() {
        let mut out = AosOut::create_whole((640, 480), 0);
        for slot in out.cd_slots(4096).unwrap() {
            *slot = unievent_core::EventCD { x: 7, y: 8, p: 1, t: 9 };
        }
        out.cd_commit(0);
        let slots = out.cd_slots(4096).unwrap();
        assert!(slots.iter().all(|r| (r.x, r.y, r.p, r.t) == (7, 8, 1, 9)), "whole-file slots were zeroed again");
        out.cd_commit(0);
        assert_eq!(out.count(), 0);
    }

    #[test]
    fn whole_aos_staged_paths_match_streaming_records() {
        let ev: Vec<Ev> = (0..10_000u32).map(|i| ((i * 7 % 640) as u16, (i * 3 % 480) as u16, (i % 2) as u8, i as i64 / 3 - if i % 211 == 100 { 7 } else { 0 })).collect();
        for how in 0..4 {
            assert!(run::<WholeAosOut>(&ev, how) == run::<AosOut>(&ev, 0), "whole AoS entry point {how}: events or time order differ");
        }
    }

    #[test]
    fn whole_aos_staged_loans_cancel_on_other_data_writes() {
        for how in 0..5 {
            let mut out = WholeAosOut::create((640, 480), 0);
            out.cd(1, 2, 1, 10);
            let slots = out.cd_slots(3).unwrap();
            slots[0] = unievent_core::EventCD { x: 99, y: 99, p: 1, t: -99 };
            assert_eq!(out.count(), 1);
            let mut want = vec![(1, 2, 1, 10)];
            match how {
                0 => out.cd(2, 2, 0, 11),
                1 => out.cd_vector(32, 2, 0, 11, 0b11),
                2 => out.cd_columns(&[2], &[2], &[0], &[11]),
                3 => {
                    let slots = out.cd_slots(2).unwrap();
                    slots[0] = unievent_core::EventCD { x: 2, y: 2, p: 0, t: 11 };
                    out.cd_commit(1);
                }
                _ => {}
            }
            want.extend(match how {
                0 | 2 | 3 => vec![(2, 2, 0, 11)],
                1 => vec![(32, 2, 0, 11), (33, 2, 0, 11)],
                _ => vec![],
            });
            let chunk = out.take(0);
            assert_eq!(rows(&chunk), want);
            let Cols::Aos(records) = &chunk.cols else { unreachable!() };
            assert!(records.as_slice().iter().all(|r| r.pad == 0));
        }
    }

    #[test]
    fn whole_aos_staged_loans_are_bounded_and_survive_output_growth() {
        let mut out = WholeAosOut::create((640, 480), 0);
        let slots = out.cd_slots(1_000_000).unwrap();
        assert_eq!(slots.len(), 4096);
        let scratch = slots.as_ptr();
        for slot in slots {
            *slot = unievent_core::EventCD { x: 1, y: 2, p: 1, t: 11 };
        }
        out.cd_commit(2);
        for _ in 0..3 {
            out.cd_slots(4096).unwrap()[0] = unievent_core::EventCD { x: 99, y: 99, p: 1, t: -99 };
            out.cd_commit(0);
            assert_eq!(out.count(), 2);
        }
        out.cd_slots(4096).unwrap();
        out.reserve_events(1 << 18);
        let slots = out.cd_slots(4096).unwrap();
        assert_eq!(slots.as_ptr(), scratch, "growing the final owner must not reallocate decoder scratch");
        for slot in slots.iter_mut() {
            std::hint::black_box((slot.x, slot.y, slot.p, slot.t));
            *slot = unievent_core::EventCD { x: 3, y: 4, p: 0, t: 9 };
        }
        out.cd_commit(1);
        let chunk = out.take(0);
        assert_eq!(rows(&chunk), vec![(1, 2, 1, 11), (1, 2, 1, 11), (3, 4, 0, 9)]);
        assert!(!chunk.mono);
        let Cols::Aos(records) = &chunk.cols else { unreachable!() };
        assert!(records.as_slice().iter().all(|r| r.pad == 0));
    }

    #[test]
    fn whole_aos_staged_commit_rejects_overcommit() {
        let error = std::panic::catch_unwind(|| {
            let mut out = WholeAosOut::create((640, 480), 0);
            out.cd_slots(3).unwrap();
            out.cd_commit(4);
        }).expect_err("committing beyond a loan must panic");
        let message = error.downcast_ref::<String>().map(String::as_str)
            .or_else(|| error.downcast_ref::<&str>().copied()).unwrap_or("");
        assert!(message.contains("cd_commit(4) past the 3 slots lent"), "unexpected panic: {message}");
    }

    #[test]
    fn whole_aos_hybrid_full_then_short_changes_loan_owner() {
        let mut out = WholeAosOut::create((640, 480), 0);
        let slots = out.cd_slots(4).unwrap();
        let scratch = slots.as_ptr();
        for (i, slot) in slots.iter_mut().enumerate() {
            *slot = unievent_core::EventCD { x: i as u16, y: 2, p: 1, t: 10 + i as i64 };
        }
        out.cd_commit(4);
        let slots = out.cd_slots(5000).unwrap();
        assert_eq!(slots.len(), 5000, "a full nonzero loan must enable direct output slots");
        assert_ne!(slots.as_ptr(), scratch);
        slots[0] = unievent_core::EventCD { x: 4, y: 2, p: 0, t: 14 };
        out.cd_commit(1);
        let slots = out.cd_slots(5000).unwrap();
        assert_eq!(slots.len(), 4096, "a short direct commit must select bounded scratch again");
        assert_eq!(slots.as_ptr(), scratch);
        slots[0] = unievent_core::EventCD { x: 5, y: 2, p: 1, t: 9 };
        out.cd_commit(1);
        let chunk = out.take(0);
        assert_eq!(rows(&chunk), vec![(0, 2, 1, 10), (1, 2, 1, 11), (2, 2, 1, 12), (3, 2, 1, 13), (4, 2, 0, 14), (5, 2, 1, 9)]);
        assert!(!chunk.mono);
        let Cols::Aos(records) = &chunk.cols else { unreachable!() };
        assert!(records.as_slice().iter().all(|r| r.pad == 0));
    }

    #[test]
    fn whole_aos_hybrid_direct_loans_cancel_without_publishing_rows() {
        for how in 0..5 {
            let mut out = WholeAosOut::create((640, 480), 0);
            out.cd_slots(1).unwrap()[0] = unievent_core::EventCD { x: 1, y: 2, p: 1, t: 10 };
            out.cd_commit(1);
            let slots = out.cd_slots(5000).unwrap();
            assert_eq!(slots.len(), 5000);
            slots[0] = unievent_core::EventCD { x: 99, y: 99, p: 1, t: -99 };
            assert_eq!(out.count(), 1, "pending direct rows must not enter count");
            let mut want = vec![(1, 2, 1, 10)];
            match how {
                0 => out.cd(2, 2, 0, 11),
                1 => out.cd_vector(32, 2, 0, 11, 0b11),
                2 => out.cd_columns(&[2], &[2], &[0], &[11]),
                3 => {
                    let slots = out.cd_slots(5000).unwrap();
                    assert_eq!(slots.len(), 4096, "an abandoned direct loan selects scratch");
                    slots[0] = unievent_core::EventCD { x: 2, y: 2, p: 0, t: 11 };
                    out.cd_commit(1);
                }
                _ => {}
            }
            want.extend(match how { 0 | 2 | 3 => vec![(2, 2, 0, 11)], 1 => vec![(32, 2, 0, 11), (33, 2, 0, 11)], _ => vec![] });
            assert_eq!(out.count(), want.len(), "count after cancellation path {how}");
            let chunk = out.take(0);
            assert_eq!(rows(&chunk), want);
            assert!(chunk.mono, "cancelled backwards timestamps must not change monotonicity");
            out.cd(7, 8, 0, 20);
            assert_eq!(rows(&chunk), want, "the sealed owner must survive later output writes");
            let Cols::Aos(records) = &chunk.cols else { unreachable!() };
            assert!(records.as_slice().iter().all(|r| r.pad == 0));
        }
    }

    #[test]
    fn whole_aos_hybrid_overcommit_preserves_both_loan_modes() {
        for direct in [false, true] {
            let mut out = WholeAosOut::create((640, 480), 0);
            if direct {
                out.cd_slots(1).unwrap()[0] = unievent_core::EventCD { x: 1, y: 2, p: 1, t: 10 };
                out.cd_commit(1);
            }
            let n = if direct { 5000 } else { 3 };
            let slots = out.cd_slots(n).unwrap();
            assert_eq!(slots.len(), n);
            slots[0] = unievent_core::EventCD { x: 3, y: 4, p: 0, t: 11 };
            let before = out.count();
            let error = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| out.cd_commit(n + 1)));
            assert!(error.is_err(), "overcommit must panic before changing either owner");
            assert_eq!(out.count(), before);
            out.cd_commit(1);
            assert_eq!(out.count(), before + 1);
            assert_eq!(out.cd_slots(5000).unwrap().len(), 4096, "a valid short commit must recover to scratch");
            out.cd_commit(0);
            let chunk = out.take(0);
            let want = if direct { vec![(1, 2, 1, 10), (3, 4, 0, 11)] } else { vec![(3, 4, 0, 11)] };
            assert_eq!(rows(&chunk), want);
        }
    }

    /// Record slots `AosOut` lent and that were never committed are given up before the
    /// next write of any kind (one `cd`, a vector, columns, a new loan) and before a chunk is taken, so a chunk holds
    /// exactly the events written, in order. Falsifies: "an abandoned loan of the AoS sink replaces an event or adds a
    /// record".
    #[test]
    fn today_s1_out_sinks_cancel_abandoned_loans() {
        let first: Ev = (1, 1, 1, 10);
        for how in 0..5 {
            let mut o = AosOut::create((640, 480), 0);
            o.cd(first.0, first.1, first.2, first.3);
            let slots = o.cd_slots(3).expect("AosOut lends slots");
            put_cd(&mut slots[0], 9, 9, 1, 99);
            let mut want = vec![first];
            match how {
                0 => o.cd(2, 2, 0, 11),
                1 => o.cd_vector(32, 2, 0, 11, 0b11),
                2 => o.cd_columns(&[2], &[2], &[0], &[11]),
                3 => {
                    let slots = o.cd_slots(2).expect("AosOut lends slots");
                    put_cd(&mut slots[0], 2, 2, 0, 11);
                    o.cd_commit(1);
                }
                _ => {}
            }
            want.extend(match how {
                0 | 2 | 3 => vec![(2, 2, 0, 11)],
                1 => vec![(32, 2, 0, 11), (33, 2, 0, 11)],
                _ => vec![],
            });
            assert_eq!(o.count(), want.len(), "AosOut write {how} after an abandoned loan: count");
            let c = o.take(0);
            assert!(rows(&c) == want, "AosOut write {how} after an abandoned loan: {:?}, not {want:?}", rows(&c));
        }
    }
}
