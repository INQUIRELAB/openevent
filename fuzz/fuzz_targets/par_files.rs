//! RAW and DAT files opened from disk and decoded on several threads: the same events, counters and ledger as the
//! serial decode of the same bytes, at any worker count and range size.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_evt::{Decoder, TimeBase};
use unievent_fuzz::{ctl, norm, Scratch};
use unievent_raw::dat::DatReader;
use unievent_raw::RawReader;

fuzz_target!(|data: &[u8]| {
    let Some(([kind, workers, rl, rh], file)) = ctl::<4>(data) else { return };
    let workers = 1 + workers as usize % 6;
    let range = match u16::from_le_bytes([rl, rh]) {
        0 => 0,
        n => (n as usize % 4096) * 4 + 4,
    };
    let Ok(scratch) = Scratch::new("par", file) else { return };
    if kind & 1 == 0 {
        let Ok(mut serial) = RawReader::new(file, TimeBase::FirstTimeHigh) else { return };
        let Ok((events, ledger)) = serial.read_all() else { return };
        let mut par = RawReader::open(&scratch.0).expect("a file that opens from memory opens from disk").with_workers(workers).with_range_bytes(range);
        let (events2, ledger2) = par.read_all().expect("serial decode succeeded");
        assert_eq!(events, events2, "events differ between serial and {workers} workers at range {range}");
        assert_eq!(norm(&ledger.to_json()), norm(&ledger2.to_json()), "ledger differs between serial and {workers} workers at range {range}");
        assert_eq!(serial.decoder.counters(), par.decoder.counters(), "counters differ");
    } else {
        let Ok(mut serial) = DatReader::new(file) else { return };
        let Ok((events, ledger)) = serial.read_all() else { return };
        let mut par = DatReader::open(&scratch.0).expect("a file that opens from memory opens from disk").with_workers(workers).with_range_bytes(range);
        let (events2, ledger2) = par.read_all().expect("serial decode succeeded");
        assert_eq!(events, events2, "events differ between serial and {workers} workers at range {range}");
        assert_eq!(norm(&ledger.to_json()), norm(&ledger2.to_json()), "ledger differs between serial and {workers} workers at range {range}");
        assert_eq!(serial.counters, par.counters, "counters differ");
    }
});
