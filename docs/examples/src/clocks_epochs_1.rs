// Raw ticks, wraps, resets and the time shift, on EVT 2.1 words written by hand: a sensor clock that falls back
// opens a new clock epoch; one that passes its 2^34 us range is a wrap, counted inside the epoch.
use unievent_core::{ClockEpoch, Sink, Timestamp};
use unievent_evt::{Decoder, Evt21Decoder, TimeBase};

/// A TIME_HIGH word: bits 33..6 of the sensor time `us`.
fn time_high(us: u64) -> u64 {
    0x8 << 60 | (us >> 6 & 0x0FFF_FFFF) << 32
}

/// A CD ON word for pixel (x, y) at the low 6 bits of `us`.
fn cd(us: u64, x: u64, y: u64) -> u64 {
    0x1 << 60 | (us & 63) << 54 | x << 43 | y << 32 | 1
}

/// Prints what the decoder hands over.
struct Show;

impl Sink for Show {
    fn cd_vector(&mut self, x0: u16, y: u16, _p: u8, t: Timestamp, _mask: u32) {
        println!("    event x={x0} y={y} t={t}");
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, e: ClockEpoch, t: Timestamp) {
        println!("    epoch {} opens at t={t}: {:?}, {} ticks per second", e.id.0, e.opening, e.tick_hz);
    }
    fn flush(&mut self) {}
}

fn run(title: &str, mut decoder: Evt21Decoder, words: &[u64]) {
    println!("{title}");
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    decoder.decode(&bytes, &mut Show);
    let c = decoder.counters();
    println!("    time_high_discrepancies={} time_loops={}", c.time_high_discrepancies, c.time_loops);
}

fn main() {
    // 1000 us and 2000 us, then the clock falls back to 128 us: a reset.
    let reset = [time_high(1000), cd(1000, 1, 1), time_high(2000), cd(2000, 2, 2), time_high(128), cd(128, 3, 3)];
    run("reset, absolute time base", Evt21Decoder::new().with_time_base(TimeBase::Absolute), &reset);
    run("reset, default time base (first TIME_HIGH subtracted)", Evt21Decoder::new(), &reset);

    // The last TIME_HIGH before the 2^34 us wrap, then 0: a wrap, counted in the same epoch.
    let max = 0x0FFF_FFFF << 6;
    let wrap = [time_high(max), cd(max + 5, 4, 4), time_high(0), cd(7, 5, 5)];
    run("wrap, absolute time base", Evt21Decoder::new().with_time_base(TimeBase::Absolute), &wrap);

    // The clock falls back by 2^33 us or more: a reset to the default rule, a wrap to the tolerant one.
    let far = 3 << 32;
    let long = [time_high(far), cd(far, 6, 6), time_high(64), cd(64, 7, 7)];
    run("fall back by 3 x 2^32 us, default rule", Evt21Decoder::new().with_time_base(TimeBase::Absolute), &long);
    run("fall back by 3 x 2^32 us, tolerant wrap", Evt21Decoder::new().with_time_base(TimeBase::Absolute).with_tolerant_wrap(true), &long);
}
