//! Conformance support.
//!
//! `genx_ref` is an independent scalar EVT 2.1 format oracle. Its byte-field extraction and type table
//! differ from the SDK decoder; literal wire rows anchor both implementations before random comparisons.

#[allow(dead_code, clippy::all)]
pub mod genx_ref;

pub mod archive;
pub mod filt;
pub mod gen;
pub mod words;

use unievent_core::Timestamp;

/// One sink call, in a form both decoders can produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    Cd { x0: u16, y: u16, p: i16, t: i64, mask: u32 },
    Trig { t: i64, id: u8, v: bool },
    Oth { t: i64, sub: u16, payload: u32 },
}

/// Records every call (event-vision-sdk sink).
#[derive(Default, Debug)]
pub struct Rec(pub Vec<Call>);

impl unievent_core::Sink for Rec {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        self.0.push(Call::Cd { x0, y, p: p as i16, t, mask });
    }
    fn trigger(&mut self, t: Timestamp, id: u8, v: bool) {
        self.0.push(Call::Trig { t, id, v });
    }
    fn others(&mut self, t: Timestamp, sub: u16, payload: u32) {
        self.0.push(Call::Oth { t, sub, payload });
    }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

/// Records every call (genx_rs sink).
#[derive(Default, Debug)]
pub struct GenxRec(pub Vec<Call>);

impl genx_ref::Sink for GenxRec {
    fn cd_vector(&mut self, x0: u16, y: u16, p: i16, t: i64, mask: u32) {
        self.0.push(Call::Cd { x0, y, p, t, mask });
    }
    fn trigger(&mut self, t: i64, id: u8, v: bool) {
        self.0.push(Call::Trig { t, id, v });
    }
    fn others(&mut self, t: i64, sub: u16, payload: u32) {
        self.0.push(Call::Oth { t, sub, payload });
    }
}
