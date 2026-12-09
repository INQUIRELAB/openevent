//! Configuration transactions (I5). A request is one transaction: the registers it targets are read first, the write
//! sequence runs, then every target is read back and classified, and the outcome label claims no more than the
//! readback shows: `Committed` only with every target seen at its new value; `PartiallyApplied` with some new and some
//! previous, or any at a value neither asked nor previous; `Failed` with every target seen at its previous value, or
//! nothing written; `EffectiveUnknown` when a target could not be read back and no partial application was seen. A
//! target whose previous value already was its new one counts as neither new nor previous when it reads back so, and
//! as a value neither asked nor previous when it does not. A write returning proves nothing, and nothing is rolled
//! back. The effective values are the targets read back: one that could not be read is left out, never written as 0,
//! and the record's confidence is then `Bounded`, not `Exact`. A read error that says the device left is the
//! transaction's error, so the backend ends the source on it.
//!
//! The facilities are the sensor's spatio-temporal contrast (STC) and trail filters, written over I2C in the sequence of
//! OpenEB 5.1.1 `EventTrailFilter::enable` (GenX320 branch, STC v1.2) as `pi/genx/noise_chain/genx_hw.py`
//! `stc_enable` and `stc_disable` transcribe it; [`STC_TABLE`] is that file's threshold table (OpenEB
//! `saphir_25_stc_threshold_params`).

use crate::device::{self, Device};

/// What a transaction needs of a device: its registers, through the device ([`Ops`](device::Ops)) or a control
/// thread's handle ([`device::Bus`]).
pub trait Regs {
    fn read(&mut self, reg: u16) -> io::Result<u32>;
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()>;
}

struct OnDevice<'a, D: ?Sized>(&'a mut D);

impl<D: Device + ?Sized> Regs for OnDevice<'_, D> {
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.0.read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.0.write(reg, value)
    }
}

impl Regs for dyn device::Bus {
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        device::Bus::read(self, reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        device::Bus::write(self, reg, value)
    }
}
use std::io;
use unievent_contract::ConfigOutcome;
use unievent_core::Certainty;

/// The filter mode: the UTF-8 name of one of [`MODES`].
pub const STC: &str = "sensor.stc";
/// The filter threshold in ms, 1 to 100: a u32 little-endian.
pub const STC_MS: &str = "sensor.stc_ms";
pub const MODES: [&str; 4] = ["off", "stc_cut_trail", "stc_keep_trail", "trail"];
/// The threshold before any request (genx_hw.py `stc_enable`, the profile's default).
pub const DEFAULT_MS: u32 = 10;

const PIPE: u16 = 0xD000;
const STC_PARAM: u16 = 0xD008;
const TRAIL_PARAM: u16 = 0xD00C;
const TIMESTAMPING: u16 = 0xD010;
const INVALIDATION: u16 = 0xD0C0;
pub(crate) const INIT: u16 = 0xD0C4;
const SRAM_INITN: u16 = 0x00B8;
const SRAM_PD0: u16 = 0x00BC;
/// Reads of the init-done flag before the sequence gives up (genx_hw.py: 3).
const INIT_READS: usize = 3;
const TH: u32 = 0x7FFFF << 1;

/// Threshold ms -> (prescaler, multiplier, dt_fifo_timeout), at index ms - 1.
pub const STC_TABLE: [(u8, u8, u16); 100] = [
    (11, 15, 32), (10, 5, 27), (12, 15, 27), (12, 11, 39), (11, 5, 27), (9, 1, 35), (12, 7, 41), (11, 3, 49),
    (13, 11, 54), (12, 5, 59), (12, 5, 27), (13, 9, 31), (10, 1, 35), (14, 15, 38), (13, 7, 41), (14, 13, 45),
    (14, 13, 45), (12, 3, 49), (14, 11, 54), (14, 11, 54), (13, 5, 59), (13, 5, 59), (14, 9, 67), (14, 9, 67),
    (11, 1, 155), (11, 1, 75), (11, 1, 75), (15, 15, 81), (15, 15, 81), (14, 7, 87), (14, 7, 87), (15, 13, 94),
    (15, 13, 94), (15, 13, 94), (13, 3, 102), (13, 3, 102), (15, 11, 228), (15, 11, 112), (15, 11, 112), (15, 11, 112),
    (14, 5, 123), (14, 5, 123), (14, 5, 123), (14, 5, 123), (15, 9, 280), (15, 9, 138), (15, 9, 138), (15, 9, 138),
    (15, 9, 138), (12, 1, 315), (12, 1, 315), (12, 1, 155), (12, 1, 155), (12, 1, 155), (12, 1, 155), (16, 15, 166),
    (16, 15, 166), (16, 15, 166), (15, 7, 178), (15, 7, 178), (15, 7, 178), (15, 7, 178), (15, 7, 178), (16, 13, 192),
    (16, 13, 192), (16, 13, 192), (16, 13, 192), (16, 13, 192), (14, 3, 209), (14, 3, 209), (14, 3, 209), (14, 3, 209),
    (14, 3, 209), (16, 11, 461), (16, 11, 228), (16, 11, 228), (16, 11, 228), (16, 11, 228), (16, 11, 228), (16, 11, 228),
    (15, 5, 507), (15, 5, 251), (15, 5, 251), (15, 5, 251), (15, 5, 251), (15, 5, 251), (15, 5, 251), (15, 5, 251),
    (16, 9, 564), (16, 9, 564), (16, 9, 564), (16, 9, 280), (16, 9, 280), (16, 9, 280), (16, 9, 280), (16, 9, 280),
    (16, 9, 280), (16, 9, 280), (13, 1, 635), (13, 1, 635),
];

/// The filters' requested state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stc {
    /// An index into [`MODES`].
    pub mode: usize,
    pub ms: u32,
}

impl Default for Stc {
    fn default() -> Self {
        Stc { mode: 0, ms: DEFAULT_MS }
    }
}

/// The state a request asks for, from the state `now`; `None` when the facility is absent or the value invalid.
pub fn decode(facility: &str, value: &[u8], now: Stc) -> Option<Stc> {
    match facility {
        STC => MODES.iter().position(|m| m.as_bytes() == value).map(|mode| Stc { mode, ..now }),
        STC_MS => <[u8; 4]>::try_from(value).ok().map(u32::from_le_bytes).filter(|ms| (1..=100).contains(ms)).map(|ms| Stc { ms, ..now }),
        _ => None,
    }
}

/// One step of a write sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Write(u16, u32),
    /// Read, set the bits of the mask to the value's, write.
    Field(u16, u32, u32),
    /// Read the init-done flag until it is set, three reads at most.
    AwaitInit,
}

/// A register field the change sets, `(register, mask, value)`; its readback decides the label.
pub type Target = (u16, u32, u32);

/// The write sequence for `s` and the fields it leaves set.
pub fn plan(s: Stc) -> (Vec<Op>, Vec<Target>) {
    if s.mode == 0 {
        return (vec![Op::Write(PIPE, 0b101)], vec![(PIPE, u32::MAX, 0b101)]);
    }
    let (presc, mult, dt) = STC_TABLE[(s.ms.clamp(1, 100) - 1) as usize];
    let th = (s.ms * 1000) & 0x7FFFF;
    let (stc, trail) = if MODES[s.mode] == "trail" {
        ((STC_PARAM, 1, 0), (TRAIL_PARAM, 1 | TH, 1 | th << 1))
    } else {
        let keep = (MODES[s.mode] == "stc_keep_trail") as u32;
        ((STC_PARAM, 1 | TH | 1 << 24, 1 | th << 1 | keep << 24), (TRAIL_PARAM, 1, 0))
    };
    let stamp = (TIMESTAMPING, 0x1F | 0xF << 5 | 1 << 16, presc as u32 | (mult as u32) << 5 | 1 << 16);
    let inval = (INVALIDATION, 0xFFF << 12, (dt as u32) << 12);
    let ops = vec![
        Op::Write(PIPE, 0b101),
        Op::Field(INIT, 1 << 2, 1 << 2),
        Op::Field(SRAM_INITN, 1 << 1, 1 << 1),
        Op::Field(SRAM_PD0, 0x1F << 15, 0),
        Op::Field(INIT, 1, 1),
        Op::Field(stc.0, stc.1, stc.2),
        Op::Field(trail.0, trail.1, trail.2),
        Op::Field(stamp.0, stamp.1, stamp.2),
        Op::Field(inval.0, inval.1, inval.2),
        Op::AwaitInit,
        Op::Write(PIPE, 0b001),
    ];
    (ops, vec![(PIPE, u32::MAX, 0b001), stc, trail, stamp, inval])
}

/// A target as read back after the sequence (the `Seen` of the I5 rule; no rollback is ever recorded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    New,
    Old,
    Other,
    Unseen,
}

/// The strongest label the readback supports.
pub fn label(seen: &[Seen]) -> ConfigOutcome {
    let has = |s| seen.contains(&s);
    if has(Seen::Other) || (has(Seen::New) && has(Seen::Old)) {
        ConfigOutcome::PartiallyApplied
    } else if has(Seen::Unseen) {
        ConfigOutcome::EffectiveUnknown
    } else if has(Seen::New) {
        ConfigOutcome::Committed
    } else {
        ConfigOutcome::Failed
    }
}

/// A concluded transaction: its Config record's values, and the device error that ended its sequence, if one did.
#[derive(Debug)]
pub struct Outcome {
    pub requested: Vec<u8>,
    pub attempted: Vec<u8>,
    pub effective: Vec<u8>,
    pub outcome: ConfigOutcome,
    pub confidence: Certainty,
    pub error: Option<io::Error>,
}

/// Fields as a Config record carries them: per target, its register (u16 LE) and its masked value (u32 LE).
pub fn image(fields: impl IntoIterator<Item = (u16, u32)>) -> Vec<u8> {
    fields.into_iter().flat_map(|(r, v)| [r.to_le_bytes().to_vec(), v.to_le_bytes().to_vec()].concat()).collect()
}

fn run<R: Regs + ?Sized>(d: &mut R, ops: &[Op]) -> io::Result<()> {
    for op in ops {
        match *op {
            Op::Write(r, v) => d.write(r, v)?,
            Op::Field(r, m, v) => {
                let old = d.read(r)?;
                d.write(r, (old & !m) | (v & m))?;
            }
            Op::AwaitInit => {
                let mut done = false;
                for _ in 0..INIT_READS {
                    if d.read(INIT)? & 1 << 2 != 0 {
                        done = true;
                        break;
                    }
                }
                if !done {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "STC SRAM init not done"));
                }
            }
        }
    }
    Ok(())
}

/// Runs the transaction to the state `to`, asked as `requested`, on `d`.
pub fn apply<D: Device + ?Sized>(d: &mut D, to: Stc, requested: &[u8]) -> Outcome {
    apply_on(&mut OnDevice(d), to, requested)
}

/// [`apply`] over any register access: the device, or a control thread's [`device::Bus`].
pub fn apply_on<R: Regs + ?Sized>(d: &mut R, to: Stc, requested: &[u8]) -> Outcome {
    let (ops, targets) = plan(to);
    let mut prev = Vec::with_capacity(targets.len());
    for &(r, m, _) in &targets {
        match d.read(r) {
            Ok(v) => prev.push(v & m),
            // The state before is unknown, so nothing is written: a refusal, with the read's own error.
            Err(e) => return Outcome { requested: requested.to_vec(), attempted: Vec::new(), effective: Vec::new(), outcome: ConfigOutcome::Failed, confidence: Certainty::Bounded, error: Some(e) },
        }
    }
    let attempted = image(targets.iter().map(|&(r, m, v)| (r, v & m)));
    let ran = run(d, &ops).err();
    let mut left = None;
    let back: Vec<Option<u32>> = targets
        .iter()
        .map(|&(r, m, _)| match d.read(r) {
            Ok(v) => Some(v & m),
            Err(e) => {
                if left.is_none() && device::lost(&e) {
                    left = Some(e);
                }
                None
            }
        })
        .collect();
    let error = if ran.as_ref().is_some_and(device::lost) { ran } else { left.or(ran) };
    let seen: Vec<Seen> = targets.iter().zip(&prev).zip(&back).filter_map(|((&t, &p), &b)| classify(t, p, b)).collect();
    // Every target at its new value both before and after: the state asked for is the state in effect.
    let outcome = if seen.is_empty() { ConfigOutcome::Committed } else { label(&seen) };
    let (effective, confidence) = match outcome {
        ConfigOutcome::EffectiveUnknown => (Vec::new(), Certainty::Unknown),
        _ => {
            let read: Vec<(u16, u32)> = targets.iter().zip(&back).filter_map(|(&(r, _, _), b)| b.map(|b| (r, b))).collect();
            let whole = read.len() == targets.len();
            (image(read), if whole { Certainty::Exact } else { Certainty::Bounded })
        }
    };
    Outcome { requested: requested.to_vec(), attempted, effective, outcome, confidence, error }
}

/// The evidence one target's readback `back` gives, against its value `prev` before the change; `None` for a target
/// at its new value before and after, which shows neither.
pub fn classify((_, m, v): Target, prev: u32, back: Option<u32>) -> Option<Seen> {
    Some(match back {
        None => Seen::Unseen,
        Some(b) if b == v & m && prev == b => return None,
        Some(b) if b == v & m => Seen::New,
        Some(b) if b == prev => Seen::Old,
        Some(_) => Seen::Other,
    })
}
