//! The declaration a `event_vision_sdk.source` stores as its `walk` (the exact FNV input bytes of
//! `BackendContract::walk`), decoded into an owned value, so an archive replays admission without its host. The
//! walk leaves out what the digest leaves out (stream, boot and serial, taken from the source record; blind spots,
//! epoch names, host stamps and the memory kind, which admission does not read).

use unievent_contract::{
    Acquisition, Apply, AuxChannel, BackendContract, Boundary, ClockContract, Counter, Coverage, Facility, Identity, Integrity, Observation,
    Preservation, Resources,
};
use unievent_core::{BootId, Certainty, StreamId, Unit};

pub struct OwnedDecl {
    sensor: String,
    versions: Vec<(String, String)>,
    boundary: (u64, Vec<String>),
    format: String,
    preservation: Preservation,
    aux: Vec<(u16, String, String)>,
    counters: Vec<(u16, u16, String, Unit, u8, bool)>,
    tick_hz: u32,
    lateness: Option<u64>,
    configuration: Vec<(String, Certainty, Apply)>,
    max_rate: Option<(u64, Unit)>,
    scratch: Vec<(String, u64)>,
    bus: String,
    max_packet: u32,
    integrity: Integrity,
}

struct Walk<'a>(&'a [u8]);

impl Walk<'_> {
    fn u(&mut self) -> Option<u64> {
        let (h, t) = self.0.split_first_chunk::<8>()?;
        self.0 = t;
        Some(u64::from_le_bytes(*h))
    }
    /// A count of items each at least 8 bytes long, so a damaged count cannot allocate past the walk.
    fn len(&mut self) -> Option<usize> {
        self.u().filter(|&n| n <= self.0.len() as u64 / 8).map(|n| n as usize)
    }
    fn str(&mut self) -> Option<String> {
        let n = self.u().filter(|&n| n <= self.0.len() as u64)? as usize;
        let (s, t) = self.0.split_at(n);
        self.0 = t;
        String::from_utf8(s.to_vec()).ok()
    }
    fn small<T: TryFrom<u64>>(&mut self) -> Option<T> {
        T::try_from(self.u()?).ok()
    }
    fn opt(&mut self) -> Option<bool> {
        match self.u()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
}

fn unit(i: u64) -> Option<Unit> {
    Some([Unit::Events, Unit::Words, Unit::Bytes, Unit::Frames, Unit::Packets].get(usize::try_from(i).ok()?).copied()?)
}

fn coverage(i: u64) -> Option<Coverage> {
    Some(match i {
        0 => Coverage::Header,
        1 => Coverage::Packet,
        _ => return None,
    })
}

impl OwnedDecl {
    /// Decodes the base64 source walk stored in an archive's `event_vision_sdk.source` metadata.
    pub fn from_base64(walk: &str) -> Option<Self> { Self::decode(&crate::unbase64(walk)?) }

    /// Decodes `walk`; `None` unless it is exactly one declaration's walk, every byte used.
    pub fn decode(walk: &[u8]) -> Option<Self> {
        let mut w = Walk(walk);
        let sensor = w.str()?;
        let versions = (0..w.len()?).map(|_| Some((w.str()?, w.str()?))).collect::<Option<_>>()?;
        let boundary = match w.u()? {
            3 => (3, (0..w.len()?).map(|_| w.str()).collect::<Option<_>>()?),
            b @ 0..=2 => (b, Vec::new()),
            _ => return None,
        };
        let format = w.str()?;
        let preservation = [Preservation::ByteExact, Preservation::EventExact, Preservation::Derived].get(w.small::<usize>()?).copied()?;
        let aux = (0..w.len()?).map(|_| Some((w.small()?, w.str()?, w.str()?))).collect::<Option<_>>()?;
        let counters = (0..w.len()?).map(|_| Some((w.small()?, w.small()?, w.str()?, unit(w.u()?)?, w.small()?, w.opt()?))).collect::<Option<_>>()?;
        let tick_hz = w.small()?;
        let lateness = if w.opt()? { Some(w.u()?) } else { None };
        let configuration = (0..w.len()?)
            .map(|_| {
                let name = w.str()?;
                let confirm = [Certainty::Exact, Certainty::Bounded, Certainty::Unknown].get(w.small::<usize>()?).copied()?;
                Some((name, confirm, [Apply::Atomic, Apply::Interval, Apply::Stopped].get(w.small::<usize>()?).copied()?))
            })
            .collect::<Option<_>>()?;
        let max_rate = if w.opt()? { Some((w.u()?, unit(w.u()?)?)) } else { None };
        let scratch = (0..w.len()?).map(|_| Some((w.str()?, w.u()?))).collect::<Option<_>>()?;
        let bus = w.str()?;
        let max_packet = w.small()?;
        let integrity = Integrity { raw: coverage(w.u()?)?, decoded: coverage(w.u()?)? };
        let d = OwnedDecl { sensor, versions, boundary, format, preservation, aux, counters, tick_hz, lateness, configuration, max_rate, scratch, bus, max_packet, integrity };
        // Exactness: the decoded declaration walks back to the stored bytes.
        let mut again = Vec::new();
        d.with(0, 0, None, |c| c.walk(&mut |b| again.extend_from_slice(b)));
        (w.0.is_empty() && again == walk).then_some(d)
    }

    /// Runs `f` on the declaration of (`stream`, `boot`) with `serial`.
    pub fn with<R>(&self, stream: u32, boot: u64, serial: Option<&str>, f: impl FnOnce(&BackendContract) -> R) -> R {
        let versions: Vec<(&str, &str)> = self.versions.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let ops: Vec<&str> = self.boundary.1.iter().map(String::as_str).collect();
        let boundary = match self.boundary.0 {
            0 => Boundary::SensorWords,
            1 => Boundary::ReceiverFrames,
            2 => Boundary::FpgaOutput,
            _ => Boundary::McuFiltered { ops: &ops },
        };
        let aux: Vec<AuxChannel> = self.aux.iter().map(|(id, name, format)| AuxChannel { id: *id, name, format }).collect();
        let counters: Vec<Counter> =
            self.counters.iter().map(|(id, cause, name, unit, bits, saturates)| Counter { id: *id, cause: *cause, name, unit: *unit, bits: *bits, saturates: *saturates }).collect();
        let configuration: Vec<Facility> = self.configuration.iter().map(|(name, confirm, apply)| Facility { name, confirm: *confirm, apply: *apply }).collect();
        let scratch: Vec<(&str, u64)> = self.scratch.iter().map(|(a, b)| (a.as_str(), *b)).collect();
        let c = BackendContract {
            identity: Identity { stream: StreamId(stream), boot: BootId(boot), sensor: &self.sensor, serial, versions: &versions },
            acquisition: Acquisition { boundary, format: &self.format, preservation: self.preservation, aux: &aux },
            observation: Observation { counters: &counters, blind_spots: &[] },
            clock: ClockContract { tick_hz: self.tick_hz, epochs: &[], lateness: self.lateness, host_stamps: None },
            configuration: &configuration,
            resources: Resources { max_rate: self.max_rate, scratch: &scratch, bus: &self.bus, memory: "", max_packet: self.max_packet },
            integrity: self.integrity,
        };
        f(&c)
    }
}
