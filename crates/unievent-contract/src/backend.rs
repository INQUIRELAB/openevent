//! What a source declares about itself. Every field borrows, so a microcontroller or an FPGA soft core declares
//! itself as a `static` with no allocation; a host backend builds one at run time with the serial and boot it read.

use crate::record::Coverage;
use unievent_core::{BootId, Certainty, StreamId, Unit};

#[derive(Clone, Copy, Debug)]
pub struct BackendContract<'a> {
    pub identity: Identity<'a>,
    pub acquisition: Acquisition<'a>,
    pub observation: Observation<'a>,
    pub clock: ClockContract<'a>,
    /// Configuration facilities, present only if the device has them (I9).
    pub configuration: &'a [Facility<'a>],
    pub resources: Resources<'a>,
    pub integrity: Integrity,
}

#[derive(Clone, Copy, Debug)]
pub struct Identity<'a> {
    pub stream: StreamId,
    pub boot: BootId,
    pub sensor: &'a str,
    pub serial: Option<&'a str>,
    /// `(component, version)`: driver, firmware, bitstream.
    pub versions: &'a [(&'a str, &'a str)],
}

/// Where the exact archive is taken and how exact it is (I8).
#[derive(Clone, Copy, Debug)]
pub struct Acquisition<'a> {
    pub boundary: Boundary<'a>,
    /// Format of the bytes at the boundary, by its RAW header name (`EVT21`) or a layout name the backend documents.
    pub format: &'a str,
    pub preservation: Preservation,
    /// Auxiliary channels the source sends as `Aux` records on its own clock.
    pub aux: &'a [AuxChannel<'a>],
}

#[derive(Clone, Copy, Debug)]
pub struct AuxChannel<'a> {
    /// The `channel` of its `Aux` records; never 0.
    pub id: u16,
    pub name: &'a str,
    /// Layout of the bytes, a name the backend documents.
    pub format: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary<'a> {
    /// Sensor words as the sensor emits them.
    SensorWords,
    /// Frames or buffers as a receiver delivers them.
    ReceiverFrames,
    /// The output of FPGA fabric.
    FpgaOutput,
    /// Sensor words after microcontroller filtering, by the named operations in order.
    McuFiltered { ops: &'a [&'a str] },
}

/// Declared once; a backend never upgrades it silently.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Preservation {
    /// The bytes at the boundary, unchanged.
    ByteExact,
    /// Every event at the boundary, not its bytes.
    EventExact,
    /// A reduced or transformed product.
    Derived,
}

/// What the source can and cannot see (I1).
#[derive(Clone, Copy, Debug)]
pub struct Observation<'a> {
    pub counters: &'a [Counter<'a>],
    /// What it cannot observe, in words.
    pub blind_spots: &'a [&'a str],
}

/// A readable counter. Its hardware wraps at `2^bits`, or stops at `2^bits - 1` when it `saturates`; on the wire
/// the producer reports it cumulative since the boot began (`Evidence`).
#[derive(Clone, Copy, Debug)]
pub struct Counter<'a> {
    /// The id `Evidence::counter` carries; unique in the declaration, never 0.
    pub id: u16,
    /// A [`crate::cause`] code: shared registry or backend-local.
    pub cause: u16,
    pub name: &'a str,
    pub unit: Unit,
    pub bits: u8,
    pub saturates: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ClockContract<'a> {
    /// Nominal ticks per second; each `Packet` states the rate of its epoch.
    pub tick_hz: u32,
    /// What opens a new clock epoch (reset, restart, ...).
    pub epochs: &'a [&'a str],
    /// Bound on how late, in ticks, an event may be published after a later tick; `None` when there is no bound,
    /// and then the source sends no watermark.
    pub lateness: Option<u64>,
    /// Where host arrival stamps come from; `None` when there are none.
    pub host_stamps: Option<&'a str>,
}

#[derive(Clone, Copy, Debug)]
pub struct Facility<'a> {
    pub name: &'a str,
    /// How a change is confirmed: `Exact` read back, `Bounded` inferred by a declared method, `Unknown` never.
    pub confirm: Certainty,
    pub apply: Apply,
}

/// When a configuration change takes effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Apply {
    /// At one sequence barrier: no data is ambiguous.
    Atomic,
    /// Data between the attempt and the confirmation falls in a transition interval.
    Interval,
    /// Only while the stream is stopped.
    Stopped,
}

#[derive(Clone, Copy, Debug)]
pub struct Resources<'a> {
    /// Highest admitted rate, per second.
    pub max_rate: Option<(u64, Unit)>,
    /// `(algorithm, bytes)` of RAM or scratch each algorithm needs.
    pub scratch: &'a [(&'a str, u64)],
    pub bus: &'a str,
    /// Buffer ownership and cache-coherency rules, including every copy point (I11).
    pub memory: &'a str,
    /// Largest packet the source writes, in bytes, CRC included. The header needs `payload_len` before the payload,
    /// so a producer that streams (FPGA fabric) holds at most this much before it sends a packet. The transport
    /// enforces it ([`Resources::fits`]).
    pub max_packet: u32,
}

/// CRC coverage of the two high-rate kinds; every other record is always covered whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Integrity {
    // Header coverage describes legacy v1.0 packets; new v1.1 producers require Packet coverage.
    pub raw: Coverage,
    pub decoded: Coverage,
}

impl Resources<'_> {
    /// Whether a framed packet of `len` bytes, CRC included, is within `max_packet`. The transport checks it before
    /// decode: only it sees the frame, and the decoder and admission see one packet's bytes, not the bound.
    pub fn fits(&self, len: usize) -> bool {
        len <= self.max_packet as usize
    }
}

impl BackendContract<'_> {
    /// The digest every packet of the source carries (`Packet::contract`), so admission can tell that the producer
    /// runs the declaration its host links: FNV-1a (64-bit) over the walk `CONTRACT.md` defines. Left out: what a
    /// host fills at run time (`stream`, `boot`, `serial`) and the notes in words (`blind_spots`, `epochs`,
    /// `host_stamps`, `memory`), which change no byte's meaning. Every field is destructured, so a new one cannot be
    /// left out silently, and every enum is hashed by its fixed index, so reordering its variants changes nothing.
    pub fn digest(&self) -> u64 {
        let mut fnv = 0xCBF2_9CE4_8422_2325u64;
        self.walk(&mut |b| fnv = fnv1a(fnv, b));
        fnv
    }

    /// The bytes [`digest`](Self::digest) hashes, in order, handed to `out`: an archive stores them, so a reader can
    /// check a digest and rebuild what the declaration says without the producer's build.
    pub fn walk(&self, out: &mut dyn FnMut(&[u8])) {
        let mut h = Fnv(out);
        let Self { identity, acquisition, observation, clock, configuration, resources, integrity } = self;
        let Identity { stream: _, boot: _, sensor, serial: _, versions } = identity;
        h.str(sensor);
        h.len(versions.len());
        for (component, version) in *versions {
            h.str(component);
            h.str(version);
        }
        let Acquisition { boundary, format, preservation, aux } = acquisition;
        match boundary {
            Boundary::SensorWords => h.u(0),
            Boundary::ReceiverFrames => h.u(1),
            Boundary::FpgaOutput => h.u(2),
            Boundary::McuFiltered { ops } => {
                h.u(3);
                h.strs(ops);
            }
        }
        h.str(format);
        h.u(match preservation {
            Preservation::ByteExact => 0,
            Preservation::EventExact => 1,
            Preservation::Derived => 2,
        });
        h.len(aux.len());
        for AuxChannel { id, name, format } in *aux {
            h.u(*id as u64);
            h.str(name);
            h.str(format);
        }
        let Observation { counters, blind_spots: _ } = observation;
        h.len(counters.len());
        for Counter { id, cause, name, unit, bits, saturates } in *counters {
            h.u(*id as u64);
            h.u(*cause as u64);
            h.str(name);
            h.u(unit_index(*unit));
            h.u(*bits as u64);
            h.u(*saturates as u64);
        }
        let ClockContract { tick_hz, epochs: _, lateness, host_stamps: _ } = clock;
        h.u(*tick_hz as u64);
        h.opt(*lateness, |h, l| h.u(l));
        h.len(configuration.len());
        for Facility { name, confirm, apply } in *configuration {
            h.str(name);
            h.u(match confirm {
                Certainty::Exact => 0,
                Certainty::Bounded => 1,
                Certainty::Unknown => 2,
            });
            h.u(match apply {
                Apply::Atomic => 0,
                Apply::Interval => 1,
                Apply::Stopped => 2,
            });
        }
        let Resources { max_rate, scratch, bus, memory: _, max_packet } = resources;
        h.opt(*max_rate, |h, (rate, unit)| {
            h.u(rate);
            h.u(unit_index(unit));
        });
        h.len(scratch.len());
        for (algorithm, bytes) in *scratch {
            h.str(algorithm);
            h.u(*bytes);
        }
        h.str(bus);
        h.u(*max_packet as u64);
        let Integrity { raw, decoded } = integrity;
        for c in [raw, decoded] {
            h.u(match c {
                Coverage::Header => 0,
                Coverage::Packet => 1,
            });
        }
    }
}

/// FNV-1a (64-bit) of `b`, continuing from `h` (the offset basis 0xCBF29CE484222325 to start).
pub fn fnv1a(mut h: u64, b: &[u8]) -> u64 {
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x0100_0000_01B3);
    }
    h
}

fn unit_index(u: Unit) -> u64 {
    match u {
        Unit::Events => 0,
        Unit::Words => 1,
        Unit::Bytes => 2,
        Unit::Frames => 3,
        Unit::Packets => 4,
    }
}

struct Fnv<'o>(&'o mut dyn FnMut(&[u8]));

impl Fnv<'_> {
    fn bytes(&mut self, b: &[u8]) {
        (self.0)(b);
    }
    fn u(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn len(&mut self, n: usize) {
        self.u(n as u64);
    }
    fn str(&mut self, s: &str) {
        self.len(s.len());
        self.bytes(s.as_bytes());
    }
    fn strs(&mut self, s: &[&str]) {
        self.len(s.len());
        s.iter().for_each(|x| self.str(x));
    }
    fn opt<T>(&mut self, v: Option<T>, f: impl FnOnce(&mut Self, T)) {
        match v {
            None => self.u(0),
            Some(x) => {
                self.u(1);
                f(self, x);
            }
        }
    }
}
