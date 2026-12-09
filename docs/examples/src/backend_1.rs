//! A minimal backend: it publishes a byte buffer in 64-byte RawPackets, then End.
//! The harness certifies it against a truth computed from the buffer alone,
//! then refuses a copy of it with one planted defect.

use std::io;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;
use unievent_backend::harness::{certify_process, Expected, Plan, ProcessJob, Request, Truth};
#[cfg(not(feature = "test-seams"))]
use unievent_backend::harness::certify_worker;
use unievent_backend::{framed, Backend, Control, NoControl, Poll, Tap};
use unievent_contract::{
    Acquisition, BackendContract, Boundary, ClockContract, Coverage, Extension, Extensions, Identity, Integrity,
    Observation, Packet, Preservation, Record, Resources, Tail,
};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};

const CHUNK: usize = 64;

enum Phase {
    Data,
    End,
    Done,
    Failed,
}

struct Chunks<'a> {
    bytes: &'a [u8],
    decl: BackendContract<'a>,
    seq: u64,
    at: usize,
    phase: Phase,
    tap: Tap,
    frame: Vec<u8>,
    /// The planted defect: flip one bit of the third chunk.
    lie: bool,
}

impl<'a> Chunks<'a> {
    fn new(bytes: &'a [u8], tap: Tap, lie: bool) -> Self {
        let decl = BackendContract {
            identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "example", serial: None, versions: &[] },
            acquisition: Acquisition {
                boundary: Boundary::SensorWords,
                format: "bytes",
                preservation: Preservation::ByteExact,
                aux: &[],
            },
            observation: Observation { counters: &[], blind_spots: &["nothing before the buffer"] },
            clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
            configuration: &[],
            resources: Resources {
                max_rate: None,
                scratch: &[],
                bus: "memory",
                memory: "each packet is framed into one buffer, lent until the next poll",
                max_packet: 256,
            },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        };
        Chunks { bytes, decl, seq: 0, at: 0, phase: Phase::Data, tap, frame: Vec::new(), lie }
    }

    fn packet<'p>(&self, record: Record<'p>, extensions: Extensions<'p>) -> Packet<'p> {
        Packet {
            stream: self.decl.identity.stream,
            boot: self.decl.identity.boot,
            contract: self.decl.digest(),
            seq: self.seq,
            clock_epoch: ClockEpochId(0),
            tick_hz: 0,
            ticks: None,
            config: ConfigRef::Transition(ConfigEpochId(0)),
            coverage: Coverage::Packet,
            evidence: (&[][..]).into(),
            extensions,
            record,
        }
    }
}

impl<'a> Backend<'a> for Chunks<'a> {
    fn contract(&self) -> BackendContract<'a> {
        self.decl
    }

    fn poll(&mut self, _deadline: Instant) -> io::Result<Poll<'_>> {
        match self.phase {
            Phase::Done => Ok(Poll::Ended),
            Phase::Failed => Err(io::Error::new(io::ErrorKind::BrokenPipe, "failed; restart")),
            Phase::End => {
                self.phase = Phase::Done;
                self.seq += 1;
                let end = Record::End { last_committed_seq: self.seq - 1, tail: Tail::Complete };
                Ok(Poll::Packet(self.packet(end, Extensions::NONE)))
            }
            Phase::Data => {
                let (start, end) = (self.at, (self.at + CHUNK).min(self.bytes.len()));
                // Every byte read is reported through the tap first. A failed report fails the boot.
                if let Err(e) = self.tap.read((end - start) as u64) {
                    self.phase = Phase::Failed;
                    return Err(e);
                }
                self.at = end;
                if self.at == self.bytes.len() {
                    self.phase = Phase::End;
                }
                self.seq += 1;
                let mut chunk = self.bytes[start..end].to_vec();
                if self.lie && start == 2 * CHUNK {
                    chunk[0] ^= 1;
                }
                let offset = (start as u64).to_le_bytes();
                let ext = [Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &offset }];
                let p = self.packet(Record::RawPacket(&chunk), ext[..].into());
                framed(&mut self.frame, &p).map(Poll::Packet)
            }
        }
    }

    fn control(&self) -> Arc<dyn Control> {
        Arc::new(NoControl)
    }

    fn stop(&mut self) {
        // Nothing is read ahead, so End can follow at once.
        if let Phase::Data = self.phase {
            self.phase = Phase::End;
        }
    }

    fn restart(&mut self) -> io::Result<()> {
        self.decl.identity.boot = BootId(self.decl.identity.boot.0 + 1);
        (self.seq, self.at, self.phase) = (0, 0, Phase::Data);
        Ok(())
    }
}

/// What a run must carry, from the buffer alone: its first `units` bytes, or all of them.
struct BufferTruth<'a>(&'a [u8]);

impl Truth for BufferTruth<'_> {
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String> {
        if let Some(r) = requests.first() {
            return Err(format!("no facility {:?}", r.facility));
        }
        let n = units.map_or(self.0.len(), |u| u as usize);
        let bytes = self.0.get(..n).ok_or("read past the buffer")?.to_vec();
        Ok(Expected { bytes, ..Expected::default() })
    }
}

fn main() {
    // Enter the child mode before opening a device or constructing the backend.
    if std::env::args().nth(1).as_deref() == Some("--certify-worker") {
        let job = |checker: &unievent_backend::harness::Checker, input: &[u8]| {
            let (&flag, data) = input.split_first().ok_or("worker input is empty")?;
            let lie = match flag {
                0 => false,
                1 => true,
                _ => return Err("invalid planted-defect flag".into()),
            };
            checker.check(|tap: Tap| Chunks::new(data, tap, lie), &BufferTruth(data))
        };
        #[cfg(feature = "test-seams")]
        {
            let now = Instant::now();
            unievent_backend::harness::certify_worker_with_clock(Arc::new(move || now), job);
        }
        #[cfg(not(feature = "test-seams"))]
        certify_worker(job);
    }
    let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
    for lie in [false, true] {
        // A fresh executable cannot borrow the parent's buffer: send explicit bytes.
        let mut input = vec![u8::from(lie)];
        input.extend_from_slice(&data);
        let mut command = Command::new(std::env::current_exe().expect("example executable"));
        command.arg("--certify-worker");
        let job = ProcessJob::new(command, input);
        #[cfg(feature = "test-seams")]
        let job = {
            let now = Instant::now();
            job.with_clock(Arc::new(move || now))
        };
        let r = certify_process(Plan::default(), job);
        println!("{}: {r:?}", if lie { "planted defect" } else { "honest backend" });
    }
}
