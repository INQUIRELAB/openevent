//! Write a recording with the SDK's recorder, damage it, and recover it: a record that comes back is a record that was
//! written (CRC-protected formats are out of reach of byte mutation, so the file is built valid and damaged by hand).
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::collections::HashMap;
use std::io;
use unievent_contract::*;
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
use unievent_fuzz::ctl;
use unievent_record::{recover, CloseReason, Level, Mode, Probe, Recorder, Settings};

struct Fast;
impl Probe for Fast {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> {
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Cursor<'a>(&'a [u8]);
impl Cursor<'_> {
    fn u8(&mut self) -> u8 {
        let (b, rest) = self.0.split_first().map_or((0, self.0), |(b, r)| (*b, r));
        self.0 = rest;
        b
    }
    fn u16(&mut self) -> usize {
        self.u8() as usize | (self.u8() as usize) << 8
    }
    fn take(&mut self, n: usize) -> &[u8] {
        let (a, b) = self.0.split_at(n.min(self.0.len()));
        self.0 = b;
        a
    }
}

fn build(c: &mut Cursor) -> Option<Vec<u8>> {
    let flags = c.u8();
    let format = if flags & 1 == 0 { "opaque" } else { "EVT21" };
    let d = BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "sensor", serial: None, versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format, preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: None, scratch: &[], bus: "test", memory: "owned", max_packet: 4096 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    };
    let mut settings = Settings { level: if flags & 2 == 0 { Level::Close } else { Level::Chunk }, ..Settings::default() };
    settings.chunk_raw_bytes = [64, 300, 4096, 1 << 20][(flags >> 2) as usize & 3];
    settings.zstd_level = 1 + (flags >> 4) as i32 % 4;
    settings.storage.probe_bytes = 4096;
    settings.storage.frame_ceiling = 1;
    settings.storage.byte_ceiling = 1;
    settings.storage.evidence_ceiling = 0;
    let mut r = Recorder::open(Vec::new(), settings, &mut Fast, [flags; 16], 0, 0).ok()?;
    r.source(&d, 0).ok()?;
    let (mut seq, mut ended, mut t) = (0u64, false, 1u64);
    for _ in 0..c.u8() % 24 {
        let op = c.u8();
        t += 1;
        let result = match op % 8 {
            0..=3 | 4 | 7 if ended => Ok(0),
            0..=3 => {
                seq += 1;
                let n = c.u16() % 300;
                let payload = c.take(n).to_vec();
                packet(&mut r, &d, seq, Record::RawPacket(&payload), t)
            }
            4 => packet(&mut r, &d, seq, Record::Progress(Progress::Heartbeat), t),
            5 => {
                let n = c.u16() % 200;
                let frame = c.take(n).to_vec();
                r.refused(1, 1 + op as u16, &frame, t)
            }
            6 if !ended => r.termination(1, 1, seq, "watchdog", t),
            6 => Ok(0),
            _ => {
                seq += 1;
                ended = true;
                packet(&mut r, &d, seq, Record::End { last_committed_seq: seq - 1, tail: StreamTail::Complete }, t)
            }
        };
        result.ok()?;
    }
    let reason = [CloseReason::Stop, CloseReason::Failed, CloseReason::SourceEnd][c.u8() as usize % 3];
    let (bytes, _) = r.close(reason, t + 1).ok()?;
    Some(bytes)
}

fn packet(r: &mut Recorder<Vec<u8>>, d: &BackendContract, seq: u64, record: Record, t: u64) -> io::Result<u64> {
    let p = Packet {
        stream: d.identity.stream,
        boot: d.identity.boot,
        contract: d.digest(),
        seq,
        clock_epoch: ClockEpochId(0),
        tick_hz: 0,
        ticks: None,
        config: ConfigRef::Transition(ConfigEpochId(0)),
        coverage: Coverage::Packet,
        evidence: Entries::from(&[][..]),
        extensions: Extensions::from(&[][..]),
        record,
    };
    let mut wire = vec![0u8; 4096];
    let n = p.encode(&mut wire).map_err(|e| io::Error::other(format!("{e:?}")))?;
    r.packet(&wire[..n], t).map_err(io::Error::from)
}

fn damage(c: &mut Cursor, bytes: &mut Vec<u8>) {
    for _ in 0..c.u8() % 4 {
        if bytes.is_empty() {
            return;
        }
        let at = c.u16() * 7 % bytes.len();
        match c.u8() % 6 {
            0 => bytes[at] ^= 1 << (c.u8() % 8),
            1 => bytes[at] = c.u8(),
            2 => bytes.truncate(at),
            3 => {
                let end = (at + c.u8() as usize).min(bytes.len());
                bytes.drain(at..end);
            }
            4 => {
                let end = (at + c.u8() as usize).min(bytes.len());
                let copy = bytes[at..end].to_vec();
                bytes.splice(at..at, copy);
            }
            _ => {
                let n = c.u8() as usize % 32;
                let junk: Vec<u8> = (0..n).map(|_| c.u8()).collect();
                bytes.splice(at..at, junk);
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let mut c = Cursor(data);
    let Some(archive) = build(&mut c) else { return };
    let whole = recover(&archive, Mode::Strict, &[], &[]).expect("an archive the recorder closed must recover strictly");
    let written: HashMap<u64, _> = whole.records.iter().map(|r| (r.ord, r)).collect();
    assert_eq!(whole.k as usize, whole.records.len());
    for mode in [Mode::PointInTime, Mode::Salvage] {
        let again = recover(&archive, mode, &[], &[]).unwrap();
        assert_eq!(again.records, whole.records, "{mode:?} of an undamaged archive differs from its strict read");
    }

    let mut bad = archive.clone();
    damage(&mut c, &mut bad);
    for mode in [Mode::Strict, Mode::PointInTime, Mode::Salvage] {
        let Ok(got) = recover(&bad, mode, &[], &[]) else { continue };
        for rec in &got.records {
            let orig = written.get(&rec.ord).unwrap_or_else(|| panic!("{mode:?} returned ord {} that was never written", rec.ord));
            assert_eq!((&rec.topic, rec.arrival_ns, &rec.body), (&orig.topic, orig.arrival_ns, &orig.body), "{mode:?} returned ord {} differently from what was written", rec.ord);
        }
    }
});
