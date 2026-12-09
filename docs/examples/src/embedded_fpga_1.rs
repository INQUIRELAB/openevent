//! A device side and a host side that share nothing but bytes. The device side uses only the portable crates
//! (`unievent-evt`, `unievent-core`, `unievent-filter-k`, `unievent-contract`): it decodes EVT 2.1 words into a
//! buffer it owns, filters them with state it owns, and frames each batch as a contract packet in a buffer it owns.
//! The host side decodes each packet as a zero-copy view and admits it against the device's declaration.
//!
//! The program itself runs on a host: it reads the input file with std and keeps the "link" in a Vec.
//!
//! usage: embedded_fpga_1 <genx320.raw>   (for example crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw)

use unievent_contract::{
    cause, Acquisition, Admission, BackendContract, Boundary, ClockContract, ClockReason, Counter, Coverage, Evidence, Extensions,
    Identity, Integrity, Observation, Packet, Preservation, Record, Resources, Tail, Verdict,
};
use unievent_core::count::Count;
use unievent_core::{AosBatch, BootId, ClockEpochId, ConfigEpochId, ConfigRef, EventCD, StreamId, Unit};
use unievent_evt::{Decoder, Evt21Decoder, TimeBase};
use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};

/// The whole GenX320 array.
const ROI: Roi = Roi { x: 0, y: 0, width: 320, height: 320 };
/// Filter state for the ROI with 16-bit ticks: per-pixel last ticks plus validity bits.
const STATE_LEN: usize = match Filter::<u16>::state_len(ROI) {
    Some(n) => n,
    None => panic!("ROI too large for this target"),
};
/// Events per delivery: `AosBatch` delivers at most `buffer length - 1` events.
const BATCH: usize = 95;
/// One packet: 80-byte header, one counter entry, up to BATCH events of 16 bytes, CRC.
const MAX_PACKET: usize = 80 + 16 + 16 * BATCH + 4;

const FILTERED: u16 = 1;
const COUNTERS: [Counter<'static>; 1] =
    [Counter { id: FILTERED, cause: cause::FILTERED, name: "events the background-activity filter removed", unit: Unit::Events, bits: 64, saturates: false }];

/// The device's declaration: a `static`, no allocation. The host links the same one.
static DEVICE: BackendContract<'static> = BackendContract {
    identity: Identity { stream: StreamId(7), boot: BootId(1), sensor: "GenX320", serial: None, versions: &[] },
    acquisition: Acquisition { boundary: Boundary::McuFiltered { ops: &["baf"] }, format: "EventCD", preservation: Preservation::Derived, aux: &[] },
    observation: Observation { counters: &COUNTERS, blind_spots: &["words before the first TIME_HIGH of the stream are dropped uncounted on the wire"] },
    clock: ClockContract { tick_hz: 1_000_000, epochs: &["boot"], lateness: None, host_stamps: None },
    configuration: &[],
    resources: Resources { max_rate: None, scratch: &[("baf", (STATE_LEN * 2) as u64)], bus: "any byte link", memory: "every buffer is the caller's", max_packet: MAX_PACKET as u32 },
    integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
};

/// The header fields every packet of this device shares.
fn header<'a>(seq: u64, record: Record<'a>) -> Packet<'a> {
    Packet {
        stream: DEVICE.identity.stream,
        boot: DEVICE.identity.boot,
        contract: DEVICE.digest(),
        seq,
        clock_epoch: ClockEpochId(1),
        tick_hz: 1_000_000,
        ticks: None,
        config: ConfigRef::Transition(ConfigEpochId(0)),
        coverage: Coverage::Packet,
        evidence: (&[][..]).into(),
        extensions: Extensions::NONE,
        record,
    }
}

struct DeviceReport {
    decoded: u64,
    kept: u64,
    removed: u64,
    filter: unievent_filter_k::Counts,
    before_time_base: u64,
}

/// The device side. Every buffer it uses is declared here, with a size fixed at compile time.
fn device(words: &[u8], dma_chunk: usize, link: &mut Vec<Vec<u8>>) -> DeviceReport {
    let mut state = [0u16; STATE_LEN];
    let cfg = Config { roi: ROI, mask: None, baf: Some(Baf { neighbourhood: Neighbourhood::Block, min_support: 1, window: Window::Fixed { dt: 10_000 } }) };
    let mut filter = Filter::new(cfg, &mut state).expect("valid filter configuration");
    let mut decoder = Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute);
    let mut out = [0u8; MAX_PACKET];
    let send = |p: &Packet, out: &mut [u8; MAX_PACKET], link: &mut Vec<Vec<u8>>| {
        let n = p.encode(out).expect("the packet fits its buffer");
        link.push(out[..n].to_vec()); // the transport: a UART, SPI, USB or DMA ring on a real device
    };

    let mut seq = 1;
    send(&header(seq, Record::Clock { wrap_bits: 34, reason: ClockReason::Declared }), &mut out, link);

    let (mut decoded, mut kept_total) = (0u64, 0u64);
    let mut events = [EventCD::default(); BATCH + 1];
    {
        let mut kept = [EventCD::default(); BATCH];
        let mut keep = [false; BATCH];
        let mut sink = AosBatch::with_buffer(
            |batch: &[EventCD]| {
                decoded += batch.len() as u64;
                filter.run(batch, &mut keep[..batch.len()]).expect("keep buffer holds the batch");
                let mut n = 0;
                for (e, _) in batch.iter().zip(&keep).filter(|(_, k)| **k) {
                    kept[n] = *e;
                    n += 1;
                }
                kept_total += n as u64;
                if n == 0 {
                    return;
                }
                let removed = filter.counts().excluded();
                let reading = [Evidence { counter: FILTERED, cause: cause::FILTERED, unit: Unit::Events, value: Some(removed), saturated: false, wrapped: false }];
                let (lo, hi) = kept[..n].iter().fold((u64::MAX, 0), |(lo, hi), e| (lo.min(e.t as u64), hi.max(e.t as u64)));
                seq += 1;
                let p = Packet { ticks: Some((lo, hi)), evidence: (&reading[..]).into(), ..header(seq, Record::Decoded((&kept[..n]).into())) };
                send(&p, &mut out, link);
            },
            &mut events[..],
        );
        for chunk in words.chunks(dma_chunk) {
            decoder.decode(chunk, &mut sink);
        }
    }

    // End carries the last reading, so the host sees the final count even if no event followed it.
    let removed = filter.counts().excluded();
    let reading = [Evidence { counter: FILTERED, cause: cause::FILTERED, unit: Unit::Events, value: Some(removed), saturated: false, wrapped: false }];
    let left = (words.len() % 8) as u64; // a partial word at the end: possibly a cut
    let tail = if left == 0 { Tail::Complete } else { Tail::Uncertain(Count::between(Unit::Bytes, 0, left).expect("0 <= left")) };
    seq += 1;
    let end = Packet { evidence: (&reading[..]).into(), ..header(seq, Record::End { last_committed_seq: seq - 1, tail }) };
    send(&end, &mut out, link);
    DeviceReport { decoded, kept: kept_total, removed, filter: filter.counts(), before_time_base: decoder.counters().events_before_base }
}

/// The host side: decode, then admit in arrival order. Returns the events received and the last filter reading.
fn host(link: &[Vec<u8>], declaration: &BackendContract) -> (u64, Option<u64>, Vec<String>) {
    let mut admission = Admission::new(declaration);
    let (mut events, mut removed, mut notes) = (0u64, None, Vec::new());
    for bytes in link {
        let p = match Packet::decode(bytes) {
            Ok(p) => p,
            Err(e) => {
                notes.push(format!("decode refused: {e:?}"));
                continue;
            }
        };
        match admission.admit(&p) {
            Verdict::Admitted { lost: None, .. } => {}
            Verdict::Admitted { lost: Some((a, b)), .. } => notes.push(format!("seq {}: admitted, seqs {a}..={b} lost before it", p.seq)),
            Verdict::Refused(v) => {
                notes.push(format!("seq {}: refused, {v:?}", p.seq));
                continue;
            }
        }
        if let Record::Decoded(e) = p.record {
            events += e.len() as u64;
        }
        if let Some(r) = p.evidence.iter().find(|r| r.counter == FILTERED) {
            removed = r.value;
        }
        if let Record::End { tail, .. } = p.record {
            notes.push(format!("seq {}: End, tail {tail:?}", p.seq));
        }
    }
    (events, removed, notes)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: embedded_fpga_1 <genx320.raw>")?;
    let file = std::fs::read(&path)?;
    let header_bytes = unievent_raw::RawHeader::read(&mut &file[..])?.header_bytes as usize;
    let words = &file[header_bytes..];

    println!("memory the device side holds:");
    println!("  decoder state     {:>7} bytes (Evt21Decoder)", std::mem::size_of::<Evt21Decoder>());
    println!("  filter state      {:>7} bytes ({STATE_LEN} x u16)", STATE_LEN * 2);
    println!("  event buffers     {:>7} bytes", std::mem::size_of::<EventCD>() * (2 * BATCH + 1));
    println!("  packet buffer     {:>7} bytes", MAX_PACKET);
    println!("  host admission    {:>7} bytes (Admission)", std::mem::size_of::<Admission>());
    println!("declaration digest  {:#018x}", DEVICE.digest());
    println!();

    let mut link = Vec::new();
    let d = device(words, 4096, &mut link);
    let wire: usize = link.iter().map(Vec::len).sum();
    println!("device: {} words in, {} events decoded, {} kept, {} removed by the filter, {} before the first TIME_HIGH", words.len() / 8, d.decoded, d.kept, d.removed, d.before_time_base);
    println!("        filter: {} without support, {} without support but uncertain (their window reaches before the first event)", d.filter.unsupported, d.filter.unsupported_uncertain);
    println!("link:   {} packets, {wire} bytes", link.len());

    let (events, removed, notes) = host(&link, &DEVICE);
    println!("host:   {events} events admitted, filter reading {removed:?}, kept + removed = {}", events + removed.unwrap_or(0));
    for n in &notes {
        println!("        {n}");
    }

    println!();
    println!("damage on the link:");
    let mut lossy = link.clone();
    lossy.remove(3);
    for n in host(&lossy, &DEVICE).2.iter().filter(|n| !n.contains("End")) {
        println!("  packet 4 dropped:         {n}");
    }
    let mut flipped = link.clone();
    let b = &mut flipped[3];
    let at = b.len() - 10;
    b[at] ^= 0x01;
    for n in host(&flipped[..5], &DEVICE).2 {
        println!("  one payload bit flipped:  {n}");
    }
    let mut repeated = link[..4].to_vec();
    repeated.push(link[3].clone());
    for n in host(&repeated, &DEVICE).2 {
        println!("  packet 4 sent twice:      {n}");
    }
    let other = BackendContract { resources: Resources { max_packet: 4096, ..DEVICE.resources }, ..DEVICE };
    for n in host(&link[..2], &other).2 {
        println!("  host links another build: {n}");
    }
    Ok(())
}
