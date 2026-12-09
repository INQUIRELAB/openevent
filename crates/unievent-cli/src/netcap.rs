//! `event-vision-sdk capture --source URL` and `event-vision-sdk send`: any live source that is not the GenX320 runs through the same
//! session, one lossless lane, recording spool and loss ledger. The source's sequence-gap readings become exact
//! `SequenceGap` records; its break readings clear the decoder's time base before the packet's bytes.
//! `--out -` keeps the spool and discards the bytes (a long proof that should not fill a disk).

use std::io::Write;
use std::net::SocketAddr;
use std::time::{Duration, Instant};
use unievent_backend_net::send::{send, Block, SendOptions};
use unievent_backend_net::source::{BREAKS, COUNTER_SLOTS, FLOORED, GAP_EVENTS, GAP_PACKETS, INCONSISTENT, MALFORMED, MAX_PACKET, RAISED, RESTARTED, STALE};
use unievent_backend_net::wire::CountSink;
use unievent_backend_net::{NetSource, Options, Stall, Transport, Wire};
use unievent_contract::Record;
use unievent_core::Geometry;
use unievent_evidence::{Cause, Count, Declaration, LossLedger, LossRecord, Spans, Stage, Unit};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_session::{Builder, Item, Lane, Policy, RecvError};

type R = Result<(), Box<dyn std::error::Error>>;

const SCHEMES: [&str; 4] = ["udp://", "tcp://", "aestream://", "ros2-dvs://"];

pub(crate) fn wants(args: &[String]) -> bool {
    args.first().is_some_and(|c| c == "send") || (args.first().is_some_and(|c| c == "capture") && args.windows(2).any(|w| w[0] == "--source" && SCHEMES.iter().any(|s| w[1].starts_with(s))))
}

pub(crate) fn run(args: &[String]) -> R {
    if args[0] == "send" {
        return run_send(&args[1..]);
    }
    run_capture(&args[1..])
}

fn pairs(args: &[String]) -> Result<Vec<(&str, &str)>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--loop" {
            out.push(("--loop", ""));
            i += 1;
            continue;
        }
        let v = args.get(i + 1).filter(|v| !v.starts_with("--") || *v == "-").ok_or_else(|| crate::usage_error(format!("{} needs a value", args[i])))?;
        out.push((args[i].as_str(), v.as_str()));
        i += 2;
    }
    Ok(out)
}

fn get<'a>(o: &[(&str, &'a str)], k: &str) -> Option<&'a str> {
    o.iter().rev().find(|p| p.0 == k).map(|p| p.1)
}

fn num(o: &[(&str, &str)], k: &str, default: f64) -> Result<f64, Box<dyn std::error::Error>> {
    get(o, k).map_or(Ok(default), |v| v.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(|| crate::usage_error(format!("{k} needs a finite nonnegative number"))))
}

fn format_arg(o: &[(&str, &str)]) -> Result<EvtFormat, Box<dyn std::error::Error>> {
    match get(o, "--format").unwrap_or("evt21").to_ascii_lowercase().as_str() {
        "evt21" | "evt2.1" => Ok(EvtFormat::Evt21),
        "evt2" => Ok(EvtFormat::Evt2),
        "evt3" => Ok(EvtFormat::Evt3),
        f => Err(crate::usage_error(format!("--format {f}: one of evt21, evt2, evt3"))),
    }
}

/// A ROS 2 `dvs_msgs/msg/EventArray` datagram through the bag readers' decoder.
pub(crate) fn ros2_dvs(b: &[u8], out: &mut Vec<(u16, u16, u8, i64)>) -> Result<(), String> {
    unievent_datasets::ros2_event_array(b, &mut |x, y, p, t| out.push((x, y, p, t))).map(|_| ())
}

/// `udp://HOST:PORT`, `tcp://HOST:PORT`, `aestream://HOST:PORT` or `ros2-dvs://HOST:PORT` (both UDP).
fn url(s: &str) -> Result<(Transport, bool, SocketAddr), Box<dyn std::error::Error>> {
    let (scheme, rest) = s.split_once("://").ok_or_else(|| crate::usage_error(format!("{s}: expected udp://, tcp:// or aestream://HOST:PORT")))?;
    let addr: SocketAddr = std::net::ToSocketAddrs::to_socket_addrs(rest)?.next().ok_or_else(|| crate::usage_error(format!("{rest}: no address")))?;
    match scheme {
        "udp" => Ok((Transport::Udp, false, addr)),
        "tcp" => Ok((Transport::Tcp, false, addr)),
        "aestream" | "ros2-dvs" => Ok((Transport::Udp, true, addr)),
        _ => Err(crate::usage_error(format!("{scheme}://: expected udp, tcp or aestream"))),
    }
}

fn run_send(args: &[String]) -> R {
    let o = pairs(args)?;
    let (transport, ae, to) = url(get(&o, "--to").ok_or_else(|| crate::usage_error("send needs --to udp://|tcp://HOST:PORT"))?)?;
    if ae {
        return Err(crate::usage_error("send speaks our framing; AEStream senders are AEStream's own"));
    }
    let block = match (get(&o, "--file"), get(&o, "--synthetic")) {
        (Some(f), None) => {
            let bytes = std::fs::read(f)?;
            let mut r: &[u8] = &bytes;
            let header = unievent_raw::RawHeader::read(&mut r)?;
            let spec = header.format_spec().map_err(|e| format!("{f}: {e:?}"))?;
            if spec.word_order != WordOrder::Native {
                return Err(format!("{f}: legacy word order is not sent").into());
            }
            Block::from_words(spec.format, spec.geometry, &bytes[header.header_bytes as usize..], unievent_backend_net::wire::MAX_PAYLOAD)
        }
        (None, Some(n)) => {
            let n: u64 = n.parse().map_err(|_| crate::usage_error("--synthetic needs an event count per pass"))?;
            Block::synthetic(n, num(&o, "--span-us", 65_536.0)? as u64, 1)?
        }
        _ => return Err(crate::usage_error("send needs one of --file RAW or --synthetic EVENTS")),
    };
    let so = SendOptions {
        to,
        transport,
        rate: num(&o, "--rate", 0.0)?,
        secs: num(&o, "--secs", f64::INFINITY.min(1e12))?,
        looped: get(&o, "--loop").is_some(),
        queue: num(&o, "--queue", 512.0)? as usize,
        drop_seqs: (0, 0),
    };
    let r = send(&block, &so)?;
    let json = r.to_json();
    println!("{json}");
    if let Some(p) = get(&o, "--report") {
        std::fs::write(p, json + "\n")?;
    }
    Ok(())
}

fn rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse().ok())
    }).unwrap_or(0)
}

struct Decode {
    d: AnyDecoder,
}

impl Decode {
    fn new(format: EvtFormat, geometry: Geometry) -> Self {
        Decode { d: AnyDecoder::new(format, Some(geometry), WordOrder::Native, TimeBase::Absolute) }
    }
    fn gap(&mut self) {
        if let AnyDecoder::Evt21(d) = &mut self.d {
            d.gap();
        }
    }
}

fn run_capture(args: &[String]) -> R {
    let o = pairs(args)?;
    let (transport, ae, bind) = url(get(&o, "--source").ok_or_else(|| crate::usage_error("capture needs --source URL"))?)?;
    let format = if ae { EvtFormat::Evt21 } else { format_arg(&o)? };
    let secs = num(&o, "--secs", 0.0)?;
    let out = get(&o, "--out").ok_or_else(|| crate::usage_error("capture --source needs --out FILE (or - to discard)"))?;
    let ros2 = get(&o, "--source").is_some_and(|s| s.starts_with("ros2-dvs://"));
    let wire = match (ae, ros2) {
        (_, true) => Wire::Messages("ROS 2 dvs_msgs/msg/EventArray", ros2_dvs),
        (true, false) => Wire::AeStream,
        _ => Wire::Ours(format),
    };
    let mut opts = Options::new(transport, bind, wire);
    opts.reorder = num(&o, "--reorder", opts.reorder as f64)? as usize;
    opts.queue = num(&o, "--queue", opts.queue as f64)?.max(1.0) as usize;
    if let Some(at) = get(&o, "--plant-stall-at-secs") {
        let at: f64 = at.parse().map_err(|_| crate::usage_error("--plant-stall-at-secs needs seconds"))?;
        opts.stall = Some(Stall { at: Duration::from_secs_f64(at), len: Duration::from_secs_f64(num(&o, "--plant-stall-ms", 5000.0)? / 1000.0) });
    }
    let geometry = opts.geometry;
    let budget = (num(&o, "--memory-mb", 300.0)? * 1e6) as usize;
    let cfg = crate::live::live_config(1024, MAX_PACKET as usize);
    let held = opts.buffer_bytes() + cfg.slots * cfg.slot_bytes;
    let spool_bytes = budget.saturating_sub(held);
    if spool_bytes < 16 << 20 {
        return Err(crate::usage_error(format!("--memory-mb {}: the receiver and session buffers hold {} MB, which leaves {} MB of the buffer-capacity budget for the recording spool (at least 17 MB is needed); raise --memory-mb or lower --queue and --reorder", budget / 1_000_000, held / 1_000_000, spool_bytes / 1_000_000)));
    }
    let source = NetSource::bind(opts)?;
    let observable = source.loss_observable();
    eprintln!("listening on {}", source.local_addr());
    let header = format!("% format {};height={};width={}\n% sensor_name network\n% recorder event-vision-sdk {}\n% end\n", format.header_name(), geometry.height, geometry.width, env!("CARGO_PKG_VERSION"));
    let mut file = if out == "-" { None } else { Some(crate::live::RecordingOutput::create(out)?) };
    if let Some(f) = file.as_mut() {
        f.write_all(header.as_bytes())?;
    }
    let mut spool = crate::live::Spool::start(Sinkable(file), spool_bytes)?.with_wait(crate::live::SPOOL_WAIT);

    let mut builder = Builder::new(cfg).map_err(|e| format!("session: {e:?}"))?;
    let lane = builder.subscribe("cli", Lane { credits: crate::live::live_credits(1024), control: 8, policy: Policy::Required { fail: true } }).map_err(|e| format!("session: {e:?}"))?;
    let not_observed: Vec<&'static str> = unievent_backend::Backend::contract(&source).observation.blind_spots.to_vec();
    let session = builder.start(source);

    let rss_log = get(&o, "--rss-log");
    let mut rss_file = rss_log.map(std::fs::File::create).transpose()?;
    if let Some(f) = rss_file.as_mut() {
        writeln!(f, "elapsed_s rss_kb events_decoded gap_events")?;
    }
    let mut dec = Decode::new(format, geometry);
    let mut count = CountSink::default();
    let mut ledger = LossLedger::new();
    let mut seen = [0u64; COUNTER_SLOTS];
    let (mut raw, mut bytes, mut lane_lost, mut uncertain, mut source_end) = (0u64, 0u64, 0u64, None::<u64>, None);
    let (mut werr, mut unwritten) = (None::<std::io::Error>, 0u64);
    let mut gaps: Vec<(f64, u64, u64)> = Vec::new();
    let (mut gap_records, mut gap_packets, mut gap_events) = (0u64, 0u64, 0u64);
    let t0 = Instant::now();
    let mut next_sample = Duration::ZERO;
    let mut rss_max = 0u64;
    let mut stopped = false;
    let ended = loop {
        let el = t0.elapsed();
        if el >= next_sample {
            let r = rss_kb();
            rss_max = rss_max.max(r);
            if let Some(f) = rss_file.as_mut() {
                writeln!(f, "{:.1} {r} {} {}", el.as_secs_f64(), count.0, seen[GAP_EVENTS as usize])?;
                f.flush()?;
            }
            next_sample += Duration::from_secs(10);
        }
        if !stopped && secs > 0.0 && el.as_secs_f64() >= secs {
            session.stop();
            stopped = true;
        }
        let item = match lane.recv(Duration::from_millis(50)) {
            Ok(it) => it,
            Err(RecvError::Timeout) => continue,
            Err(_) => break None,
        };
        match item {
            Item::Packet(d) => {
                let go = d.with(|p| {
                    let mut gap = false;
                    let mut rise = [0u64; COUNTER_SLOTS];
                    for e in p.evidence.iter() {
                        let (i, v) = (e.counter as usize, e.value.unwrap_or(0));
                        if i < seen.len() && v > seen[i] {
                            rise[i] = v - seen[i];
                            seen[i] = v;
                        }
                    }
                    if rise[GAP_PACKETS as usize] > 0 || rise[GAP_EVENTS as usize] > 0 {
                        gap_records += 1;
                        gap_packets += rise[GAP_PACKETS as usize];
                        gap_events += rise[GAP_EVENTS as usize];
                        if gaps.len() < GAPS_LISTED {
                            gaps.push((t0.elapsed().as_secs_f64(), rise[GAP_PACKETS as usize], rise[GAP_EVENTS as usize]));
                        }
                    }
                    gap |= rise[BREAKS as usize] > 0;
                    if let Record::End { last_committed_seq, tail } = p.record {
                        source_end = Some((last_committed_seq, tail));
                    }
                    let Record::RawPacket(b) = p.record else { return true };
                    if gap {
                        dec.gap();
                    }
                    raw += 1;
                    bytes += b.len() as u64;
                    dec.d.decode(b, &mut count);
                    crate::live::record_payload_or_stop(Some(&mut spool), b, &mut werr, &mut unwritten, || session.stop())
                });
                if !go {
                    break None;
                }
            }
            Item::Lost { first, last, .. } => {
                lane_lost += last - first + 1;
                dec.gap();
            }
            Item::Skipped { lost, .. } => {
                lane_lost += lost;
                dec.gap();
            }
            Item::Uncertain { after } => {
                uncertain = Some(after);
                dec.gap();
            }
            Item::Ended(why) => break Some(why),
        }
    };
    session.stop();
    dec.d.finish(&mut count);
    let (health, finish_failed) = match session.finish(Duration::from_secs(5)) {
        Ok(h) => (h, false),
        Err(running) => (running.0, true),
    };
    let (w, spool_err, spool_unwritten) = spool.finish();
    let mut publish_err = None;
    if let Some(mut f) = w.and_then(|w| w.0) {
        if let Err(e) = f.publish() {
            publish_err = Some(e);
        }
    }
    let dc = *dec.d.counters();
    if gap_packets > 0 || gap_events > 0 {
        let events = if seen[INCONSISTENT as usize] > 0 { Count::at_least(Unit::Events, 0) } else { Count::exact(Unit::Events, gap_events) };
        ledger.record_packets(Stage::Capture, Cause::SequenceGap, gap_packets, events);
    }
    if lane_lost > 0 {
        ledger.record_packets(Stage::Transport, Cause::QueueOverflow, lane_lost, Count::at_least(Unit::Events, 0));
    }
    ledger.add_decoder(&dc, format == EvtFormat::Evt3);
    for (name, i) in [("malformed frames", MALFORMED), ("stale frames", STALE), ("raised timestamps", RAISED), ("floored timestamps", FLOORED)] {
        ledger.anomaly(Stage::Capture, name, seen[i as usize]);
    }
    let mut why: Vec<&str> = Vec::new();
    let completion = crate::live::session_complete(&crate::live::SessionCompletion { ended: ended.as_ref(), lane_lost, received_data: raw, lane_uncertain_after: uncertain, health: &health, source_end });
    settle(&mut ledger, &mut why, &completion, stopped, finish_failed);
    if seen[RESTARTED as usize] > 0 {
        why.push("the sender restarted before its end packet");
    }
    if seen[INCONSISTENT as usize] > 0 {
        ledger.record_packets(Stage::Capture, Cause::CorruptPacket, seen[INCONSISTENT as usize], Count::at_least(Unit::Events, 0));
        why.push("packet headers contradicted the event offsets before them or the events their payloads decode to");
    }
    if ledger.records().iter().any(|r| r.stage == Stage::Decode) {
        why.push("the decoder set words aside");
    }
    if !ledger.anomalies().is_empty() {
        why.push("frames were refused, late or retimed");
    }
    if werr.is_some() || spool_err.is_some() || publish_err.is_some() || unwritten + spool_unwritten > 0 {
        ledger.record_packets(Stage::Io, Cause::WriteError, 0, Count::at_least(Unit::Events, 0));
        why.push("the recording was not written in full");
    }
    if !observable {
        ledger.record_packets(Stage::Transport, Cause::Unknown, 0, Count::at_least(Unit::Events, 0));
    } else {
        let scope = ledger.witness(LossRecord { stage: Stage::Capture, cause: Cause::Unknown, frames: 0, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None }, Spans::default());
        ledger.declare(scope, Declaration::SenderScope);
    }
    let witness = if observable { "the sender's packet numbering (epoch, seq, first_event) and its end packet" } else { "none: this wire carries no sequence number" };
    let state = if !why.is_empty() {
        "uncertain"
    } else if matches!(completion, Ok((_, unievent_contract::Tail::Uncertain(_)))) {
        "stopped"
    } else if gap_records > 0 {
        "declared_gaps"
    } else {
        "clean"
    };
    let declared_only = observable && (state == "clean" || state == "declared_gaps");
    let decode_dropped = format!("{dc:?}");
    let report = format!(
        "{{\"source\":\"{}\",\"format\":\"{}\",\"secs\":{:.3},\"events_decoded\":{},\"raw_packets\":{},\"payload_bytes\":{},\"gap_packets\":{},\"gap_events\":{},\"breaks\":{},\"malformed\":{},\"stale\":{},\"raised\":{},\"lane_lost\":{},\"uncertain_after\":{},\"ended\":{},\"source_end\":{},\"session_stalls\":{},\"session_source_lost\":{},\"session_refused\":{},\"session_starved\":{},\"session_oversize\":{},\"session_bytes_missing\":{},\"rss_max_kb\":{},\"memory_budget_bytes\":{},\"buffer_bytes\":{},\"spool_bytes\":{},\"write_error\":{},\"finish_failed\":{},\"inconsistent\":{},\"gap_records\":{},\"gaps_unlisted\":{},\"gaps\":[{}],\"decode_counters\":{},\"witness\":{},\"not_observed\":{},\"completion\":\"{}\",\"loss_observable\":{},\"uncertain_because\":{},\"clean_except_declared_gaps\":{},\"ledger_clean_except_declared\":{},\"ledger_state\":\"{}\",\"ledger\":{}}}",
        get(&o, "--source").unwrap_or(""), format.header_name(), t0.elapsed().as_secs_f64(), count.0, raw, bytes,
        seen[GAP_PACKETS as usize], seen[GAP_EVENTS as usize], seen[BREAKS as usize], seen[MALFORMED as usize], seen[STALE as usize], seen[RAISED as usize],
        lane_lost, uncertain.map_or("null".to_string(), |u| u.to_string()), serde_json::to_string(&format!("{ended:?}")).unwrap_or_default(), serde_json::to_string(&format!("{source_end:?}")).unwrap_or_default(), health.stalls, health.source_lost, health.refused, health.starved, health.oversize, health.bytes_missing, rss_max, budget, held, spool_bytes,
        serde_json::to_string(&werr.as_ref().or(spool_err.as_ref()).or(publish_err.as_ref()).map(|e| e.to_string())).unwrap_or_default(),
        finish_failed, seen[INCONSISTENT as usize], gap_records, gap_records.saturating_sub(gaps.len() as u64),
        gaps.iter().map(|g| format!("{{\"at_s\":{:.3},\"packets\":{},\"events\":{}}}", g.0, g.1, g.2)).collect::<Vec<_>>().join(","),
        serde_json::to_string(&decode_dropped).unwrap_or_default(), serde_json::to_string(witness).unwrap_or_default(), serde_json::to_string(&not_observed).unwrap_or_default(), state, observable, serde_json::to_string(&why).unwrap_or_default(), declared_only, ledger.is_clean_except_declared(), ledger.state().as_str(), ledger.to_json()
    );
    println!("{report}");
    if let Some(p) = get(&o, "--report") {
        std::fs::write(p, report + "\n")?;
    }
    if state == "uncertain" {
        return Err(format!("capture completion is uncertain: {} (report above)", why.join("; ")).into());
    }
    Ok(())
}

const GAPS_LISTED: usize = 64;

/// Every unproven tail or finish leaves a ledger witness; all but a requested stop are also reasons for `uncertain`.
fn settle(ledger: &mut LossLedger, why: &mut Vec<&'static str>, completion: &Result<(u64, unievent_contract::Tail), &'static str>, stopped: bool, finish_failed: bool) {
    match completion {
        Ok((_, unievent_contract::Tail::Complete)) => {}
        Ok((_, unievent_contract::Tail::Uncertain(_))) => {
            ledger.record_packets(Stage::Capture, Cause::TruncatedStream, 0, Count::at_least(Unit::Events, 0));
            if !stopped {
                why.push("the stream ended without its end packet");
            }
        }
        Err(e) => {
            ledger.record_packets(Stage::Capture, Cause::SourceError, 0, Count::at_least(Unit::Events, 0));
            why.push(e);
        }
    }
    if finish_failed {
        ledger.record_packets(Stage::Capture, Cause::SourceError, 0, Count::at_least(Unit::Events, 0));
        why.push("the session did not finish within 5 s");
    }
}

/// The recording output, or nothing for `--out -`: the spool still runs, its bytes are dropped after it.
struct Sinkable(Option<crate::live::RecordingOutput>);

impl Write for Sinkable {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        match &mut self.0 {
            Some(f) => f.write(b),
            None => Ok(b.len()),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match &mut self.0 {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_lists_every_scheme_capture_accepts() {
        let open: Vec<String> = unievent_open::sources::sources().into_iter().filter(|s| s.live && s.available.is_ok()).map(|s| s.scheme).collect();
        let missing: Vec<&str> = SCHEMES.iter().map(|s| s.trim_end_matches("://")).filter(|s| !open.iter().any(|o| o == s)).collect();
        assert!(missing.is_empty(), "REGISTRY_MUST_LIST_EVERY_CAPTURE_SCHEME: {missing:?} missing from {open:?}");
    }

    struct Last(i64);
    impl unievent_core::Sink for Last {
        fn cd_vector(&mut self, _: u16, _: u16, _: u8, t: unievent_core::Timestamp, _: u32) {
            self.0 = self.0.max(t);
        }
        fn trigger(&mut self, _: unievent_core::Timestamp, _: u8, _: bool) {}
        fn others(&mut self, _: unievent_core::Timestamp, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    fn evt3_packet(high: u16, low: u16) -> Vec<u8> {
        [0x8000 | high, 0x6000 | low, 5, 0x2000 | 7].iter().flat_map(|w: &u16| w.to_le_bytes()).collect()
    }

    #[test]
    fn evt3_time_keeps_rising_across_a_wrap_and_a_loss() {
        let mut d = Decode::new(EvtFormat::Evt3, Geometry::new(320, 320));
        let mut s = Last(i64::MIN);
        for high in [4094u16, 4095, 0] {
            d.d.decode(&evt3_packet(high, 1), &mut s);
        }
        d.gap();
        d.d.decode(&evt3_packet(2, 1), &mut s);
        d.d.finish(&mut s);
        assert_eq!(s.0, (1 << 24) + 2 * 4096 + 1, "CLI_TIME_STATE_ACROSS_GAPS");
    }

    #[test]
    fn a_finish_timeout_and_a_timed_stop_leave_ledger_witnesses() {
        let tail = unievent_contract::Tail::Uncertain(unievent_core::count::Count::at_least(unievent_core::Unit::Events, 0));
        let (mut l, mut why) = (LossLedger::new(), Vec::new());
        settle(&mut l, &mut why, &Ok((0, unievent_contract::Tail::Complete)), false, true);
        assert!(l.records().iter().any(|r| r.cause == Cause::SourceError) && why == ["the session did not finish within 5 s"], "CLI_FINISH_TIMEOUT_KEEPS_ITS_WITNESS: {} {why:?}", l.to_json());
        let (mut l, mut why) = (LossLedger::new(), Vec::new());
        settle(&mut l, &mut why, &Ok((0, tail)), true, false);
        assert!(l.records().iter().any(|r| r.cause == Cause::TruncatedStream) && why.is_empty(), "CLI_TIMED_STOP_KEEPS_ITS_WITNESS: {} {why:?}", l.to_json());
    }

    #[test]
    fn a_stuck_recording_writer_cannot_hold_the_capture() {
        use std::io::Write as _;
        struct Stuck(std::sync::mpsc::Receiver<()>);
        impl std::io::Write for Stuck {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                let _ = self.0.recv();
                Err(std::io::Error::other("released"))
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let (release, stuck) = std::sync::mpsc::channel();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut s = crate::live::Spool::start(Stuck(stuck), 1024).unwrap().with_wait(Duration::from_millis(200));
            s.write_all(&[0; 1024]).unwrap();
            let _ = tx.send(s.write(&[0; 16]).map_err(|e| e.kind()));
            let (w, e, pending) = s.finish();
            let _ = tx.send(if w.is_none() && pending == 1024 { Err(e.map_or(std::io::ErrorKind::Other, |e| e.kind())) } else { Ok(0) });
        });
        let full = rx.recv_timeout(Duration::from_secs(5));
        assert_eq!(full, Ok(Err(std::io::ErrorKind::TimedOut)), "CLI_SPOOL_WAIT_IS_BOUNDED");
        let shutdown = rx.recv_timeout(Duration::from_secs(5));
        assert_eq!(shutdown, Ok(Err(std::io::ErrorKind::TimedOut)), "CLI_WRITER_SHUTDOWN_IS_BOUNDED");
        drop(release);
    }

    #[test]
    fn session_refusals_and_stalls_are_not_complete() {
        for (refused, stalls, why) in [(1, 0, "the session lost or refused packets"), (0, 1, "the source stalled or restarted")] {
            let mut h = unievent_session::Health::default();
            (h.refused, h.stalls) = (refused, stalls);
            let c = crate::live::SessionCompletion { ended: Some(&unievent_session::Reason::SourceEnded), lane_lost: 0, received_data: 0, lane_uncertain_after: None, health: &h, source_end: Some((0, unievent_contract::Tail::Complete)) };
            assert_eq!(crate::live::session_complete(&c).err(), Some(why), "CLI_SESSION_LOSS_IS_NOT_COMPLETE");
        }
    }
}
