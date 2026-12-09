use std::io::{self, Write};
use std::time::Duration;
use unievent_backend::Backend;
use unievent_backend_imx636::capture::{read_mask, record, record_tee, write_sidecar};
use unievent_backend_imx636::{Imx636, Options};

pub fn wants(args: &[String]) -> bool {
    args.first().is_some_and(|c| c == "capture") && args.windows(2).any(|w| w[0] == "--source" && (w[1] == "imx636" || w[1].starts_with("imx636:")))
}

pub fn capture(args: &[String]) -> super::R {
    let get = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].as_str());
    let source = get("--source").ok_or_else(|| super::usage_error("capture --source imx636[:SERIAL] --out FILE.raw [--secs N] [--queue TRANSFERS] [--mask FILE.csv|none] [--bias NAME=OFFSET,...] [--report FILE] [--tee FILE.raw --tee-queue TRANSFERS --tee-report FILE] [--inject-usb-stall-at S --inject-usb-stall-ms MS] [--inject-reserved-every N]"))?;
    let serial = source.strip_prefix("imx636:").filter(|s| !s.is_empty());
    let out = get("--out").ok_or_else(|| super::usage_error("capture --source imx636 needs --out FILE.raw"))?;
    let secs: f64 = get("--secs").map(str::parse).transpose().map_err(|e| super::usage_error(format!("--secs: {e}")))?.unwrap_or(10.0);
    if !(secs > 0.0 && secs.is_finite()) {
        return Err(super::usage_error("--secs must be a positive number of seconds"));
    }
    let mut o = Options::default();
    if let Some(q) = get("--queue") {
        o.queue = q.parse().map_err(|e| super::usage_error(format!("--queue: {e}")))?;
    }
    if let Some(list) = get("--bias") {
        for item in list.split(',').filter(|i| !i.is_empty()) {
            let (name, value) = item.split_once('=').ok_or_else(|| super::usage_error(format!("--bias {item:?}: want NAME=OFFSET")))?;
            let i = unievent_backend_imx636::protocol::BIASES.iter().position(|&(n, _)| n == name).ok_or_else(|| super::usage_error(format!("--bias: no bias named {name:?}")))?;
            o.bias_offsets[i] = value.trim_start_matches('+').parse().map_err(|e| super::usage_error(format!("--bias {name}: {e}")))?;
        }
    }
    let num = |k: &str| -> Result<Option<f64>, Box<dyn std::error::Error>> {
        match get(k) {
            None => Ok(None),
            Some(v) => match v.parse::<f64>() {
                Ok(x) if x >= 0.0 && x.is_finite() => Ok(Some(x)),
                _ => Err(super::usage_error(format!("{k} wants a number at or above 0"))),
            },
        }
    };
    match (num("--inject-usb-stall-at")?, num("--inject-usb-stall-ms")?) {
        (Some(at), Some(ms)) => o.usb_stall = Some((Duration::from_secs_f64(at), Duration::from_secs_f64(ms / 1000.0))),
        (None, None) => {}
        _ => return Err(super::usage_error("--inject-usb-stall-at and --inject-usb-stall-ms go together")),
    }
    if let Some(n) = num("--inject-reserved-every")? {
        o.inject_reserved_every = n as u64;
    }
    let tee = get("--tee");
    if tee.is_none() && (get("--tee-queue").is_some() || get("--tee-report").is_some()) {
        return Err(super::usage_error("--tee-queue and --tee-report need --tee FILE.raw"));
    }
    if tee.is_some() {
        o.tee = match get("--tee-queue") {
            Some(q) => q.parse().map_err(|e| super::usage_error(format!("--tee-queue: {e}")))?,
            None => o.queue,
        };
        if o.tee == 0 {
            return Err(super::usage_error("--tee-queue needs at least one transfer"));
        }
    }
    if let Some(m) = get("--mask").filter(|m| *m != "none") {
        o.mask = read_mask(&std::fs::read_to_string(m).map_err(|e| io::Error::new(e.kind(), format!("{m}: {e}")))?)?;
    }
    let tkb = num("--transfer-kb")?.unwrap_or(128.0) as usize;
    let inflight = num("--in-flight")?.unwrap_or(20.0) as usize;
    let link = unievent_usb_host::preflight::open_on_this_host(|| unievent_backend_imx636::usb::UsbLink::find(serial))?.with_transfers(tkb << 10, inflight);
    let mut b = Imx636::open(link, o)?;
    let tee_writer = match (tee, b.take_tee()) {
        (Some(path), Some(q)) => {
            let file = std::fs::File::create(path).map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?;
            let (path, serial, mask) = (path.to_string(), b.serial().map(str::to_string), b.mask().to_vec());
            Some(std::thread::Builder::new().name("imx636-tee".into()).spawn(move || -> io::Result<_> {
                let mut w = io::BufWriter::new(file);
                let s = record_tee(q, serial.as_deref(), mask, &mut w)?;
                w.flush()?;
                write_sidecar(std::path::Path::new(&path), &s)?;
                Ok(s)
            })?)
        }
        _ => None,
    };
    let injected = b.injected();
    let serial = b.serial().unwrap_or("unknown").to_string();
    let biases: Vec<String> = b.biases().iter().map(|(n, v)| format!("{n}={v}")).collect();
    let versions: Vec<String> = b.contract().identity.versions.iter().filter(|(k, _)| !k.starts_with("bias_")).map(|(k, v)| format!("{k}={v}")).collect();
    let mut w = io::BufWriter::new(std::fs::File::create(out).map_err(|e| io::Error::new(e.kind(), format!("{out}: {e}")))?);
    let s = record(b, &mut w, Duration::from_secs_f64(secs))?;
    w.flush()?;
    write_sidecar(std::path::Path::new(out), &s)?;
    let report = format!("{}injected_reserved_words={}\nserial={serial}\nbiases={}\ndevice={}\nout={out}\n", s.report(), injected(), biases.join(","), versions.join(";"));
    print!("{report}");
    if let Some(r) = get("--report") {
        std::fs::write(r, &report)?;
    }
    let mut code = s.exit_code();
    if let (Some(path), Some(h)) = (tee, tee_writer) {
        let t = h.join().map_err(|_| io::Error::other("the tee writer panicked"))??;
        let tee_report = format!("{}serial={serial}\nbiases={}\ndevice={}\nout={path}\n", t.report(), biases.join(","), versions.join(";"));
        print!("{}", tee_report.lines().map(|l| format!("tee_{l}\n")).collect::<String>());
        if let Some(r) = get("--tee-report") {
            std::fs::write(r, &tee_report)?;
        }
        code = code.max(t.exit_code());
    }
    if code != 0 {
        return super::reported_status(code);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use unievent_backend_imx636::capture::{decoder, Counted};
    use unievent_backend_imx636::fake::FakeLink;
    use unievent_evt::Decoder as _;
    use unievent_evidence::Cause;

    fn payload() -> Vec<u8> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../unievent-raw/fixtures/fault_detect_evt3_control.raw");
        let file = std::fs::read(&p).unwrap();
        let mut r = &file[..];
        let h = unievent_raw::RawHeader::read(&mut r).unwrap();
        file[h.header_bytes as usize..].to_vec()
    }

    fn whole(payload: &[u8]) -> u64 {
        let mut s = Counted::default();
        let mut d = decoder();
        d.decode(payload, &mut s);
        d.finish(&mut s);
        s.0
    }

    #[test]
    fn imx636_capture_writes_the_stream_and_exits_0_when_complete() {
        let p = payload();
        let b = Imx636::open(FakeLink::new(p.clone(), 128), Options::default()).unwrap();
        let mut out = Vec::new();
        let s = record(b, &mut out, Duration::from_millis(300)).unwrap();
        assert_eq!((s.refused, s.lane_lost), (0, 0), "IMX636_SESSION_MUST_ADMIT_EVERY_PACKET: {}", s.report());
        let mut r = &out[..];
        let h = unievent_raw::RawHeader::read(&mut r).unwrap();
        assert_eq!(h.get("format"), Some("EVT3;height=720;width=1280"));
        assert!(out[h.header_bytes as usize..] == p[..], "IMX636_CLI_RECORDING_MUST_HOLD_THE_STREAM");
        assert_eq!(s.events, whole(&p), "IMX636_CLI_EVENTS_MUST_EQUAL_THE_FILE_DECODE");
        assert!(!s.ledger.records().iter().any(|r| r.cause == Cause::SourceError || r.cause == Cause::QueueOverflow), "{}", s.report());
        assert!(s.declared(), "IMX636_COMPLETE_CAPTURE_MUST_BE_DECLARED_COMPLETE: {}", s.report());
    }

    #[test]
    fn imx636_unplug_makes_the_capture_declared_uncertain_and_exit_1() {
        let p = payload();
        let b = Imx636::open(FakeLink::new(p, 128).unplug_after(2), Options::default()).unwrap();
        let mut out = Vec::new();
        let s = record(b, &mut out, Duration::from_secs(5)).unwrap();
        assert!(s.lost.is_some());
        assert!(s.ledger.records().iter().any(|r| r.cause == Cause::SourceError), "IMX636_UNPLUG_MUST_REACH_THE_LEDGER: {}", s.report());
        assert_eq!(s.exit_code(), 1, "IMX636_UNCERTAIN_CAPTURE_MUST_EXIT_1: {}", s.report());
    }

    #[test]
    fn imx636_overrun_reaches_the_ledger_and_exits_1() {
        let p = payload();
        let link = FakeLink::new(p, 128).hold(5);
        let b = Imx636::open(link.clone(), Options { queue: 2, ..Options::default() }).unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while b.overrun_bytes() < 3 * 128 {
            assert!(Instant::now() < until, "no overrun");
            std::thread::sleep(Duration::from_millis(2));
        }
        let later = link.clone();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            later.release(2);
        });
        let mut out = Vec::new();
        let s = record(b, &mut out, Duration::from_millis(600)).unwrap();
        release.join().unwrap();
        assert_eq!(s.overrun_bytes, 3 * 128);
        assert_eq!(s.fresh_decoders, 1, "IMX636_CLI_MUST_RESET_ITS_DECODER_AT_A_DROP: {}", s.report());
        assert!(s.ledger.records().iter().any(|r| r.cause == Cause::QueueOverflow && r.bytes == 3 * 128), "IMX636_OVERRUN_MUST_REACH_THE_LEDGER: {}", s.report());
        assert_eq!(s.exit_code(), 1);
    }

    #[test]
    fn imx636_decode_losses_make_the_capture_unclean() {
        let mut p = payload();
        let at = p.len() / 2 & !1;
        p.splice(at..at, [0x00, 0x90]);
        let b = Imx636::open(FakeLink::new(p, 128), Options::default()).unwrap();
        let mut out = Vec::new();
        let s = record(b, &mut out, Duration::from_millis(300)).unwrap();
        assert_eq!(s.tail, Some(unievent_contract::StreamTail::Complete), "{}", s.report());
        assert!(s.ledger.records().iter().any(|r| r.cause == Cause::ReservedWord), "{}", s.report());
        assert_eq!(s.exit_code(), 1, "IMX636_DECODE_LOSS_MUST_MAKE_THE_CAPTURE_UNCLEAN: {}", s.report());
    }

    #[test]
    fn imx636_a_drop_is_kept_in_the_recording_and_its_file_reads_as_the_live_decode() {
        let p = payload();
        let link = FakeLink::new(p, 128).hold(5);
        let b = Imx636::open(link.clone(), Options { queue: 2, ..Options::default() }).unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while b.overrun_bytes() < 3 * 128 {
            assert!(Instant::now() < until, "no overrun");
            std::thread::sleep(Duration::from_millis(2));
        }
        let later = link.clone();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            later.release(1000);
        });
        let mut out = Vec::new();
        let s = record(b, &mut out, Duration::from_millis(600)).unwrap();
        release.join().unwrap();
        assert!(s.breaks.iter().any(|b| b.offset < s.bytes && b.bytes == Some(3 * 128)), "IMX636_A_DROP_MUST_BE_A_RECORDED_BREAK: {}", s.report());
        let dir = std::env::temp_dir().join(format!("imx636_breaks_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = dir.join("drop.raw");
        std::fs::write(&raw, &out).unwrap();
        write_sidecar(&raw, &s).unwrap();
        let mut r = unievent_raw::RawReader::open(&raw).unwrap();
        let mut n = Counted::default();
        r.decode_all(&mut n).unwrap();
        let ledger = r.ledger();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(n.0, s.events, "IMX636_FILE_DECODE_MUST_EQUAL_THE_LIVE_DECODE_ACROSS_A_DROP: {}", ledger.to_json());
        assert!(ledger.records().iter().any(|r| r.cause == Cause::QueueOverflow && r.bytes == s.breaks.iter().filter_map(|b| b.bytes).sum::<u64>()), "IMX636_FILE_MUST_KEEP_THE_DROP: {}", ledger.to_json());
    }

    #[test]
    fn imx636_drops_after_the_last_packet_and_an_uncertain_end_are_kept_in_the_recording() {
        let p = payload();
        let b = Imx636::open(FakeLink::new(p, 128).hold(5), Options { queue: 2, ..Options::default() }).unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while b.overrun_bytes() < 3 * 128 {
            assert!(Instant::now() < until, "no overrun");
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut out = Vec::new();
        let s = record(b, &mut out, Duration::from_millis(300)).unwrap();
        assert!(s.breaks.last().is_some_and(|b| b.offset == s.bytes && b.bytes == Some(3 * 128)), "IMX636_TERMINAL_DROPS_MUST_BE_A_RECORDED_BREAK: {:?}", s.breaks);
        let dir = std::env::temp_dir().join(format!("imx636_terminal_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = dir.join("terminal.raw");
        std::fs::write(&raw, &out).unwrap();
        write_sidecar(&raw, &s).unwrap();
        let mut r = unievent_raw::RawReader::open(&raw).unwrap();
        r.decode_all(&mut Counted::default()).unwrap();
        let ledger = r.ledger();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(ledger.records().iter().any(|r| r.cause == Cause::QueueOverflow && r.bytes == 3 * 128 && r.first_offset == Some(s.bytes)), "IMX636_FILE_MUST_KEEP_THE_TERMINAL_DROPS: {}", ledger.to_json());
        assert!(ledger.records().iter().any(|r| r.cause == Cause::SourceError), "IMX636_FILE_MUST_KEEP_THE_UNCERTAIN_END: {}", ledger.to_json());
        assert!(!ledger.is_clean_except_declared());
    }
}
