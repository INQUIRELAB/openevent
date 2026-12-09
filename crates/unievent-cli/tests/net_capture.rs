use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

fn json(path: &std::path::Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn capture_records_a_receiver_stall_as_an_exact_sequence_gap() {
    let dir = tempfile::tempdir().unwrap();
    let (cap, snd, out) = (dir.path().join("capture.json"), dir.path().join("send.json"), dir.path().join("rec.raw"));
    let bin = env!("CARGO_BIN_EXE_event-vision-sdk");
    let mut c = Command::new(bin)
        .args(["capture", "--source", "tcp://127.0.0.1:0", "--out", out.to_str().unwrap(), "--report", cap.to_str().unwrap(), "--queue", "4", "--plant-stall-at-secs", "0.5", "--plant-stall-ms", "1500"])
        .stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
    let mut line = String::new();
    BufReader::new(c.stderr.take().unwrap()).read_line(&mut line).unwrap();
    let addr = line.trim().strip_prefix("listening on ").expect("capture announces its address").to_string();
    let s = Command::new(bin)
        .args(["send", "--to", &format!("tcp://{addr}"), "--synthetic", "50000", "--span-us", "4096", "--rate", "4000000", "--secs", "3", "--loop", "--queue", "8", "--report", snd.to_str().unwrap()])
        .stdout(Stdio::null()).status().unwrap();
    assert!(s.success());
    assert!(c.wait().unwrap().success(), "capture ended with undeclared loss: {}", std::fs::read_to_string(&cap).unwrap_or_default());
    let (cap, snd) = (json(&cap), json(&snd));
    let dropped = snd["dropped_events"].as_u64().unwrap();
    assert!(dropped > 0, "the stall dropped nothing");
    let gap = &cap["ledger"]["records"][0];
    assert_eq!((gap["cause"].as_str(), gap["events"].as_u64(), gap["events_kind"].as_str()), (Some("SequenceGap"), Some(dropped), Some("exact")), "CLI_LEDGER_GAP_EXACT");
    assert_eq!(cap["events_decoded"].as_u64().unwrap() + dropped, snd["events"].as_u64().unwrap());
    let rec = std::fs::read(&out).unwrap();
    assert!(rec.starts_with(b"% format EVT21;height=320;width=320\n"));
    assert_eq!(rec.len() as u64 - rec.windows(6).position(|w| w == b"% end\n").unwrap() as u64 - 6, cap["payload_bytes"].as_u64().unwrap(), "CLI_RECORDING_HOLDS_EVERY_PAYLOAD");
}

fn capture(args: &[&str]) -> (std::process::Child, String) {
    let bin = env!("CARGO_BIN_EXE_event-vision-sdk");
    let mut c = Command::new(bin).arg("capture").args(args).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
    let mut line = String::new();
    BufReader::new(c.stderr.take().unwrap()).read_line(&mut line).unwrap();
    (c, line.trim().strip_prefix("listening on ").expect("capture announces its address").to_string())
}

fn frames(payloads: &[(Vec<u8>, u32)]) -> (Vec<u8>, Vec<u8>) {
    use unievent_backend_net::wire::Header;
    let (mut all, mut ev) = (Vec::new(), 0u64);
    for (i, (p, n)) in payloads.iter().enumerate() {
        Header { format: unievent_evt::EvtFormat::Evt21, end: false, epoch: 7, seq: i as u64, first_event: ev, events: *n, len: p.len() as u32 }.write(&mut all);
        all.extend_from_slice(p);
        ev += u64::from(*n);
    }
    let mut end = Vec::new();
    Header { format: unievent_evt::EvtFormat::Evt21, end: true, epoch: 7, seq: payloads.len() as u64, first_event: ev, events: 0, len: 0 }.write(&mut end);
    (all, end)
}

fn tcp_capture(stream: &[u8]) -> (bool, serde_json::Value) {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let cap = dir.path().join("capture.json");
    let (mut c, addr) = capture(&["--source", "tcp://127.0.0.1:0", "--out", "-", "--report", cap.to_str().unwrap()]);
    let mut t = std::net::TcpStream::connect(addr).unwrap();
    t.write_all(stream).unwrap();
    drop(t);
    let ok = c.wait().unwrap().success();
    (ok, json(&cap))
}

fn causes(v: &serde_json::Value) -> Vec<String> {
    v["ledger"]["records"].as_array().unwrap().iter().map(|r| r["cause"].as_str().unwrap().to_string()).collect()
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn a_tcp_close_without_its_end_packet_is_uncertain_in_the_ledger() {
    let block = unievent_backend_net::send::Block::synthetic(20_000, 4096, 3).unwrap();
    let (stream, _) = frames(&block.packets);
    let (ok, v) = tcp_capture(&stream);
    assert!(!ok && v["completion"] == "uncertain" && causes(&v).contains(&"TruncatedStream".to_string()), "CLI_UNCERTAIN_TAIL_IS_NOT_SUCCESS: {v}");
    assert_eq!(v["events_decoded"].as_u64(), Some(20_000));
    let (budget, held, spool) = (v["memory_budget_bytes"].as_u64().unwrap(), v["buffer_bytes"].as_u64().unwrap(), v["spool_bytes"].as_u64().unwrap());
    assert!(budget == 300_000_000 && held + spool <= budget, "CLI_ONE_MEMORY_BUDGET: {v}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn decoder_losses_make_the_capture_uncertain() {
    let words: Vec<u8> = [8u64 << 60, (320u64 << 43) | (5 << 32) | 1].iter().flat_map(|w| w.to_le_bytes()).collect();
    let (mut stream, end) = frames(&[(words, 1)]);
    stream.extend_from_slice(&end);
    let (ok, v) = tcp_capture(&stream);
    assert!(!ok && v["completion"] == "uncertain", "CLI_DECODER_LOSS_IS_NOT_SUCCESS: {v}");
    assert!(v["ledger"]["records"].as_array().unwrap().iter().any(|r| r["stage"] == "Decode"), "CLI_DECODER_LOSS_IS_IN_THE_LEDGER: {v}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn a_complete_tcp_stream_is_clean() {
    let block = unievent_backend_net::send::Block::synthetic(20_000, 4096, 3).unwrap();
    let (mut stream, end) = frames(&block.packets);
    stream.extend_from_slice(&end);
    let (ok, v) = tcp_capture(&stream);
    let records = v["ledger"]["records"].as_array().unwrap();
    assert!(ok && v["completion"] == "clean" && records.len() == 1 && records[0]["cause"] == "Unknown" && records[0]["events_hi"].is_null(), "{v}");
}

fn sensor_words(from_us: u64, to_us: u64) -> (Vec<u8>, u32) {
    let (mut w, mut n, mut t) = (Vec::new(), 0u32, from_us);
    while t < to_us {
        w.push(8u64 << 60 | ((t >> 6) & 0x0FFF_FFFF) << 32);
        w.push((t & 0x3f) << 54 | ((t / 16 % 9) * 32) << 43 | (t / 16 % 320) << 32 | 0xF);
        n += 4;
        t += 16;
    }
    (w.iter().flat_map(|v| v.to_le_bytes()).collect(), n)
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn a_clean_capture_names_its_witness_and_keeps_what_it_cannot_see_unknown() {
    let (mut stream, end) = frames(&[sensor_words(100_000, 100_640), sensor_words(100_640, 101_280)]);
    stream.extend_from_slice(&end);
    let (ok, v) = tcp_capture(&stream);
    let records = v["ledger"]["records"].as_array().unwrap();
    let unseen = v["not_observed"].as_array().map_or(false, |a| a.iter().any(|s| s == "losses before the sender framed the events"));
    assert!(ok && v["completion"] == "clean" && records.len() == 1 && records[0]["stage"] == "Capture" && records[0]["cause"] == "Unknown" && records[0]["events_hi"].is_null()
        && v["witness"].as_str().is_some_and(|w| w.contains("numbering")) && unseen, "CLI_CLEAN_NAMES_ITS_WITNESS: {v}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn the_sender_scope_is_declared_so_a_complete_capture_stays_clean_except_declared() {
    let (a, b, c) = (sensor_words(100_000, 100_640), sensor_words(100_640, 101_280), sensor_words(101_280, 101_920));
    let mut whole = framed(0, 0, false, &a);
    whole.extend(framed(1, u64::from(a.1), false, &b));
    whole.extend(framed(2, u64::from(a.1 + b.1), false, &c));
    whole.extend(framed(3, u64::from(a.1 + b.1 + c.1), true, &(Vec::new(), 0)));
    let mut gapped = framed(0, 0, false, &a);
    gapped.extend(framed(2, u64::from(a.1 + b.1), false, &c));
    gapped.extend(framed(3, u64::from(a.1 + b.1 + c.1), true, &(Vec::new(), 0)));
    let ((ok, v), (gok, g)) = (tcp_capture(&whole), tcp_capture(&gapped));
    assert!(ok && v["completion"] == "clean" && v["ledger_clean_except_declared"] == false && v["ledger_state"] == "lossy, declared" && causes(&v) == ["Unknown"]
        && gok && g["completion"] == "declared_gaps" && g["ledger_clean_except_declared"] == false, "CLI_SENDER_SCOPE_IS_DECLARED: {v} {g}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn a_sparse_stream_whose_time_jumps_past_its_unit_with_no_loss_stays_clean() {
    let (mut stream, end) = frames(&[sensor_words(100_000, 100_640), sensor_words(101_280, 101_920)]);
    stream.extend_from_slice(&end);
    let block = unievent_backend_net::send::Block::synthetic(64, 4096 * 64, 3).unwrap();
    let (mut encoded, encoded_end) = frames(&block.packets);
    encoded.extend_from_slice(&encoded_end);
    for s in [stream, encoded] {
        let (ok, v) = tcp_capture(&s);
        assert!(ok && v["completion"] == "clean" && !causes(&v).contains(&"SensorTimeHole".to_string()) && causes(&v) == ["Unknown"], "CLI_SPARSE_TIME_IS_NOT_A_HOLE: {v}");
    }
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn aestream_capture_persists_an_unknown_witness() {
    let dir = tempfile::tempdir().unwrap();
    let cap = dir.path().join("capture.json");
    let (mut c, addr) = capture(&["--source", "aestream://127.0.0.1:0", "--out", "-", "--secs", "1.5", "--report", cap.to_str().unwrap()]);
    let ev: Vec<unievent_backend_net::wire::AeEvent> = (0..100u16).map(|i| unievent_backend_net::wire::AeEvent { x: i, y: i, p: 0, t: Some(1000 + u32::from(i)) }).collect();
    std::net::UdpSocket::bind("127.0.0.1:0").unwrap().send_to(&unievent_backend_net::wire::aestream_datagram(&ev), &addr).unwrap();
    let ok = c.wait().unwrap().success();
    let v = json(&cap);
    let unknown = v["ledger"]["records"].as_array().unwrap().iter().find(|r| r["cause"] == "Unknown").cloned().unwrap_or_default();
    assert!(unknown["events_kind"] == "at_least" && unknown["events_hi"].is_null() && v["clean_except_declared_gaps"] == false && v["loss_observable"] == false, "CLI_UNOBSERVABLE_LOSS_IS_DECLARED: {v}");
    assert!(ok && v["completion"] == "stopped" && v["events_decoded"] == 100, "{v}");
}

fn tcp_try(stream: &[u8]) -> (bool, Option<serde_json::Value>) {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let cap = dir.path().join("capture.json");
    let (mut c, addr) = capture(&["--source", "tcp://127.0.0.1:0", "--out", "-", "--report", cap.to_str().unwrap()]);
    let mut t = std::net::TcpStream::connect(addr).unwrap();
    t.write_all(stream).unwrap();
    drop(t);
    let ok = c.wait().unwrap().success();
    (ok, std::fs::read_to_string(&cap).ok().and_then(|s| serde_json::from_str(&s).ok()))
}

fn framed(seq: u64, first_event: u64, end: bool, (payload, events): &(Vec<u8>, u32)) -> Vec<u8> {
    let mut f = Vec::new();
    unievent_backend_net::wire::Header { format: unievent_evt::EvtFormat::Evt21, end, epoch: 7, seq, first_event, events: *events, len: payload.len() as u32 }.write(&mut f);
    f.extend_from_slice(payload);
    f
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn contradictory_headers_are_reported_and_their_gap_is_not_exact() {
    let block = unievent_backend_net::send::Block::synthetic(200_000, 4096 * 8, 3).unwrap();
    let p = &block.packets;
    assert!(p.len() >= 3 && p[0].1 > 5);
    let (e1, e2) = (u64::from(p[1].1), u64::from(p[2].1));
    let mut stream = framed(0, 0, false, &p[0]);
    stream.extend(framed(2, 5, false, &p[1]));
    stream.extend(framed(3, 5 + e1, false, &p[2]));
    stream.extend(framed(4, 5 + e1 + e2, true, &(Vec::new(), 0)));
    let (ok, v) = tcp_try(&stream);
    assert!(v.is_some(), "CLI_INCONSISTENT_HEADERS_ARE_REPORTED: the capture wrote no report (exit success {ok})");
    let v = v.unwrap();
    let gap = v["ledger"]["records"].as_array().unwrap().iter().find(|r| r["cause"] == "SequenceGap").cloned().unwrap_or_default();
    assert!(!ok && v["completion"] == "uncertain" && v["inconsistent"] == 1 && gap["events_kind"] == "at_least" && gap["events_hi"].is_null(), "CLI_CONTRADICTED_GAP_IS_NOT_EXACT: {v}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn a_gap_after_contradictory_headers_claims_no_lower_bound_from_them() {
    let block = unievent_backend_net::send::Block::synthetic(200_000, 4096 * 8, 3).unwrap();
    let p = &block.packets;
    assert!(p.len() >= 4 && p[0].1 > 5);
    let (e1, e2, e3) = (u64::from(p[1].1), u64::from(p[2].1), u64::from(p[3].1));
    let mut stream = framed(0, 0, false, &p[0]);
    stream.extend(framed(2, 5, false, &p[1]));
    stream.extend(framed(4, 5 + e1 + e2, false, &p[3]));
    stream.extend(framed(5, 5 + e1 + e2 + e3, true, &(Vec::new(), 0)));
    let (ok, v) = tcp_try(&stream);
    let v = v.expect("the capture wrote a report");
    let gap = v["ledger"]["records"].as_array().unwrap().iter().find(|r| r["cause"] == "SequenceGap").cloned().unwrap_or_default();
    assert!(!ok && v["inconsistent"] == 1 && gap["events_kind"] == "at_least" && gap["events"] == 0 && gap["events_hi"].is_null(),
        "CLI_GAP_AFTER_CONTRADICTION_MUST_NOT_BOUND_FROM_IT: {gap}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn an_end_packet_carrying_events_is_refused_not_clean() {
    let block = unievent_backend_net::send::Block::synthetic(20_000, 4096, 3).unwrap();
    let (ok, v) = tcp_try(&framed(0, 0, true, &block.packets[0]));
    assert!(v.as_ref().is_some_and(|v| !ok && v["completion"] == "uncertain" && v["ended"].as_str().is_some_and(|e| e.contains("EndPayload"))), "CLI_MALFORMED_END_IS_NOT_CLEAN: exit success {ok}, {v:?}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the CLI refuses it on other systems")]
fn a_timed_stop_with_an_uncertain_tail_keeps_its_witness() {
    let dir = tempfile::tempdir().unwrap();
    let cap = dir.path().join("capture.json");
    let (mut c, addr) = capture(&["--source", "udp://127.0.0.1:0", "--out", "-", "--secs", "1.5", "--report", cap.to_str().unwrap()]);
    let block = unievent_backend_net::send::Block::synthetic(20_000, 4096, 3).unwrap();
    let s = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    s.send_to(&framed(0, 0, false, &block.packets[0]), &addr).unwrap();
    let ok = c.wait().unwrap().success();
    let v = json(&cap);
    assert!(ok && v["completion"] == "stopped" && causes(&v).contains(&"TruncatedStream".to_string()), "CLI_TIMED_STOP_KEEPS_ITS_WITNESS: {v}");
}
