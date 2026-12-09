use unievent_backend_imx636::control::{roi_words, Afk, Roi, Setting, Settings, Stc};
use unievent_backend_imx636::fake::{FakeLink, FIRMWARE_BIASES};
use unievent_backend_imx636::{protocol, Imx636, Options};

fn link() -> FakeLink {
    FakeLink::new(vec![0; 512], 256).hold(0)
}

fn last(l: &FakeLink, a: u32) -> Option<u32> {
    l.state().writes.iter().rev().find(|w| w.0 == a).map(|w| w.1)
}

#[test]
fn the_camera_starts_at_factory_with_the_firmware_4_ms_batching() {
    let l = link();
    let b = Imx636::open(l.clone(), Options::default()).expect("open");
    assert_eq!(last(&l, 0xB028).map(|v| v & 0xFFF0), Some(0xFA0), "IMX636_CAMERA_MUST_START_AT_FACTORY_BATCHING");
    assert_eq!(b.settings(), Settings::factory());
}

#[test]
fn low_latency_batching_is_written_before_output_starts() {
    let l = link();
    let _b = Imx636::open(l.clone(), Options { settings: Settings { batch_ms: 1, ..Settings::factory() }, ..Options::default() }).expect("open");
    let writes = l.state().writes.clone();
    let at = writes.iter().rposition(|w| w.0 == 0xB028).expect("batching written");
    assert_eq!(writes[at].1 & 0xFFF0, 0x3E0);
    let output = writes.iter().rposition(|w| w.0 == protocol::RO_CTRL).expect("output enabled");
    assert!(at < output, "batching is set before output starts");
}

#[test]
fn a_bias_change_is_written_read_back_and_kept_for_the_next_start() {
    let l = link();
    let b = Imx636::open(l.clone(), Options::default()).expect("open");
    let c = b.controls();
    let r = c.apply(&Setting::bias("diff_off", 20).unwrap()).expect("apply");
    let want = protocol::bias_word(FIRMWARE_BIASES[5] + 20);
    assert_eq!(last(&l, 0x1018), Some(want));
    assert_eq!(r.last().map(|r| (r.address, r.read)), Some((0x1018, want)), "IMX636_SETTING_MUST_BE_READ_BACK");
    assert_eq!(c.settings().offsets[4], 20);
    assert_eq!(b.settings().changed_from(&Settings::factory()), vec![Setting::Bias("diff_off", 20)]);
}

#[test]
fn a_write_the_camera_does_not_hold_is_reported() {
    let l = link();
    let b = Imx636::open(l.clone(), Options::default()).expect("open");
    l.state().ignore_writes = Some(0x1010);
    let e = b.controls().apply(&Setting::bias("diff_on", 15).unwrap()).expect_err("mismatch");
    assert!(e.to_string().contains("reads back"), "IMX636_READBACK_MISMATCH_MUST_BE_REPORTED: {e}");
    assert_eq!(b.settings().offsets[2], 0, "a write that did not hold is not recorded as the setting");
    assert_eq!(b.settings().unknown_keys(), ["bias_diff_on"], "IMX636_FAILED_WRITE_MUST_BE_UNKNOWN");
    let f = b.controls().apply(&Setting::bias("diff_on", 15).unwrap()).expect_err("mismatch again");
    assert_eq!(f.read_back.iter().map(|r| r.address).collect::<Vec<_>>(), [0x1010], "the read-back that failed is kept");
    l.state().ignore_writes = None;
    b.controls().apply(&Setting::bias("diff_on", 15).unwrap()).expect("holds");
    assert!(b.settings().unknown_keys().is_empty());
}

#[test]
fn an_unknown_setting_is_written_again_at_the_next_start() {
    use unievent_backend::Backend;
    let l = link();
    let mut b = Imx636::open(l.clone(), Options::default()).expect("open");
    l.state().ignore_writes = Some(0xD00C);
    assert!(b.controls().apply(&Setting::Stc(Stc::Keep(20))).is_err());
    assert_eq!(b.settings().dropping(), ["stc"], "a part-written STC may drop events");
    l.state().ignore_writes = None;
    l.state().writes.clear();
    b.restart().expect("restart");
    assert_eq!(last(&l, 0xD000), Some(0b101), "the last confirmed STC (off) is written again");
    assert!(b.settings().unknown_keys().is_empty());
}

#[test]
fn bits_the_camera_never_reads_back_do_not_fail_a_write_that_held() {
    let l = link();
    let b = Imx636::open(l.clone(), Options::default()).expect("open");
    l.state().unread_bits.extend([(0x1018, 1 << 28), (0x4058, 0xFF00_0000)]);
    b.controls().apply(&Setting::bias("diff_off", 20).unwrap()).expect("IMX636_BIAS_WORD_BIT_28_IS_NOT_READ_BACK");
    b.controls().apply(&Setting::Roi(Some(Roi { x: 0, y: 0, width: 640, height: 720 }))).expect("IMX636_LAST_ROW_WORD_HIGH_BYTE_IS_NOT_READ_BACK");
    l.state().unread_bits.insert(0x1010, 1);
    assert!(b.controls().apply(&Setting::bias("diff_on", 11).unwrap()).is_err(), "a value bit that does not hold still fails");
}

#[test]
fn values_outside_the_ranges_are_refused_before_anything_is_written() {
    let l = link();
    let b = Imx636::open(l.clone(), Options::default()).expect("open");
    let n = l.state().writes.len();
    assert!(Setting::bias("diff_off", 191).is_err());
    assert!(Setting::bias("pr", 1).is_err());
    for s in [Setting::Stc(Stc::Keep(0)), Setting::Stc(Stc::Cut(101)), Setting::Batch(3), Setting::Erc(Some(100_001)), Setting::Roi(Some(Roi { x: 1200, y: 0, width: 100, height: 10 })), Setting::Afk(Some(Afk { low_hz: 400, high_hz: 100, ..Afk::default() }))] {
        assert!(b.controls().apply(&s).is_err(), "{s:?} refused");
    }
    assert_eq!(l.state().writes.len(), n, "IMX636_INVALID_SETTING_MUST_WRITE_NOTHING");
}

#[test]
fn stc_keep_20_ms_uses_the_openeb_threshold_row_and_enables_last() {
    let l = link();
    let b = Imx636::open(l.clone(), Options::default()).expect("open");
    b.controls().apply(&Setting::Stc(Stc::Keep(20))).expect("stc");
    assert_eq!(last(&l, 0xD004).map(|v| (v & 1, (v >> 1) & 0x7FFFF, v >> 24 & 1)), Some((1, 20_000, 1)));
    assert_eq!(last(&l, 0xD00C).map(|v| (v & 0x1F, v >> 5 & 0xF)), Some((13, 5)));
    assert_eq!(last(&l, 0xD0C0).map(|v| v >> 12 & 0xFFF), Some(109));
    assert_eq!(l.state().writes.iter().rev().find(|w| w.0 == 0xD000).map(|w| w.1), Some(1));
    assert!(Setting::Stc(Stc::Keep(20)).drops_events() && !Setting::Stc(Stc::Off).drops_events() && !Setting::Batch(1).drops_events());
    b.controls().apply(&Setting::Stc(Stc::Off)).expect("off");
    assert_eq!(last(&l, 0xD000), Some(0b101));
}

#[test]
fn roi_lines_keep_only_the_rectangle_and_none_is_the_full_frame() {
    let (cols, rows) = roi_words(Some(Roi { x: 32, y: 0, width: 33, height: 2 }));
    assert_eq!((cols[0], cols[1], cols[2], cols[3]), (u32::MAX, 0, !1, u32::MAX));
    assert_eq!((rows[0], rows[22]), (!3, u32::MAX));
    let (cols, rows) = roi_words(None);
    assert!(cols.iter().all(|&c| c == 0) && rows[..22].iter().all(|&r| r == 0) && rows[22] == 0x00FF_0000);
}

#[test]
fn settings_survive_a_restart() {
    use unievent_backend::Backend;
    let l = link();
    let mut b = Imx636::open(l.clone(), Options::default()).expect("open");
    b.controls().apply(&Setting::bias("diff_on", 10).unwrap()).expect("apply");
    l.state().writes.clear();
    b.restart().expect("restart");
    assert_eq!(last(&l, 0x1010), Some(protocol::bias_word(FIRMWARE_BIASES[3] + 10)), "IMX636_SETTINGS_MUST_BE_WRITTEN_AGAIN_AT_RESTART");
}

#[test]
fn a_newer_dropped_transfer_never_stands_for_an_older_one_still_queued() {
    use std::time::{Duration, Instant};
    use unievent_backend::{Backend, Poll};
    use unievent_contract::Record;
    let l = FakeLink::new(vec![0; 256 * 16], 256).hold(0);
    let mut b = Imx636::open(l.clone(), Options { queue: 4, ..Options::default() }).expect("open");
    let c = b.controls();
    let until = |what: &str, f: &dyn Fn() -> bool| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !f() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    l.release(4);
    until("four queued transfers", &|| c.mark().transfers() == 4);
    let at_write = c.mark().received();
    l.release(8);
    until("eight dropped transfers", &|| c.mark().transfers() == 12);
    assert!(b.overrun_bytes() >= at_write, "the newer drops hold at least as many bytes as the queue");
    assert_eq!(c.mark().passed(at_write), None, "IMX636_WATERMARK_MUST_FOLLOW_CAPTURE_ORDER: newer drops stand for the four transfers still queued");
    let mut data = Vec::new();
    while data.len() < 4 {
        if let Poll::Packet(p) = b.poll(Instant::now() + Duration::from_millis(50)).expect("poll") {
            if matches!(p.record, Record::RawPacket(_)) {
                data.push(p.seq);
                if data.len() < 4 {
                    assert_eq!(c.mark().passed(at_write), None, "IMX636_WATERMARK_MUST_FOLLOW_CAPTURE_ORDER: {} of 4 queued transfers published", data.len());
                }
            }
        }
    }
    assert_eq!(c.mark().passed(at_write), Some(data[3]), "the frontier passes the write at the packet holding the last queued transfer");
}
