//! Admission: any sequence of packets (re-addressed to the linked declaration so they reach the cross-packet rules).
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_backend::Backend;
use unievent_backend_replay::{Mode, Options, Replay};
use unievent_contract::{Admission, Packet, Verdict};
use unievent_core::{BootId, StreamId};
use unievent_fuzz::ctl;
use unievent_raw::FormatSpec;

fuzz_target!(|data: &[u8]| {
    let Some(([flags], mut rest)) = ctl::<1>(data) else { return };
    let o = Options { stream: StreamId(1), boot: BootId(1), sensor: "fuzz", window: 100, max_packet: 512, mode: Mode::Freewheel };
    let spec = FormatSpec::parse("EVT21;width=320;height=320").unwrap();
    let replay = Replay::open_format(&[], spec, o).unwrap();
    let decl = replay.contract();
    let mut adm = Admission::new(&decl);
    // Packets: a length byte, then that many bytes of unsealed packet.
    while let Some(([len], tail)) = ctl::<1>(rest) {
        let (body, next) = tail.split_at((len as usize * 2).min(tail.len()));
        rest = next;
        let Ok(mut p) = Packet::decode_unsealed(body) else { continue };
        if flags & 1 != 0 {
            p.stream = decl.identity.stream;
            p.boot = decl.identity.boot;
            p.contract = decl.digest();
        }
        if flags & 2 != 0 {
            p.coverage = unievent_contract::Coverage::Packet;
        }
        let before = adm.state();
        match adm.admit(&p) {
            Verdict::Admitted { .. } => assert!(adm.state().seq >= before.seq, "admission moved the seq back"),
            Verdict::Refused(_) => assert_eq!(adm.state(), before, "a refused packet changed the state"),
        }
        if let Ok(again) = Admission::new(&decl).resume(adm.state(), adm.state().seq, 0, 0) {
            let _ = again.state();
        }
    }
});
