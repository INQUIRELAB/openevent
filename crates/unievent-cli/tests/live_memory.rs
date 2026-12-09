#![cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    message.into().into()
}
#[test]
fn today_live_storage_tracks_requested_buffers_and_packet_size() {
    let default = unievent_session::Config::default();
    for (nbuf, max_packet) in [(1, 4096), (32, 65536), (64, 8192), (1024, 4096), (2048, 4096)] {
        let cfg = live::live_config(nbuf, max_packet);
        let credits = (nbuf as usize).max(1024);
        assert_eq!(live::live_credits(nbuf), credits, "packet retention must have a bounded minimum and honor larger DMA requests");
        assert_eq!(
            cfg.slots,
            credits + default.reserve + 8,
            "packet budget must size storage with reserve/control capacity"
        );
        assert_eq!((cfg.slot_bytes, cfg.max_bytes), (max_packet, max_packet));
        assert_eq!(cfg.reserve, default.reserve);
        let mut builder = unievent_session::Builder::new(cfg).unwrap();
        assert!(builder
            .subscribe(
                "cli",
                unievent_session::Lane {
                    credits,
                    control: 8,
                    policy: unievent_session::Policy::Required { fail: true }
                }
            )
            .is_ok());
    }
}
