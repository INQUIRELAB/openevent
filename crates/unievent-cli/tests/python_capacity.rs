// The same internal helper configures Python Camera and replay before Builder::new.
#[path = "../../unievent-py/src/live_capacity.rs"]
mod capacity;

#[test]
fn today_python_live_pool_tracks_requested_credits() {
    let max_packet = unievent_backend_genx320::Options::default().max_packet as usize;
    for credits in [1, 32, 1000, 2048] {
        let cfg = capacity::session_config(credits, max_packet).unwrap();
        assert_eq!(cfg.slots, credits + cfg.reserve + capacity::CONTROL, "Python live slots must follow requested lane credits");
        assert_eq!((cfg.slot_bytes, cfg.max_bytes), (max_packet, max_packet), "Python pool must hold each backend packet without growing");
        let mut builder = unievent_session::Builder::new(cfg).unwrap();
        let lane = unievent_session::Lane { credits, control: capacity::CONTROL, policy: unievent_session::Policy::Required { fail: true } };
        assert!(builder.subscribe("python", lane).is_ok(), "requested Python lane credits must be admitted: {credits}");
    }
    assert!(capacity::session_config(usize::MAX, max_packet).is_err(), "Python credits overflow must return an error");
}
