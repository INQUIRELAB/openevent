use unievent_core::EventCD;
use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};

fn main() {
    let roi = Roi { x: 0, y: 0, width: 4, height: 4 };
    let state_len = Filter::<u32>::state_len(roi).unwrap();
    let mut state = vec![0u32; state_len];

    let cfg = Config {
        roi,
        mask: None,
        baf: Some(Baf {
            neighbourhood: Neighbourhood::Cross,
            min_support: 1,
            window: Window::Fixed { dt: 100 },
        }),
    };

    let mut filter = Filter::new(cfg, &mut state).unwrap();

    let events = [
        EventCD { x: 1, y: 1, p: 1, t: 1000 },
        EventCD { x: 2, y: 1, p: 0, t: 1010 },
        EventCD { x: 1, y: 2, p: 1, t: 1020 },
        EventCD { x: 3, y: 3, p: 1, t: 1200 },
    ];

    let mut keep = [false; 4];
    filter.run(&events, &mut keep).unwrap();

    let counts = filter.counts();
    println!("admitted: {}", counts.admitted);
    println!("kept:     {}", counts.kept);
    println!("closes:   {}", counts.closes());
    for (i, &k) in keep.iter().enumerate() {
        println!("  event {}: {}", i, if k { "kept" } else { "rejected" });
    }
}
