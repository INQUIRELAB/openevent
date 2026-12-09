use unievent_core::EventCD;
use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};

fn main() {
    let roi = Roi { x: 0, y: 0, width: 8, height: 8 };
    let state_len = Filter::<u32>::state_len(roi).unwrap();
    let mut state = vec![0u32; state_len];

    let cfg = Config {
        roi,
        mask: None,
        baf: Some(Baf {
            neighbourhood: Neighbourhood::Cross,
            min_support: 1,
            window: Window::Fixed { dt: 200 },
        }),
    };
    let mut filter = Filter::new(cfg, &mut state).unwrap();

    // Phase 1: four events, two neighbours within dt.
    let phase1 = [
        EventCD { x: 3, y: 3, p: 1, t: 1000 },
        EventCD { x: 4, y: 3, p: 0, t: 1010 },
        EventCD { x: 3, y: 4, p: 1, t: 1020 },
        EventCD { x: 7, y: 7, p: 1, t: 1300 },
    ];
    let mut keep = [false; 4];
    filter.run(&phase1, &mut keep).unwrap();
    let c = filter.counts();
    println!("phase 1:     admitted {}, kept {}, unsupported {}", c.admitted, c.kept, c.unsupported);

    // Gap: some input was lost.
    filter.gap();
    let phase2 = [
        EventCD { x: 3, y: 3, p: 1, t: 2000 },
        EventCD { x: 4, y: 3, p: 0, t: 2010 },
    ];
    let mut keep2 = [false; 2];
    filter.run(&phase2, &mut keep2).unwrap();
    let c = filter.counts();
    println!("after gap:   admitted {}, kept {}, unsupported_uncertain {}", c.admitted, c.kept, c.unsupported_uncertain);

    // Reset: a new clock epoch (timestamps restart).
    filter.reset();
    let phase3 = [
        EventCD { x: 3, y: 3, p: 1, t: 100 },
        EventCD { x: 4, y: 3, p: 0, t: 110 },
    ];
    let mut keep3 = [false; 2];
    filter.run(&phase3, &mut keep3).unwrap();
    let c = filter.counts();
    println!("after reset: admitted {}, kept {}, unsupported_uncertain {}, undeclared_resets {}", c.admitted, c.kept, c.unsupported_uncertain, c.undeclared_resets);

    // Configure: shrink the ROI mid-stream.
    let small_roi = Roi { x: 2, y: 2, width: 4, height: 4 };
    let new_cfg = Config { roi: small_roi, mask: None, baf: cfg.baf };
    filter.configure(new_cfg).unwrap();
    let phase4 = [
        EventCD { x: 3, y: 3, p: 1, t: 500 },
        EventCD { x: 4, y: 3, p: 0, t: 510 },
        EventCD { x: 0, y: 0, p: 1, t: 520 },
    ];
    let mut keep4 = [false; 3];
    filter.run(&phase4, &mut keep4).unwrap();
    let c = filter.counts();
    println!("after configure: admitted {}, kept {}, outside_roi {}", c.admitted, c.kept, c.outside_roi);
    println!("closes: {}", c.closes());
}
