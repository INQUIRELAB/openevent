use unievent_core::Geometry;
use unievent_repr::{
    represent, EventCountCfg, Polarity, Repr, TimeWindow,
    TimeSurfaceCfg, Decay, TimeRef, VoxelCfg, Interp, Normalize,
};
use unievent_stream::EventSlice;

fn main() {
    let geo = Geometry::new(4, 4);
    let events_x: Vec<u16> = vec![0, 1, 2, 1, 0];
    let events_y: Vec<u16> = vec![0, 1, 2, 1, 0];
    let events_t: Vec<i64> = vec![100, 200, 300, 400, 500];
    let events_p: Vec<u8> = vec![1, 0, 1, 1, 0];
    let slice = EventSlice {
        x: &events_x, y: &events_y, t: &events_t, p: &events_p,
        geometry: geo,
    };

    // Event count
    let ec = Repr::EventCount(EventCountCfg {
        polarity: Polarity::Split,
        window: TimeWindow::All,
    });
    let (tensor, report) = represent(&slice, &ec).unwrap();
    println!("event_count shape: {:?}, used: {}", tensor.shape, report.used);

    // Time surface
    let ts = Repr::TimeSurface(TimeSurfaceCfg {
        tau_us: 1000.0,
        t_ref: TimeRef::LastEvent,
        decay: Decay::Exponential,
        polarity: Polarity::Merged,
        window: TimeWindow::All,
    });
    let (tensor, report) = represent(&slice, &ts).unwrap();
    println!("time_surface shape: {:?}, used: {}", tensor.shape, report.used);

    // Voxel grid
    let vx = Repr::Voxel(VoxelCfg {
        bins: 3,
        interp: Interp::Nearest,
        normalize: Normalize::None,
        polarity: Polarity::Split,
        window: TimeWindow::All,
    });
    let (tensor, report) = represent(&slice, &vx).unwrap();
    println!("voxel shape: {:?}, used: {}", tensor.shape, report.used);
}
