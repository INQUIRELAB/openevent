use unievent_core::Geometry;
use unievent_repr::{
    represent_into, represent_voxel_sparse, Interp, Normalize, Polarity, Repr,
    Tensor, TimeWindow, VoxelCfg,
};
use unievent_stream::EventSlice;

fn main() {
    let geo = Geometry::new(4, 4);
    let xs: Vec<u16> = vec![0, 1, 2, 1, 0];
    let ys: Vec<u16> = vec![0, 1, 2, 1, 0];
    let ts: Vec<i64> = vec![100, 200, 300, 400, 500];
    let ps: Vec<u8> = vec![1, 0, 1, 1, 0];
    let slice = EventSlice { x: &xs, y: &ys, t: &ts, p: &ps, geometry: geo };

    let cfg = VoxelCfg {
        bins: 3,
        interp: Interp::Nearest,
        normalize: Normalize::None,
        polarity: Polarity::Split,
        window: TimeWindow::All,
    };

    // Dense path.
    let mut dense = Tensor::default();
    let report_d = represent_into(&slice, &Repr::Voxel(cfg), &mut dense).unwrap();
    println!("dense shape: {:?}, used: {}", dense.shape, report_d.used);

    // Sparse path.
    let (sparse, report_s) = represent_voxel_sparse(&slice, &cfg, 1).unwrap();
    println!("sparse shape: {:?}, nnz: {}, used: {}", sparse.shape, sparse.nnz(), report_s.used);

    // Densify the sparse tensor and compare.
    let mut from_sparse = Tensor::default();
    sparse.to_dense_into(&mut from_sparse).unwrap();
    let agree = dense.data == from_sparse.data && dense.shape == from_sparse.shape;
    println!("dense == sparse.to_dense: {agree}");

    // Buffer reuse: represent_into reuses the allocation.
    let cap_before = dense.data.capacity();
    let _report = represent_into(&slice, &Repr::Voxel(cfg), &mut dense).unwrap();
    println!("capacity reused: {}", dense.data.capacity() == cap_before);

    // SparseTensor::to_dense_into also reuses.
    let cap_before = from_sparse.data.capacity();
    sparse.to_dense_into(&mut from_sparse).unwrap();
    println!("sparse to_dense_into reused: {}", from_sparse.data.capacity() == cap_before);
}
