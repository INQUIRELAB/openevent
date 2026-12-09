use unievent_repr::{SparseTensor, Tensor, voxel_to_sparse_v0};
#[test]
fn today_sparse_dense_conversion_validates_public_fields() {
    for sparse in [
        SparseTensor { shape: vec![1,1,1], indices: vec![1], values: vec![1.] },
        SparseTensor { shape: vec![usize::MAX,2,2], indices: vec![], values: vec![] },
        SparseTensor { shape: vec![1,1,1], indices: vec![0], values: vec![] },
    ] {
        let result = std::panic::catch_unwind(|| sparse.to_dense());
        assert!(matches!(result, Ok(ref t) if t.data.is_empty() && t.shape.is_empty()), "malformed sparse tensor panicked or became an apparently valid dense tensor");
    }
}
#[test]
fn today_sparse_coords_validates_empty_and_zero_shapes() {
    let result = std::panic::catch_unwind(|| SparseTensor::default().coords(0));
    assert!(result.is_ok(), "default sparse coords panicked");
}
#[test]
fn today_voxel_sparse_conversion_validates_data_length() {
    for t in [Tensor { shape: vec![2,1,1,1], data: vec![] }, Tensor { shape: vec![2,usize::MAX,2,2], data: vec![] }] {
        let result = std::panic::catch_unwind(|| voxel_to_sparse_v0(&t));
        assert!(matches!(result, Ok(Err(_))), "voxel conversion panicked or accepted inconsistent fields");
    }
}
