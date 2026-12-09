//! Exercise the bundled C decoder's input/output bounds and dependent-block dictionary under sanitizers.
use unievent_lz4::decode_block;

#[test]
fn today_native_lz4_preserves_history_and_refuses_short_output() {
    let mut out = b"prefix-abcd".to_vec();
    let block = [0x08, 4, 0, 0x50, b'h', b'e', b'l', b'l', b'o'];
    let before = out.clone();
    for max in 0..17 {
        assert_eq!(decode_block(&block, &mut out, max, 4), None);
        assert_eq!(out, before, "a refused native block changed initialized output");
    }
    assert_eq!(decode_block(&block, &mut out, 17, 4), Some((17, 0)), "LZ4_HISTORY_MUST_REACH_NATIVE_DECODER");
    assert_eq!(out, b"prefix-abcdabcdabcdabcdhello");
    let before = out.clone();
    assert_eq!(decode_block(&[0xf0], &mut out, 32, usize::MAX), None);
    assert_eq!(out, before);
    let literal = [0x50, b'w', b'o', b'r', b'l', b'd'];
    assert_eq!(decode_block(&literal, &mut out, 5, 0), Some((5, 0)));
    assert!(out.ends_with(b"helloworld"));
}
