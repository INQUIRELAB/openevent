//! Contract pins from the vendor wire formats through Studio's production renderer.
//! These tests were green before this run: they do not establish optical ground truth.
use super::{Mode, Pol, RenderCfg, Renderer};
use unievent_core::{Each, Geometry};
use unievent_evt::{Decoder, Evt21Decoder, Evt2Decoder, Evt3Decoder, WordOrder};

fn decoded_plane(mut decoder: impl Decoder, bytes: &[u8]) -> super::Plane {
    let mut renderer = Renderer::new(64, 2);
    {
        let mut sink = Each::new(|x, y, polarity, t| renderer.acc.push(x, y, polarity, t));
        // Carry every wire word across calls as well as the polarity through the real decoder.
        for chunk in bytes.chunks(3) {
            decoder.decode(chunk, &mut sink);
        }
        decoder.finish(&mut sink);
    }
    renderer.advance(2);
    let cfg = RenderCfg { mode: Mode::Polarity, polarity: Pol::Both, window_us: 1_000, afterglow: false, ..RenderCfg::default() };
    renderer.main_plane(&cfg, 2).0
}

#[test]
fn today_genx_native_evt21_sign_reaches_studio_plane() {
    // EVT21 native GenX320: type 1 = increased illumination; type 0 = decreased.
    // TIME_HIGH(1), POS(t=1,x=1,y=0), NEG(t=2,x=2,y=0), all whole-u64 LE.
    let words = [0x8000_0001_0000_0000u64, 0x1040_0000_0000_0002, 0x0080_0000_0000_0004];
    let bytes: Vec<_> = words.into_iter().flat_map(u64::to_le_bytes).collect();
    let plane = decoded_plane(Evt21Decoder::new().with_word_order(WordOrder::Native).with_geometry(64, 2), &bytes);
    assert_eq!((plane.data[1], plane.data[2]), (0x80 | 127, 127), "GENX_EVT21_ON_OFF_MUST_REACH_PLANE");
}

#[test]
fn today_evt2_sign_reaches_studio_plane() {
    // EVT2 type 1 = POS and type 0 = NEG; ts6 at 27..22, x at 21..11.
    let words = [0x8000_0001u32, 0x1040_0800, 0x0080_1000];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let plane = decoded_plane(Evt2Decoder::new().with_geometry(Geometry::new(64, 2)), &bytes);
    assert_eq!((plane.data[1], plane.data[2]), (0x80 | 127, 127), "EVT2_ON_OFF_MUST_REACH_PLANE");
}

#[test]
fn today_evt3_sign_reaches_studio_plane() {
    // EVT3 ADDR_X bit 11: 1 = POS and 0 = NEG; low timestamp then row then x.
    let words = [0x8000u16, 0x6001, 0x0000, 0x2801, 0x6002, 0x2002];
    let bytes: Vec<_> = words.into_iter().flat_map(u16::to_le_bytes).collect();
    let plane = decoded_plane(Evt3Decoder::new(Geometry::new(64, 2)), &bytes);
    assert_eq!((plane.data[1], plane.data[2]), (0x80 | 127, 127), "EVT3_ON_OFF_MUST_REACH_PLANE");
}
