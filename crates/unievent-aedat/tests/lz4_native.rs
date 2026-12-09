//! The reader's LZ4 path decodes every frame to one result whichever block decoder
//! the build has (LZ4 1.10's C decoder with feature `native-lz4`, the default; the Rust decoder without it; the gate
//! runs this file in both builds): the bytes of `lz4_flex`'s `FrameDecoder`, or a refusal where it refuses, for
//! frames from lz4_flex's encoder in every block size, mode and checksum setting, then cut, with flipped bytes,
//! trailing bytes, a wrong content size, empty blocks and hand-made blocks; a match with offset 0, which the LZ4 format
//! forbids and lz4_flex refuses, decodes as the C library decodes it, as zero bytes, and is counted. With the C decoder
//! built in, the Rust decoder also gives the C decoder's bytes, count or refusal for every block, valid or damaged, at
//! every distance from the end of its output. Falsifies: "an LZ4 frame decodes, or counts its zero offsets,
//! differently by feature".

use lz4_flex::frame::{BlockMode, BlockSize, FrameDecoder, FrameEncoder, FrameInfo};
use std::io::{Read, Write};
use unievent_aedat::codec::Codecs;
use unievent_aedat::Compression;

fn reference(raw: &[u8], limit: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    FrameDecoder::new(raw).take(limit as u64 + 1).read_to_end(&mut out).ok()?;
    (out.len() <= limit).then_some(out)
}

/// The reader's result: the bytes and the matches with offset 0 they held.
fn reader(codecs: &mut Codecs, raw: &[u8], limit: usize) -> Option<(Vec<u8>, u64)> {
    let mut out = vec![7; 3];
    codecs.expand(Compression::Lz4, raw, &mut out, limit as u64).ok().map(|()| (out, codecs.zero_offsets()))
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Event-like bytes (16-byte records, slowly changing) with a share of noise, `n` bytes.
fn data(n: usize, r: &mut Rng) -> Vec<u8> {
    (0..n).map(|i| if r.below(8) == 0 { r.below(256) as u8 } else { (i / 16 % 7) as u8 ^ (i % 16) as u8 }).collect()
}

fn encode(info: FrameInfo, d: &[u8]) -> Vec<u8> {
    let mut e = FrameEncoder::with_frame_info(info, Vec::new());
    e.write_all(d).unwrap();
    e.finish().unwrap()
}

/// The frame header checksum: the second byte of xxh32 over the descriptor.
fn hc(descriptor: &[u8]) -> u8 {
    (twox_hash::XxHash32::oneshot(0, descriptor) >> 8) as u8
}

/// A frame of flags `flg` (64 KB blocks) of the uncompressed block "wxyz", then the compressed block `body`.
fn after_wxyz(flg: u8, body: &[u8]) -> Vec<u8> {
    let mut f = vec![0x04, 0x22, 0x4D, 0x18, flg, 0x40];
    f.push(hc(&f[4..6]));
    f.extend_from_slice(&0x8000_0004u32.to_le_bytes());
    f.extend_from_slice(b"wxyz");
    if flg & 0x10 != 0 {
        f.extend_from_slice(&twox_hash::XxHash32::oneshot(0, b"wxyz").to_le_bytes());
    }
    f.extend_from_slice(&(body.len() as u32).to_le_bytes());
    f.extend_from_slice(body);
    if flg & 0x10 != 0 {
        f.extend_from_slice(&twox_hash::XxHash32::oneshot(0, body).to_le_bytes());
    }
    f.extend_from_slice(&0u32.to_le_bytes());
    f
}

#[test]
fn today_s1_lz4_frames_decode_alike() {
    let mut r = Rng(0x1234_5678);
    let mut codecs = Codecs::default();
    let mut frames = Vec::new();
    for size in [BlockSize::Max64KB, BlockSize::Max256KB] {
        for mode in [BlockMode::Linked, BlockMode::Independent] {
            for (cc, bc, cs) in [(false, false, false), (false, false, true), (true, false, false), (false, true, false)] {
                for n in [0usize, 1, 100, 70_000, 300_000] {
                    let d = data(n, &mut r);
                    let mut info = FrameInfo::new().block_size(size).block_mode(mode).content_checksum(cc).block_checksums(bc);
                    if cs {
                        info = info.content_size(Some(n as u64));
                    }
                    frames.push(encode(info, &d));
                }
            }
        }
    }
    // incompressible data takes uncompressed blocks
    frames.push(encode(FrameInfo::new(), &(0..100_000).map(|_| r.below(256) as u8).collect::<Vec<_>>()));
    let mut cases: Vec<(String, Vec<u8>, usize)> = Vec::new();
    for (k, f) in frames.iter().enumerate() {
        cases.push((format!("frame {k}"), f.clone(), 1 << 30));
        cases.push((format!("frame {k}, limit"), f.clone(), 50_000));
        let cuts: Vec<usize> = if f.len() < 400 { (0..f.len()).collect() } else { (0..40).map(|_| r.below(f.len() as u64) as usize).collect() };
        for c in cuts {
            cases.push((format!("frame {k} cut at {c}"), f[..c].to_vec(), 1 << 30));
        }
        let flips = if f.len() < 400 { f.len() } else { 60 };
        for i in 0..flips {
            let mut g = f.clone();
            let at = if f.len() < 400 { i } else { r.below(f.len() as u64) as usize };
            g[at] ^= 1 << r.below(8);
            cases.push((format!("frame {k}, byte {at} flipped"), g, 1 << 30));
        }
        let mut g = f.clone();
        g.extend_from_slice(&[1, 2, 3, 4, 5]);
        cases.push((format!("frame {k}, trailing bytes"), g, 1 << 30));
        let mut g = f.clone();
        g.extend_from_slice(f);
        cases.push((format!("frame {k} twice"), g, 1 << 30));
    }
    // a declared content size one byte off, with its header checksum made right
    let d = data(5000, &mut r);
    let mut f = encode(FrameInfo::new().content_size(Some(5000)), &d);
    f[6..14].copy_from_slice(&5001u64.to_le_bytes());
    f[14] = hc(&f[4..14]);
    cases.push(("content size one byte off".into(), f, 1 << 30));
    // an empty uncompressed block in the middle, then hand-made blocks after a valid header (linked, 64 KB, no flags)
    let head = |b: &mut Vec<u8>| {
        b.extend_from_slice(&[0x04, 0x22, 0x4D, 0x18, 0x40, 0x40]);
        let c = hc(&b[4..6]);
        b.push(c);
    };
    let block = |b: &mut Vec<u8>, word: u32, body: &[u8]| {
        b.extend_from_slice(&word.to_le_bytes());
        b.extend_from_slice(body);
    };
    let lit = [0x50u8, b'a', b'b', b'c', b'd', b'e']; // five literals, no match
    let mut f = Vec::new();
    head(&mut f);
    block(&mut f, 0x8000_0003, b"xyz");
    block(&mut f, 0x8000_0000, &[]);
    block(&mut f, lit.len() as u32, &lit);
    block(&mut f, 0, &[]);
    cases.push(("empty uncompressed block".into(), f, 1 << 30));
    // lz4_flex stops at an empty block inside the frame: a checksummed frame (lz4_flex's path) right after it
    cases.push(("a checksummed frame after an empty block".into(), frames[12].clone(), 1 << 30));
    // a compressed block that decodes to nothing (one token, no literal, no match), then a block
    let mut f = Vec::new();
    head(&mut f);
    block(&mut f, 0x8000_0003, b"xyz");
    block(&mut f, 1, &[0x00]);
    block(&mut f, 0x8000_0003, b"abc");
    block(&mut f, 0, &[]);
    cases.push(("zero-output block, then a block".into(), f, 1 << 30));
    cases.push(("a checksummed frame after a zero-output block".into(), frames[12].clone(), 1 << 30));
    // matches past the start, into the previous block (linked) or not (independent), at the end, literals past the end
    for (name, body) in [
        ("offset past the start", vec![0x40, b'a', b'b', b'c', b'd', 9, 0, 0x50, 1, 2, 3, 4, 5]),
        ("offset into the previous block", vec![0x00, 3, 0, 0x50, 1, 2, 3, 4, 5]),
        ("match at the end", vec![0x40, b'a', b'b', b'c', b'd', 4, 0]),
        ("literal run past the block", vec![0x90, b'a', b'b']),
    ] {
        for flg in [0x40u8, 0x60] {
            cases.push((format!("{name}, flags {flg:#x}"), after_wxyz(flg, &body), 1 << 30));
        }
    }
    assert!(frames[12].len() > 7 && frames[12][4] & 0x04 != 0, "frame 12 carries a content checksum");
    let mut decoded = 0;
    for (name, raw, limit) in &cases {
        let (want, got) = (reference(raw, *limit), reader(&mut codecs, raw, *limit));
        decoded += got.is_some() as usize;
        assert!(got.as_ref().map(|g| &g.0) == want.as_ref(), "{name}: the reader gave {:?} bytes, lz4_flex {:?}", got.as_ref().map(|g| g.0.len()), want.as_ref().map(Vec::len));
        assert!(got.as_ref().map_or(true, |g| g.1 == 0), "{name}: zero offsets counted in a frame that has none");
    }
    assert!(decoded > frames.len(), "only {decoded} of {} cases decoded", cases.len());
    // matches with offset 0: zero bytes, counted, in a linked and an independent frame; a checksummed frame (which
    // lz4_flex reads) refuses them, as lz4_flex does
    let z = |n: usize| vec![0u8; n];
    for (name, body, want, zeros) in [
        ("one", vec![0x40, b'a', b'b', b'c', b'd', 0, 0, 0x50, 1, 2, 3, 4, 5], [&b"abcd"[..], &z(4)[..], &[1u8, 2, 3, 4, 5][..]].concat(), 1u64),
        ("a long one", vec![0x4F, b'a', b'b', b'c', b'd', 0, 0, 10, 0x50, 1, 2, 3, 4, 5], [&b"abcd"[..], &z(29)[..], &[1u8, 2, 3, 4, 5][..]].concat(), 1),
        ("two", vec![0x40, b'a', b'b', b'c', b'd', 0, 0, 0x11, b'e', 0, 0, 0x50, 1, 2, 3, 4, 5], [&b"abcd"[..], &z(4)[..], &b"e"[..], &z(5)[..], &[1u8, 2, 3, 4, 5][..]].concat(), 2),
        ("at the start", vec![0x00, 0, 0, 0x50, 1, 2, 3, 4, 5], [&z(4)[..], &[1u8, 2, 3, 4, 5][..]].concat(), 1),
    ] {
        for flg in [0x40u8, 0x60] {
            let raw = after_wxyz(flg, &body);
            let want = [&b"wxyz"[..], &want[..]].concat();
            assert_eq!(reader(&mut codecs, &raw, 1 << 30), Some((want, zeros)), "offset 0, {name}, flags {flg:#x}: bytes or count");
            assert!(reference(&raw, 1 << 30).is_none(), "offset 0, {name}: lz4_flex decoded it");
        }
        assert_eq!(reader(&mut codecs, &after_wxyz(0x50, &body), 1 << 30), None, "offset 0, {name}, a checksummed frame: decoded");
    }
}

/// Blocks from lz4_flex's block encoder (with and without a dictionary), then cut, flipped and overwritten, random
/// bytes, and hand-made blocks at the end rules, each decoded with every history and an output room from far past its
/// size to below it.
#[cfg(feature = "native-lz4")]
#[test]
fn today_s1_lz4_rust_decoder_equals_c_decoder() {
    use unievent_aedat::lz4block;
    let mut r = Rng(0xC0DE_C0DE);
    let mut blocks: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for n in [0usize, 1, 4, 5, 12, 13, 16, 17, 30, 64, 100, 1000, 4000, 20_000] {
        let d = data(n, &mut r);
        let dict = data(1 + r.below(3000) as usize, &mut r);
        blocks.push((Vec::new(), lz4_flex::block::compress(&d)));
        blocks.push((dict.clone(), lz4_flex::block::compress_with_dict(&d, &dict)));
    }
    let base: Vec<(Vec<u8>, Vec<u8>)> = blocks.clone();
    for (dict, b) in &base {
        for _ in 0..30 {
            let mut g = b.clone();
            match r.below(4) {
                0 if !g.is_empty() => g.truncate(r.below(g.len() as u64) as usize),
                1 if !g.is_empty() => {
                    let at = r.below(g.len() as u64) as usize;
                    g[at] ^= 1 << r.below(8);
                }
                2 if g.len() > 2 => {
                    // an offset of 0 or a random one where a pair of bytes was
                    let at = r.below(g.len() as u64 - 1) as usize;
                    let v = if r.below(2) == 0 { 0 } else { r.below(65536) as u16 };
                    g[at..at + 2].copy_from_slice(&v.to_le_bytes());
                }
                _ => g = (0..1 + r.below(64)).map(|_| r.below(256) as u8).collect(),
            }
            blocks.push((dict.clone(), g));
        }
    }
    // hand-made blocks at the end rules: literals, one match (a long one with its length bytes) and last literals of
    // 0 to 6 bytes, so the match, its length bytes and the literals end at and around the limits near both ends
    for lits in [1usize, 5, 15, 16] {
        for ml in [4usize, 18, 19, 19 + 255, 19 + 2 * 255, 19 + 4 * 255] {
            for last in 0..7u8 {
                for offset in [0, 1, lits as u16] {
                    let mut g = vec![((lits.min(15) as u8) << 4) | (ml - 4).min(15) as u8];
                    if lits >= 15 {
                        g.push((lits - 15) as u8);
                    }
                    g.extend((1..=lits).map(|i| i as u8));
                    g.extend_from_slice(&offset.to_le_bytes());
                    if ml - 4 >= 15 {
                        g.extend(std::iter::repeat(255).take((ml - 19) / 255));
                        g.push(((ml - 19) % 255) as u8);
                    }
                    g.push(last << 4);
                    g.extend(0xA0..0xA0 + last);
                    blocks.push((Vec::new(), g));
                }
            }
        }
    }
    let mut seen = [0usize; 3];
    for (k, (dict, b)) in blocks.iter().enumerate() {
        let size = lz4block::decode_block(b, &mut dict.clone(), 1 << 20, dict.len()).map_or(64, |(n, _)| n);
        let rooms = [1 << 16, size + 64, size + 13, size + 12, size + 5, size + 1, size, size.saturating_sub(1), 0];
        for room in rooms {
            for history in [0, dict.len() / 2, dict.len()] {
                let (mut c, mut rust) = (dict.clone(), dict.clone());
                let got = (unievent_lz4::decode_block(b, &mut c, room, history), lz4block::decode_block(b, &mut rust, room, history));
                assert!(got.0 == got.1 && c == rust, "block {k}, room {room}, history {history}: the C decoder gave {:?}, the Rust one {:?}", got.0, got.1);
                seen[match got.0 { None => 0, Some((_, 0)) => 1, Some(_) => 2 }] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&n| n > 50), "refused, decoded and decoded with a zero offset: {seen:?}");
}
