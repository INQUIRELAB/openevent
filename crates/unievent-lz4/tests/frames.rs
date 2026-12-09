use std::io::Write;
use unievent_lz4::{decode_block, decode_frames, Block, Frame};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn records(r: &mut Rng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(16 * n);
    let mut t = 1_700_000_000_000i64;
    for _ in 0..n {
        t += (r.next() % 40) as i64;
        v.extend_from_slice(&t.to_le_bytes());
        v.extend_from_slice(&((r.next() % 346) as i16).to_le_bytes());
        v.extend_from_slice(&((r.next() % 260) as i16).to_le_bytes());
        v.extend_from_slice(&[(r.next() & 1) as u8, 0, 0, 0]);
    }
    if r.next() % 4 == 0 {
        let k = v.len() / 3;
        let e = k + 4096.min(v.len() - k);
        for b in &mut v[k..e] {
            *b = r.next() as u8;
        }
    }
    v
}

fn encode(data: &[u8], linked: bool) -> Vec<u8> {
    use lz4_flex::frame::{BlockMode, BlockSize, FrameEncoder, FrameInfo};
    let info = FrameInfo::new().block_size(BlockSize::Max64KB).block_mode(if linked { BlockMode::Linked } else { BlockMode::Independent });
    let mut e = FrameEncoder::with_frame_info(info, Vec::new());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

fn walk(f: &[u8]) -> Option<(Vec<Block<'_>>, bool)> {
    let at0 = if f[4] & 8 != 0 { 15 } else { 7 };
    let mut at = at0;
    let mut out = Vec::new();
    loop {
        let w = u32::from_le_bytes(f.get(at..at + 4)?.try_into().unwrap());
        at += 4;
        if w == 0 {
            return Some((out, f[4] & 0x20 == 0));
        }
        let n = (w & 0x7FFF_FFFF) as usize;
        if n == 0 || n > 64 << 10 {
            return None;
        }
        out.push(Block::new(f.get(at..at + n)?, w >> 31 != 0)?);
        at += n;
    }
}

fn reference(f: &[u8], linked: bool) -> Option<(Vec<u8>, u64)> {
    let at0 = if f[4] & 8 != 0 { 15 } else { 7 };
    let mut at = at0;
    let (mut out, mut zeros) = (Vec::new(), 0u64);
    loop {
        let w = u32::from_le_bytes(f[at..at + 4].try_into().unwrap());
        at += 4;
        if w == 0 {
            return Some((out, zeros));
        }
        let n = (w & 0x7FFF_FFFF) as usize;
        let b = &f[at..at + n];
        at += n;
        if w >> 31 != 0 {
            out.extend_from_slice(b);
            continue;
        }
        let history = if linked { out.len().min(64 << 10) } else { 0 };
        let (got, z) = decode_block(b, &mut out, 64 << 10, history)?;
        if got == 0 {
            return None;
        }
        zeros += z;
    }
}

#[test]
fn decode_frames_matches_block_decoder_on_valid_and_damaged_frames() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut decoded, mut refused) = (0, 0);
    for round in 0..120 {
        let mut frames = Vec::new();
        for k in 0..7 {
            let n = 256 + (r.next() % 6000) as usize;
            let data = records(&mut r, n);
            let mut f = encode(&data, (round + k) % 3 != 0);
            if round % 2 == 1 && k % 2 == 0 {
                for _ in 0..1 + r.next() % 3 {
                    let i = 11 + (r.next() as usize) % (f.len() - 15);
                    f[i] ^= 1 << (r.next() % 8);
                }
            }
            frames.push(f);
        }
        let walked: Vec<Option<(Vec<Block<'_>>, bool)>> = frames.iter().map(|f| walk(f)).collect();
        let jobs: Vec<Option<Frame<'_>>> = walked.iter().enumerate().map(|(k, w)| if k == 3 && round % 5 == 0 { None } else { w.as_ref().map(|(b, linked)| Frame { blocks: b, max: 64 << 10, linked: *linked }) }).collect();
        let mut outs = vec![Vec::new(); jobs.len()];
        let mut zeros = vec![Some(9); jobs.len()];
        decode_frames(&jobs, &mut outs, &mut zeros);
        for k in 0..jobs.len() {
            let want = match &jobs[k] {
                Some(fr) => reference(&frames[k], fr.linked),
                None => None,
            };
            match want {
                Some((bytes, z)) => {
                    assert_eq!(zeros[k], Some(z), "round {round} frame {k}");
                    assert!(outs[k] == bytes, "round {round} frame {k}: bytes differ");
                    decoded += 1;
                }
                None => {
                    assert_eq!(zeros[k], None, "round {round} frame {k}");
                    refused += 1;
                }
            }
        }
    }
    assert!(decoded > 400 && refused > 10, "decoded {decoded}, refused {refused}");
}
