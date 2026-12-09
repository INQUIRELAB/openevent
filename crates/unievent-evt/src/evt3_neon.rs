use super::{sel, Cols, Hot, NOT_POL, NO_BASE, RUN_CLASSES, STAGE};
use core::arch::aarch64::*;

const fn compact() -> [[u8; 16]; 256] {
    let mut t = [[0xFFu8; 16]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut k, mut i) = (0, 0);
        while i < 8 {
            if (m >> i) & 1 == 1 {
                t[m][2 * k] = 2 * i as u8;
                t[m][2 * k + 1] = 2 * i as u8 + 1;
                k += 1;
            }
            i += 1;
        }
        m += 1;
    }
    t
}

static COMPACT: [[u8; 16]; 256] = compact();
static KCOUNT: [u8; 256] = kcount();

const fn kcount() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut m = 0;
    while m < 256 {
        t[m] = (m as u32).count_ones() as u8;
        m += 1;
    }
    t
}
const BITS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
const LANE0: [u16; 8] = [0xFFFF, 0, 0, 0, 0, 0, 0, 0];

#[inline(always)]
unsafe fn fill(v: uint16x8_t, m: uint16x8_t, carry: u16) -> uint16x8_t {
    unsafe {
        let c = vdupq_n_u16(carry);
        let ones = vdupq_n_u16(0xFFFF);
        let val = vbslq_u16(m, v, c);
        let have = vorrq_u16(m, vld1q_u16(LANE0.as_ptr()));
        let val = vbslq_u16(have, val, vextq_u16::<7>(c, val));
        let have = vorrq_u16(have, vextq_u16::<7>(ones, have));
        let val = vbslq_u16(have, val, vextq_u16::<6>(c, val));
        let have = vorrq_u16(have, vextq_u16::<6>(ones, have));
        vbslq_u16(have, val, vextq_u16::<4>(c, val))
    }
}

#[inline(always)]
unsafe fn time32(h: uint16x8_t, l: uint16x8_t) -> (uint32x4_t, uint32x4_t) {
    unsafe { (vorrq_u32(vshll_n_u16::<12>(vget_low_u16(h)), vmovl_u16(vget_low_u16(l))), vorrq_u32(vshll_high_n_u16::<12>(h), vmovl_high_u16(l))) }
}

/// # Safety
/// `o` is valid for writes of `cap.min(STAGE)` rows in each column.
#[inline(never)]
pub(super) unsafe fn run(rest: &mut &[u8], h: &mut Hot, offset: u64, width: u32, height: u32, o: Cols, cap: usize) -> (usize, bool) {
    let cap = cap.min(STAGE);
    let Hot { mut y, mut vb, mut time, mut last, mut counts } = *h;
    let mut r = *rest;
    let mut n = 0usize;
    let mut full = true;
    let mut scalar = 0usize;
    unsafe {
        let simple = vdupq_n_u16(1 << 0x0 | 1 << 0x2 | 1 << 0x6 | 1 << 0x8);
        let one = vdupq_n_u16(1);
        let bits = vld1q_u16(BITS.as_ptr());
        let hgt = vdupq_n_u16(height.min(0xFFFF) as u16);
        let wid = vdupq_n_u16(width.min(0xFFFF) as u16);
        let off = vdupq_n_u64(offset);
        let (f12, f11) = (vdupq_n_u16(0xFFF), vdupq_n_u16(0x7FF));
        while n < cap {
            full = false;
            if scalar == 0 && r.len() >= 16 && cap - n >= 8 {
                let w = vld1q_u16(r.as_ptr().cast());
                let ty = vshrq_n_u16::<12>(w);
                let c = vandq_u16(w, f12);
                let tbit = vshlq_u16(one, vreinterpretq_s16_u16(ty));
                {
                    let my = vtstq_u16(tbit, vdupq_n_u16(1 << 0x0));
                    let mx = vtstq_u16(tbit, vdupq_n_u16(1 << 0x2));
                    let ml = vtstq_u16(tbit, vdupq_n_u16(1 << 0x6));
                    let mh = vtstq_u16(tbit, vdupq_n_u16(1 << 0x8));
                    let same = vceqq_u16(c, vdupq_n_u16((time >> 12) as u16));
                    let other = vorrq_u16(vtstq_u16(tbit, vdupq_n_u16(!(1u16 << 0x0 | 1 << 0x2 | 1 << 0x6 | 1 << 0x8))), vbicq_u16(mh, same));
                    let low = (time & 0xFFF) as u16;
                    let yv = fill(c, my, y as u16);
                    let lv = fill(c, ml, low);
                    let lp = vextq_u16::<7>(vdupq_n_u16(low), lv);
                    let xm = vandq_u16(c, f11);
                    let bad = vorrq_u16(vorrq_u16(other, vandq_u16(my, vcgeq_u16(c, hgt))), vorrq_u16(vandq_u16(ml, vcltq_u16(c, lp)), vandq_u16(mx, vcgeq_u16(xm, wid))));
                    if vmaxvq_u16(bad) == 0 && last <= time {
                        let km = vaddvq_u16(vandq_u16(mx, bits)) as usize;
                        let idx = vld1q_u8(COMPACT[km].as_ptr());
                        let pick = |v: uint16x8_t| vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(v), idx));
                        let (cx, cy, cl) = (pick(c), pick(yv), pick(lv));
                        vst1q_u16(o.x.add(n), vandq_u16(cx, f11));
                        vst1q_u16(o.y.add(n), cy);
                        vst1_u8(o.p.add(n), vmovn_u16(vshrq_n_u16::<11>(cx)));
                        let hb = time & !0xFFF;
                        let tb = vdupq_n_u64(offset.wrapping_add(hb));
                        let (la, lb) = (vmovl_u16(vget_low_u16(cl)), vmovl_high_u16(cl));
                        let tp = o.t.add(n).cast::<u64>();
                        vst1q_u64(tp, vaddw_u32(tb, vget_low_u32(la)));
                        vst1q_u64(tp.add(2), vaddw_high_u32(tb, la));
                        vst1q_u64(tp.add(4), vaddw_u32(tb, vget_low_u32(lb)));
                        vst1q_u64(tp.add(6), vaddw_high_u32(tb, lb));
                        let k = KCOUNT[km] as usize;
                        if k > 0 {
                            last = (*tp.add(k - 1)).wrapping_sub(offset);
                        }
                        n += k;
                        y = vgetq_lane_u16::<7>(yv) as u32;
                        time = hb | vgetq_lane_u16::<7>(lv) as u64;
                        r = &r[16..];
                        continue;
                    }
                }
                let okty = vtstq_u16(tbit, simple);
                let my = vceqq_u16(ty, vdupq_n_u16(0x0));
                let mx = vceqq_u16(ty, vdupq_n_u16(0x2));
                let ml = vceqq_u16(ty, vdupq_n_u16(0x6));
                let mh = vceqq_u16(ty, vdupq_n_u16(0x8));
                let (high, low) = ((time >> 12) as u16, (time & 0xFFF) as u16);
                let yv = fill(c, my, y as u16);
                let hv = fill(c, mh, high);
                let hp = vextq_u16::<7>(vdupq_n_u16(high), hv);
                let kchg = vbicq_u16(mh, vceqq_u16(c, hp));
                let lv = fill(vandq_u16(c, ml), vorrq_u16(ml, kchg), low);
                let (ta, tb) = time32(hv, lv);
                let tin = vdupq_n_u32(time as u32);
                let down = vorrq_u32(vcltq_u32(ta, vextq_u32::<3>(tin, ta)), vcltq_u32(tb, vextq_u32::<3>(ta, tb)));
                let bad = vorrq_u16(vmvnq_u16(okty), vorrq_u16(vandq_u16(my, vcgeq_u16(c, hgt)), vandq_u16(mh, vcltq_u16(c, hp))));
                if vmaxvq_u16(bad) == 0 && vmaxvq_u32(down) == 0 && last <= time {
                    let km = vaddvq_u16(vandq_u16(mx, bits)) as usize;
                    let idx = vld1q_u8(COMPACT[km].as_ptr());
                    let pick = |v: uint16x8_t| vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(v), idx));
                    let (cx, cy, ch, cl) = (pick(c), pick(yv), pick(hv), pick(lv));
                    vst1q_u16(o.x.add(n), vandq_u16(cx, f11));
                    vst1q_u16(o.y.add(n), cy);
                    vst1_u8(o.p.add(n), vmovn_u16(vshrq_n_u16::<11>(cx)));
                    let (a, b) = time32(ch, cl);
                    let tp = o.t.add(n).cast::<u64>();
                    vst1q_u64(tp, vaddq_u64(vmovl_u32(vget_low_u32(a)), off));
                    vst1q_u64(tp.add(2), vaddq_u64(vmovl_high_u32(a), off));
                    vst1q_u64(tp.add(4), vaddq_u64(vmovl_u32(vget_low_u32(b)), off));
                    vst1q_u64(tp.add(6), vaddq_u64(vmovl_high_u32(b), off));
                    let xw = vandq_u16(mx, vcgeq_u16(vandq_u16(c, f11), wid));
                    counts += (vaddvq_u16(vandq_u16(xw, one)) as u64) << 32;
                    let k = km.count_ones() as usize;
                    if k > 0 {
                        last = (*tp.add(k - 1)).wrapping_sub(offset);
                    }
                    n += k;
                    y = vgetq_lane_u16::<7>(yv) as u32;
                    time = vgetq_lane_u32::<3>(tb) as u64;
                    r = &r[16..];
                    continue;
                }
                scalar = 8;
            }
            scalar = scalar.saturating_sub(1);
            let Some((head, tail)) = r.split_first_chunk::<2>() else { break };
            let w = u16::from_le_bytes(*head) as u32;
            let (ty, c) = (w >> 12, w & 0xFFF);
            if RUN_CLASSES >> ty & 1 == 0 {
                if ty != 0x4 || cap - n < 32 {
                    full = ty == 0x4;
                    break;
                }
                let [_, _, b0, b1, c0, c1, tail3 @ ..] = r else { break };
                let (b, d) = (u16::from_le_bytes([*b0, *b1]) as u32, u16::from_le_bytes([*c0, *c1]) as u32);
                let base = vb & (NO_BASE | NOT_POL);
                if (b & 0xF000 | (d & 0xF000) << 4) != 0x5_4000 || base + 32 > width {
                    break;
                }
                let mut m = c | (b & 0xFFF) << 12 | (d & 0xFF) << 24;
                let any = m != 0;
                counts += (any & (time < last)) as u64;
                last = sel(any, time, last);
                let (yy, pp, t) = (y as u16, (vb >> 11 & 1) as u8, time.wrapping_add(offset) as i64);
                while m != 0 {
                    o.x.add(n).write(base as u16 + m.trailing_zeros() as u16);
                    o.y.add(n).write(yy);
                    o.p.add(n).write(pp);
                    o.t.add(n).write(t);
                    m &= m - 1;
                    n += 1;
                }
                vb = vb.wrapping_add(32);
                r = tail3;
                continue;
            }
            let (is_y, is_x, is_vb, is_tl, is_th) = (ty == 0x0, ty == 0x2, ty == 0x3, ty == 0x6, ty == 0x8);
            let c64 = c as u64;
            if (is_y & (c >= height)) | (is_th & (c64 < time >> 12)) {
                break;
            }
            y = sel(is_y, c, y);
            vb = sel(is_vb, c, vb);
            time = sel(is_th & (c64 != time >> 12), c64 << 12, time);
            time = sel(is_tl, time & !0xFFF | c64, time);
            let x = c & 0x7FF;
            o.x.add(n).write(x as u16);
            o.y.add(n).write(y as u16);
            o.p.add(n).write((c >> 11) as u8);
            o.t.add(n).write(time.wrapping_add(offset) as i64);
            n += is_x as usize;
            counts += (is_x & (time < last)) as u64 | ((is_x & (x >= width)) as u64) << 32;
            last = sel(is_x, time, last);
            r = tail;
        }
    }
    *rest = r;
    *h = Hot { y, vb, time, last, counts };
    (n, full || n == cap)
}
