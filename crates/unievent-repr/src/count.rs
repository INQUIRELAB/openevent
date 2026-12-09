#![allow(missing_docs)]

use crate::{filled_within, mem_available, ReprError};
use unievent_core::{ClockEpoch, Excluded, Geometry, Sink, Timestamp};

pub struct CountImageSink {
    w: usize,
    h: usize,
    counts: Vec<u32>,
    out_of_geometry: u64,
    excluded: Excluded,
    overflow: bool,
}

impl CountImageSink {
    pub fn new(geometry: Geometry) -> Result<Self, ReprError> {
        Self::new_within(geometry, mem_available)
    }

    fn new_within(geometry: Geometry, available: impl FnOnce() -> Option<u64>) -> Result<Self, ReprError> {
        let (w, h) = (geometry.width as usize, geometry.height as usize);
        let cells = w.checked_mul(h).and_then(|n| n.checked_mul(2)).and_then(|n| n.checked_add(32)).ok_or(ReprError::OutOfMemory { cells: usize::MAX })?;
        Ok(Self { w, h, counts: filled_within(cells, 0u32, available)?, out_of_geometry: 0, excluded: Excluded::default(), overflow: false })
    }

    pub fn counts(&self) -> &[u32] {
        &self.counts[..2 * self.w * self.h]
    }

    pub fn overflowed(&self) -> bool {
        self.overflow
    }

    pub fn checked_counts(&self) -> Result<&[u32], ReprError> {
        if self.overflow {
            return Err(ReprError::BadInput(format!("a pixel received more than {} events; its count stopped at that value", u32::MAX)));
        }
        Ok(self.counts())
    }

    pub fn shape(&self) -> [usize; 3] {
        [2, self.h, self.w]
    }

    pub fn used(&self) -> u64 {
        self.counts().iter().map(|&c| c as u64).sum()
    }

    pub fn out_of_geometry(&self) -> u64 {
        self.out_of_geometry
    }

    pub fn excluded(&self) -> Excluded {
        self.excluded
    }

    pub fn roi(&self, x0: u16, y0: u16, x1: u16, y1: u16) -> u64 {
        let (x1, y1) = ((x1 as usize).min(self.w), (y1 as usize).min(self.h));
        let (x0, y0) = ((x0 as usize).min(x1), (y0 as usize).min(y1));
        let plane = self.w * self.h;
        let mut n = 0u64;
        for c in 0..2 {
            for y in y0..y1 {
                let r = c * plane + y * self.w;
                n += self.counts[r + x0..r + x1].iter().map(|&v| v as u64).sum::<u64>();
            }
        }
        n
    }
}

#[inline(always)]
fn inside(x0: usize, w: usize, mask: u32) -> u32 {
    if x0 >= w {
        0
    } else if x0 + 32 <= w {
        mask
    } else {
        mask & ((1u64 << (w - x0)) - 1) as u32
    }
}

impl Sink for CountImageSink {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, _t: Timestamp, mask: u32) {
        let (x0, y) = (x0 as usize, y as usize);
        let m = if y < self.h { inside(x0, self.w, mask) } else { 0 };
        self.out_of_geometry += (mask & !m).count_ones() as u64;
        if m == 0 {
            return;
        }
        let base = (p as usize & 1) * self.w * self.h + y * self.w + x0;
        let row: &mut [u32; 32] = (&mut self.counts[base..base + 32]).try_into().unwrap();
        let mut over = false;
        if m == u32::MAX {
            for c in row.iter_mut() {
                let (v, o) = c.overflowing_add(1);
                *c = if o { u32::MAX } else { v };
                over |= o;
            }
        } else {
            let mut m = m;
            while m != 0 {
                let c = &mut row[m.trailing_zeros() as usize];
                let (v, o) = c.overflowing_add(1);
                *c = if o { u32::MAX } else { v };
                over |= o;
                m &= m - 1;
            }
        }
        self.overflow |= over;
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, _t: Timestamp) {
        let (x, y) = (x as usize, y as usize);
        if x < self.w && y < self.h {
            let c = &mut self.counts[(p as usize & 1) * self.w * self.h + y * self.w + x];
            let (v, o) = c.overflowing_add(1);
            *c = if o { u32::MAX } else { v };
            self.overflow |= o;
        } else {
            self.out_of_geometry += 1;
        }
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {
        self.excluded.triggers += 1;
    }
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {
        self.excluded.others += 1;
    }
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {
        self.excluded.epochs += 1;
    }
    fn flush(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{represent, EventCountCfg, Repr};
    use unievent_stream::EventBatch;

    struct Both<'a>(&'a mut CountImageSink, &'a mut EventBatch);

    impl Both<'_> {
        fn vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mask: u32) {
            self.0.cd_vector(x0, y, p, t, mask);
            let mut m = mask;
            while m != 0 {
                self.1.push(x0.wrapping_add(m.trailing_zeros() as u16), y, p, t);
                m &= m - 1;
            }
        }
        fn one(&mut self, x: u16, y: u16, p: u8, t: i64) {
            self.0.cd(x, y, p, t);
            self.1.push(x, y, p, t);
        }
    }

    #[test]
    fn count_image_from_vector_words_equals_the_count_image_of_the_expanded_events() {
        let g = Geometry::new(70, 9);
        let (mut img, mut ev) = (CountImageSink::new(g).unwrap(), EventBatch::new(g));
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut both = Both(&mut img, &mut ev);
        for i in 0..20_000i64 {
            let r = rnd();
            let x0 = (r % 90) as u16;
            let y = ((r >> 8) % 11) as u16;
            let p = ((r >> 16) & 1) as u8;
            let mask = match (r >> 20) % 4 {
                0 => u32::MAX,
                1 => 1 << ((r >> 24) % 32),
                _ => (r >> 32) as u32,
            };
            if (r >> 60) == 0 {
                both.one(x0, y, p, i);
            } else {
                both.vector(x0, y, p, i, mask);
            }
        }
        let (want, rep) = represent(&ev.as_slice(), &Repr::EventCount(EventCountCfg::default())).unwrap();
        assert_eq!(want.shape, img.shape().to_vec());
        let got: Vec<f32> = img.counts().iter().map(|&c| c as f32).collect();
        assert_eq!(got, want.data);
        assert_eq!(img.used(), rep.used);
        assert_eq!(img.out_of_geometry(), rep.out_of_geometry);
        let truth = ev.as_slice();
        let inside = (0..truth.t.len()).filter(|&i| (13..51).contains(&truth.x[i]) && (2..7).contains(&truth.y[i])).count() as u64;
        assert_eq!(img.roi(13, 2, 51, 7), inside);
    }

    #[test]
    fn an_empty_or_clipped_away_mask_counts_nothing_and_never_indexes_past_the_image() {
        let mut img = CountImageSink::new(Geometry::new(64, 1)).unwrap();
        img.cd_vector(100, 0, 1, 0, 0);
        img.cd_vector(0, 5, 1, 0, 0);
        img.cd_vector(64, 0, 1, 0, 0b101);
        img.cd_vector(0, 3, 0, 0, 1);
        assert_eq!((img.used(), img.out_of_geometry()), (0, 3), "AN_EMPTY_MASK_OUTSIDE_THE_IMAGE_MUST_COUNT_NOTHING");
    }

    #[test]
    fn a_count_image_past_the_available_memory_is_refused_before_it_is_allocated() {
        let refused = CountImageSink::new_within(Geometry::new(4096, 4096), || Some(1 << 20));
        assert!(matches!(refused, Err(ReprError::OutOfMemory { .. })), "COUNT_IMAGE_MUST_CHECK_AVAILABLE_MEMORY");
        assert!(CountImageSink::new_within(Geometry::new(64, 64), || Some(0)).is_ok(), "A_SMALL_COUNT_IMAGE_NEEDS_NO_MEMORY_CHECK");
    }

    #[test]
    fn the_count_image_of_decoded_words_accounts_for_every_event_the_decoder_delivered() {
        use unievent_evt::Decoder;
        let wide = Geometry::new(320, 240);
        let mut ev = EventBatch::new(wide);
        for i in 0..30_000u32 {
            ev.push((i * 37 % 320) as u16, (i * 11 % 240) as u16, (i % 2) as u8, 5_000 + i as i64 / 4);
        }
        let bytes = unievent_evt::encode::encode_evt21(&ev.as_slice(), unievent_evt::WordOrder::Native).unwrap();
        let mut img = CountImageSink::new(Geometry::new(100, 50)).unwrap();
        let mut decoder = unievent_evt::Evt21Decoder::new();
        decoder.decode(&bytes, &mut img);
        decoder.finish(&mut img);
        let c = decoder.counters();
        assert_eq!((c.events_before_base, c.out_of_range_events, c.invalid_vector_events, c.truncated_bytes), (0, 0, 0, 0));
        let s = ev.as_slice();
        let inside = (0..s.t.len()).filter(|&i| s.x[i] < 100 && s.y[i] < 50).count() as u64;
        assert_eq!((img.used(), img.out_of_geometry()), (inside, s.t.len() as u64 - inside), "COUNT_IMAGE_RECEIPT_MUST_MATCH_THE_DECODED_EVENTS");
    }

    #[test]
    fn a_pixel_count_past_u32_saturates_and_latches_the_overflow() {
        let mut img = CountImageSink::new(Geometry::new(40, 2)).unwrap();
        img.counts[0] = u32::MAX;
        img.counts[1] = u32::MAX - 1;
        img.cd_vector(1, 0, 0, 0, 1);
        assert!(!img.overflowed() && img.counts()[1] == u32::MAX && img.checked_counts().is_ok());
        img.cd(0, 0, 0, 0);
        img.cd_vector(0, 0, 0, 0, u32::MAX);
        img.cd_vector(0, 0, 0, 0, 0b10);
        assert_eq!((img.counts()[0], img.counts()[1], img.counts()[2]), (u32::MAX, u32::MAX, 1), "A_FULL_PIXEL_COUNT_MUST_SATURATE");
        assert!(img.overflowed() && img.checked_counts().is_err(), "A_COUNT_OVERFLOW_MUST_LATCH");
    }
}
