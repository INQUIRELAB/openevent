//! `SoaSink` writes into spare capacity and sets every column's length from `t.len()`. With private
//! columns no safe caller can make them unequal (the doctest on `EventBatch` shows the old exploit no longer
//! compiles); this test drives every public way of building and growing a batch through sparse and dense masks at
//! many append positions and reads back every element, so Miri (`cargo +nightly miri test -p unievent-stream --test
//! soa_sink`) checks that nothing uninitialized is ever exposed.
//! Falsifies: "safe use of EventBatch and SoaSink never reads uninitialized memory".

use unievent_core::{CdSpare, Geometry, Sink, SpareRows};
use unievent_stream::{EventBatch, SoaSink};

fn expand(x0: u16, y: u16, p: u8, t: i64, mask: u32, out: &mut Vec<(u16, u16, u8, i64)>) {
    for b in 0..32 {
        if mask >> b & 1 == 1 {
            out.push((x0 + b, y, p, t));
        }
    }
}

#[test]
fn soa_sink_matches_the_bit_loop_and_exposes_only_initialized_memory() {
    let g = Geometry::new(2048, 2048);
    let masks = [0u32, 1, 0x8000_0000, 0b1011, 0xF0F0_F0F0, 0xFFFF_FFFF, 0x0001_0001, 0x7FFF_FFFE];
    let starts: Vec<EventBatch> = vec![
        EventBatch::new(g),
        EventBatch::with_capacity(g, 3),
        EventBatch::from_columns(vec![1, 2], vec![3, 4], vec![5, 6], vec![0, 1], g).unwrap(),
        EventBatch::try_from_wide(&[1, 2, 3], &[4, 5, 6], &[7, 8, 9], &[0, 1, 0], g, true).unwrap(),
    ];
    for start in starts {
        let mut b = start.clone();
        let mut want: Vec<(u16, u16, u8, i64)> = (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect();
        for (k, &m) in masks.iter().cycle().take(40).enumerate() {
            let (x0, y, p, t) = (32 * (k as u16 % 60), k as u16, (k % 2) as u8, k as i64 * 3);
            SoaSink::new(&mut b).cd_vector(x0, y, p, t, m);
            expand(x0, y, p, t, m, &mut want);
            if k == 17 {
                b.truncate(b.len() / 2);
                want.truncate(want.len() / 2);
            }
            if k == 29 {
                SoaSink::new(&mut b).cd(5, 6, 1, 99);
                want.push((5, 6, 1, 99));
            }
        }
        let got: Vec<(u16, u16, u8, i64)> = (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect();
        assert_eq!(got, want);
        let (x, y, t, p) = b.into_columns();
        assert!(x.len() == y.len() && y.len() == t.len() && t.len() == p.len());
    }
    assert!(EventBatch::from_columns(vec![1], vec![], vec![1], vec![0], g).is_err(), "unequal columns must be refused");
}

type Ev = (u16, u16, u8, i64);

/// One call of every CD entry point (`cd`, `cd_columns`, `reserve_events`), `k` selecting which.
fn drive<S: Sink>(s: &mut S, k: usize, want: &mut Vec<Ev>) {
    let (x0, y, p, t) = (32 * (k as u16 % 60), k as u16, (k % 2) as u8, k as i64 * 3);
    match k % 5 {
        0 | 1 => {
            let m = [0x8000_0001u32, 0xFFFF_FFFF, 0b1011, 0x00F0_F00F][k % 4];
            s.cd_vector(x0, y, p, t, m);
            expand(x0, y, p, t, m, want);
        }
        2 => {
            s.cd(x0 + 1, y, p, t);
            want.push((x0 + 1, y, p, t));
        }
        3 => {
            let n = k % 37;
            let xs: Vec<u16> = (0..n as u16).map(|i| x0 + i).collect();
            let ys = vec![y; n];
            let ps: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
            let ts: Vec<i64> = (0..n as i64).map(|i| t + i).collect();
            s.cd_columns(&xs, &ys, &ps, &ts);
            want.extend((0..n).map(|i| (xs[i], ys[i], ps[i], ts[i])));
        }
        _ if k % 10 == 4 => s.reserve_events([0, 1, 3, 5000, usize::MAX / 2][k / 10 % 5]),
        _ => {
            // in place when the sink lends rows (the first half pushed, the rest in one fill), one `cd` each otherwise;
            // fewer rows written than lent
            let n = k % 41;
            let rows: Vec<Ev> = (0..n as u16).map(|i| (x0 + i % 32, y, (i % 2) as u8, t + i as i64)).collect();
            let lent = if let Some(mut sp) = s.cd_spare(n + 3) {
                assert_eq!(sp.room(), n + 3);
                for &(x, y, p, t) in &rows[..n / 2] {
                    sp.push(x, y, p, t);
                }
                sp.fill(n - n / 2, |i| rows[n / 2 + i]);
                assert_eq!((sp.len(), sp.room()), (n, 3));
                true
            } else {
                false
            };
            if !lent {
                for &(x, y, p, t) in &rows {
                    s.cd(x, y, p, t);
                }
            }
            want.extend(rows);
        }
    }
}

/// A long-lived `SoaSink` writes rows into spare capacity and sets the lengths at the end of every call; a
/// forgotten sink keeps every row it took, a forgotten spare gives it none of its rows. Every element is read back, so
/// Miri checks that no length covers unwritten memory. Falsifies: "the spare-capacity SoaSink keeps every row, in
/// order, with marks placed at their rows, and exposes only initialized memory".
#[test]
fn soa_sink_spare_capacity_keeps_rows_marks_and_initialized_memory() {
    let g = Geometry::new(2048, 2048);
    for cap in [0, 3, 40] {
        let mut b = EventBatch::with_capacity(g, cap);
        let mut want = Vec::new();
        let mut rows = Vec::new();
        {
            let mut s = SoaSink::new(&mut b);
            for k in 0..60 {
                drive(&mut s, k, &mut want);
                if k % 13 == 7 {
                    s.trigger(k as i64, 1, true);
                    rows.push(want.len());
                }
                if k % 17 == 0 {
                    s.flush();
                }
            }
        }
        let got: Vec<Ev> = (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect();
        assert_eq!(got, want, "capacity {cap}");
        assert_eq!(b.marks().iter().map(|m| m.row).collect::<Vec<_>>(), rows, "mark rows, capacity {cap}");
        let mut f = EventBatch::with_capacity(g, cap);
        let mut s = SoaSink::new(&mut f);
        let mut kept = Vec::new();
        drive(&mut s, 2, &mut kept);
        drive(&mut s, 3 + 5 * 6, &mut kept);
        let mut sp = s.cd_spare(4).expect("SoaSink lends rows");
        sp.push(1, 2, 1, 3);
        std::mem::forget(sp);
        drive(&mut s, 0, &mut kept);
        std::mem::forget(s);
        let got: Vec<Ev> = (0..f.len()).map(|i| (f.x()[i], f.y()[i], f.p()[i], f.t()[i])).collect();
        assert_eq!(got, kept, "a forgotten sink keeps every row it took, a forgotten spare none");
        let (x, y, t, p) = f.into_columns();
        assert!(x.len() == y.len() && y.len() == t.len() && t.len() == p.len());
    }
}

/// `AosBatch` with the smallest caller buffer (33 slots) and the inline one delivers exactly the events of
/// every entry point, in order, and never more than its limit plus 31 at once. Falsifies: "AosBatch's scalar and
/// column paths store each event in its own slot and deliver only written slots".
#[test]
fn aos_batch_scalar_and_column_paths_deliver_every_event() {
    use unievent_core::sink::AosBatch;
    use unievent_core::EventCD;
    for slots in [33usize, 40, 64] {
        let mut got: Vec<Ev> = Vec::new();
        let mut want = Vec::new();
        let mut most = 0;
        {
            let buf = vec![EventCD::default(); slots];
            let mut s = AosBatch::with_buffer(
                |ev: &[EventCD]| {
                    most = most.max(ev.len());
                    got.extend(ev.iter().map(|e| (e.x, e.y, e.p as u8, e.t)));
                },
                buf,
            );
            for k in 0..60 {
                drive(&mut s, k, &mut want);
            }
            s.flush();
        }
        assert_eq!(got, want, "{slots} slots");
        assert!(most <= slots - 1, "{slots} slots: delivered {most} at once");
    }
}

/// Rows lent as ranges and written on other threads count only through their proofs, in order from
/// the rows written so far: a proof out of order, of an earlier call to `ranges`, or a range never written counts
/// nothing past it. Every row is read back, so Miri checks that no counted row is unwritten. Falsifies: "a spare's
/// ranges let a sink count a row that no one wrote".
#[test]
fn today_s1_soa_sink_row_ranges_count_only_proven_rows_in_order() {
    let row = |k: usize| ((k % 2000) as u16, (k / 7 % 2000) as u16, (k % 2) as u8, k as i64);
    let mut b = EventBatch::new(Geometry::new(2048, 2048));
    {
        let mut s = SoaSink::new(&mut b);
        s.cd(1, 2, 1, -1);
        let mut sp = s.cd_spare(100).unwrap();
        let lens = [10usize, 5, 0, 30, 25];
        let mut proofs = {
            let mut rr = sp.ranges();
            let parts: Vec<_> = lens.iter().map(|&n| rr.take(n).unwrap()).collect();
            let left = rr.left();
            assert!(rr.take(31).is_none(), "ranges: a take past the {left} rows left was granted");
            assert_eq!(rr.left(), 30, "ranges: rows left");
            let starts: Vec<usize> = lens.iter().scan(0, |a, &n| { *a += n; Some(*a - n) }).collect();
            std::thread::scope(|sc| {
                let hs: Vec<_> = parts.into_iter().zip(starts).map(|(r, o)| sc.spawn(move || r.fill(|i| row(o + i)))).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
            })
        };
        let fourth = proofs.remove(3);
        assert_eq!(sp.commit([fourth]), 0, "a proof out of order counted");
        let (first, stale) = (proofs.remove(0), proofs.remove(0));
        assert_eq!(sp.commit([first]), 10, "the first proof");
        // a second call lends the rows the first call's second range covered
        let mut rr = sp.ranges();
        let (e, unwritten) = (rr.take(5).unwrap(), rr.take(3).unwrap());
        drop(unwritten);
        let e = e.fill(|i| row(500 + i));
        assert_eq!(sp.commit([stale]), 0, "a proof of an earlier call counted");
        assert_eq!(sp.commit([e]), 5, "the second call's proof");
        sp.push(7, 8, 0, 99);
        assert_eq!((sp.len(), sp.room()), (16, 84), "rows counted and free");
    }
    let got: Vec<Ev> = (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect();
    let want: Vec<Ev> = [(1, 2, 1, -1)].into_iter().chain((0..10).map(row)).chain((500..505).map(row)).chain([(7, 8, 0, 99)]).collect();
    assert_eq!(got, want, "rows read back");
}

/// A sink that keeps its events in an `EventBatch` lends the batch's own rows (`spare_rows`) and hands
/// back the rows written (`set_written`): the batch then holds exactly the rows pushed, in order, lends used in part and
/// empty ones included, across the batch's growth. Falsifies: "a batch's lent rows lose, repeat or reorder an event".
#[test]
fn today_s1_batch_lends_its_rows_to_its_sink() {
    struct Owner {
        b: EventBatch,
    }
    impl SpareRows for Owner {
        unsafe fn rows_pushed(&mut self, k: usize) {
            // SAFETY: the caller's contract: the spare below wrote these k rows through spare_rows' addresses, within
            // its room.
            unsafe { self.b.set_written(k) };
        }
    }
    let mut o = Owner { b: EventBatch::new(Geometry::new(64, 64)) };
    let mut want = Vec::new();
    for (round, n) in [3usize, 0, 17, 1, 40, 2].into_iter().enumerate() {
        let (x, y, p, t) = o.b.spare_rows(n);
        // SAFETY: spare_rows reserved n rows behind each address and nothing else touches the batch while `sp` lives.
        let mut sp = unsafe { CdSpare::new(x, y, p, t, n, &mut o) };
        for i in 0..n.saturating_sub(round % 2) {
            let e = (i as u16, round as u16, (i % 2) as u8, (round * 100 + i) as i64);
            sp.push(e.0, e.1, e.2, e.3);
            want.push(e);
        }
    }
    let got: Vec<_> = (0..o.b.len()).map(|i| (o.b.x()[i], o.b.y()[i], o.b.p()[i], o.b.t()[i])).collect();
    assert_eq!(got, want, "a batch's lent rows differ from the rows pushed");
}

/// `AosBatch` writes a vector only into 32 slots of the buffer `as_mut` returns at that
/// call. A callback that panics leaves the buffer empty, so the next vector starts at the first slot and is delivered
/// whole; a buffer that comes back shorter than at construction makes `cd_vector` panic before it writes. The slots
/// past the buffer shown are read back, and Miri checks that no write leaves the borrowed slice. Falsifies: "AosBatch
/// writes past its buffer after a panicking callback or a shrinking buffer".
#[test]
fn today_s1_aos_batch_stays_inside_its_buffer() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use unievent_core::sink::AosBatch;
    use unievent_core::EventCD;
    /// `slots`, of which `as_mut` shows the first `show[0]` at its first call and the first `show[1]` after.
    struct Window<'a> {
        slots: &'a mut [EventCD],
        calls: usize,
        show: [usize; 2],
    }
    impl AsMut<[EventCD]> for Window<'_> {
        fn as_mut(&mut self) -> &mut [EventCD] {
            self.calls += 1;
            let n = self.show[(self.calls > 1) as usize];
            &mut self.slots[..n]
        }
    }
    let row = |e: &EventCD| (e.x, e.y, e.p as u8, e.t);
    let untouched = |s: &[EventCD]| s.iter().all(|e| *e == EventCD::default());
    // a callback that panics at its first delivery
    let mut slots = vec![EventCD::default(); 96];
    let mut got: Vec<Ev> = Vec::new();
    let mut first = true;
    {
        let mut s = AosBatch::with_buffer(
            |ev: &[EventCD]| {
                if std::mem::take(&mut first) {
                    panic!("first delivery");
                }
                got.extend(ev.iter().map(row));
            },
            Window { slots: &mut slots, calls: 0, show: [33, 33] },
        );
        let lost = catch_unwind(AssertUnwindSafe(|| s.cd_vector(0, 1, 1, 5, u32::MAX)));
        assert!(lost.is_err(), "the first delivery did not reach the callback");
        let next = catch_unwind(AssertUnwindSafe(|| s.cd_vector(100, 2, 0, 6, u32::MAX)));
        assert!(next.is_ok(), "the vector after a panicking callback panicked");
        s.flush();
    }
    assert_eq!(got, (100..132).map(|x| (x, 2, 0, 6)).collect::<Vec<Ev>>(), "the vector after a panicking callback");
    assert!(untouched(&slots[33..]), "a vector after a panicking callback was written past the 33-slot buffer");
    // a buffer of 96 slots at construction, 33 after
    let mut slots = vec![EventCD::default(); 96];
    {
        let mut s = AosBatch::with_buffer(|_: &[EventCD]| {}, Window { slots: &mut slots, calls: 0, show: [96, 33] });
        s.cd_vector(0, 1, 1, 5, u32::MAX);
        let past = catch_unwind(AssertUnwindSafe(|| s.cd_vector(32, 1, 1, 6, u32::MAX)));
        assert!(past.is_err(), "a vector past a buffer that shrank to 33 slots was taken");
    }
    assert!(untouched(&slots[33..]), "a vector was written past the buffer that shrank to 33 slots");
}
