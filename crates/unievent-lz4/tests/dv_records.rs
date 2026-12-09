use unievent_core::{put_cd, EventCD};
use unievent_lz4::{dv_scan, dv_scan_write, dv_write, DV_FLAGGED, DV_NEGATIVE, DV_UNORDERED};

fn rec(t: i64, x: i16, y: i16, pol: u8) -> [u8; 16] {
    let mut r = [0u8; 16];
    r[..8].copy_from_slice(&t.to_le_bytes());
    r[8..10].copy_from_slice(&x.to_le_bytes());
    r[10..12].copy_from_slice(&y.to_le_bytes());
    r[12] = pol;
    r
}

fn bias(w: u32, h: u32) -> u32 {
    (0x8000 - w) | ((0x8000 - h) << 16)
}

fn records(n: usize, seed: u64) -> Vec<(i64, i16, i16, u8)> {
    let mut s = seed;
    (0..n).map(|i| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (1000 + i as i64 * 3, ((s >> 33) % 346) as i16, ((s >> 45) % 260) as i16, ((s >> 60) & 1) as u8)
    }).collect()
}

fn bytes(rs: &[(i64, i16, i16, u8)]) -> Vec<u8> {
    rs.iter().flat_map(|&(t, x, y, p)| rec(t, x, y, p)).collect()
}

#[test]
fn dv_write_matches_put_cd_at_every_length_and_offset() {
    let sentinel = EventCD { x: 9, y: 9, p: 9, t: 9 };
    for n in 0..40 {
        let rs = records(n, n as u64 + 1);
        let b = bytes(&rs);
        for lead in 0..5 {
            let mut out = vec![sentinel; lead + n + 3];
            dv_write(&b, &mut out[lead..lead + n]);
            let mut want = vec![sentinel; lead + n + 3];
            for (i, &(t, x, y, p)) in rs.iter().enumerate() {
                put_cd(&mut want[lead + i], x as u16, y as u16, p, t);
            }
            assert_eq!(out, want, "n={n} lead={lead}");
        }
    }
}

#[test]
fn dv_scan_reports_negative_flagged_and_unordered_records() {
    let kk = bias(346, 260);
    for n in 1..40 {
        let rs = records(n, 7 * n as u64);
        assert_eq!(dv_scan(&bytes(&rs), kk), 0, "clean n={n}");
        for at in [0, n / 2, n - 1] {
            let mut v = rs.clone();
            v[at].1 = 346;
            assert_eq!(dv_scan(&bytes(&v), kk) & (DV_FLAGGED | DV_NEGATIVE), DV_FLAGGED, "x at width n={n} at={at}");
            let mut v = rs.clone();
            v[at].2 = 260;
            assert_eq!(dv_scan(&bytes(&v), kk) & (DV_FLAGGED | DV_NEGATIVE), DV_FLAGGED, "y at height n={n} at={at}");
            let mut v = rs.clone();
            v[at].3 = 2;
            assert_eq!(dv_scan(&bytes(&v), kk), DV_FLAGGED, "polarity 2 n={n} at={at}");
            let mut v = rs.clone();
            v[at].1 = -1;
            assert_ne!(dv_scan(&bytes(&v), kk) & DV_NEGATIVE, 0, "x = -1 n={n} at={at}");
            if at > 0 {
                let mut v = rs.clone();
                v[at].0 = v[at - 1].0 - 1;
                assert_eq!(dv_scan(&bytes(&v), kk), DV_UNORDERED, "descent n={n} at={at}");
            }
        }
    }
    assert_eq!(dv_scan(&[], kk), 0);
}

#[test]
fn dv_scan_write_matches_scan_then_write() {
    let kk = bias(346, 260);
    let sentinel = EventCD { x: 9, y: 9, p: 9, t: 9 };
    for n in 0..70 {
        let rs = records(n, 11 * n as u64 + 3);
        let mut cases = vec![rs.clone()];
        if n > 0 {
            for at in [0, n / 2, n - 1] {
                let mut v = rs.clone();
                v[at].1 = -2;
                cases.push(v);
                let mut v = rs.clone();
                v[at].3 = 5;
                cases.push(v);
                let mut v = rs.clone();
                v[at].0 = -7;
                cases.push(v);
                let mut v = rs.clone();
                v[at].2 = 260;
                cases.push(v);
            }
        }
        for v in cases {
            let b = bytes(&v);
            for lead in 0..5 {
                let mut out = vec![sentinel; lead + n + 3];
                let bits = dv_scan_write(&b, kk, &mut out[lead..lead + n]);
                let mut want = vec![sentinel; lead + n + 3];
                dv_write(&b, &mut want[lead..lead + n]);
                assert_eq!(bits, dv_scan(&b, kk), "n={n} lead={lead}");
                assert_eq!(out, want, "n={n} lead={lead}");
            }
        }
    }
}
