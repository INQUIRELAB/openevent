use unievent_core::{CdSpare, SpareRows};

#[derive(Default)]
struct Owner { published: usize }
impl SpareRows for Owner {
    unsafe fn rows_pushed(&mut self, k: usize) { self.published += k; }
}

#[test]
fn fixed_columns_publish_only_complete_rows_and_check_capacity() {
    let (mut x, mut y, mut p, mut t) = ([999u16; 7], [999u16; 7], [255u8; 7], [-999i64; 7]);
    let mut owner = Owner::default();
    {
        // SAFETY: all columns have seven distinct writable elements and remain exclusive until drop.
        let mut spare = unsafe { CdSpare::new(x.as_mut_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), t.as_mut_ptr(), 7, &mut owner) };
        spare.extend_columns([], [], [], []);
        assert_eq!(spare.len(), 0);
        spare.push(1, 2, 0, 3);
        spare.extend_columns([4, 5, 6, 7], [8, 9, 10, 11], [1, 0, 1, 0], [12, 13, 14, 15]);
        assert_eq!(spare.len(), 5);
        assert_eq!(spare.room(), 2);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            spare.extend_columns([16, 17, 18], [19, 20, 21], [1, 1, 1], [22, 23, 24]);
        }));
        assert!(failed.is_err());
        assert_eq!(spare.len(), 5, "capacity failure publishes no partial row");
        spare.extend_columns([16, 17], [19, 20], [1, 1], [22, 23]);
        assert_eq!(spare.room(), 0);
    }
    assert_eq!(owner.published, 7);
    assert_eq!(x, [1, 4, 5, 6, 7, 16, 17]);
    assert_eq!(y, [2, 8, 9, 10, 11, 19, 20]);
    assert_eq!(p, [0, 1, 0, 1, 0, 1, 1]);
    assert_eq!(t, [3, 12, 13, 14, 15, 22, 23]);
}

#[test]
fn forgotten_fixed_columns_are_not_published() {
    let (mut x, mut y, mut p, mut t) = ([0u16; 4], [0u16; 4], [0u8; 4], [0i64; 4]);
    let mut owner = Owner::default();
    // SAFETY: four valid exclusive elements per column, as in the previous test.
    let mut spare = unsafe { CdSpare::new(x.as_mut_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), t.as_mut_ptr(), 4, &mut owner) };
    spare.extend_columns([1; 4], [2; 4], [1; 4], [3; 4]);
    std::mem::forget(spare);
    assert_eq!(owner.published, 0);
}

#[test]
fn today_fixed_columns_guard_zero_rows_are_a_noop() {
    let mut owner = Owner::default();
    // SAFETY: zero rows require no writes; extend_columns::<0> must not access these pointers.
    let mut spare = unsafe { CdSpare::new(core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut(), 0, &mut owner) };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| spare.extend_columns([], [], [], [])));
    assert!(result.is_ok(), "FIXED_COLUMNS_ZERO_ROWS_MUST_SUCCEED");
    assert_eq!(spare.len(), 0);
    assert_eq!(spare.room(), 0);
    drop(spare);
    assert_eq!(owner.published, 0);
}

#[test]
fn today_fixed_columns_guard_capacity_rejects_before_publication() {
    // Four physical rows make a deliberately bypassed logical three-row guard memory-safe to test.
    let (mut x, mut y, mut p, mut t) = ([0u16; 4], [0u16; 4], [0u8; 4], [0i64; 4]);
    let mut owner = Owner::default();
    // SAFETY: three rows are lent and four physical elements remain exclusively writable until drop.
    // The owner only records the count, so even a mutant publishing four rows cannot read invalid memory.
    let mut spare = unsafe { CdSpare::new(x.as_mut_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), t.as_mut_ptr(), 3, &mut owner) };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| spare.extend_columns([1; 4], [2; 4], [1; 4], [3; 4])));
    assert!(result.is_err(), "FIXED_COLUMNS_CAPACITY_MUST_REJECT");
    assert_eq!(spare.len(), 0);
    drop(spare);
    assert_eq!(owner.published, 0);
}

#[test]
fn today_assume_pushed_refuses_rows_past_the_room() {
    let (mut x, mut y, mut p, mut t) = ([0u16; 8], [0u16; 8], [0u8; 8], [0i64; 8]);
    let mut owner = Owner::default();
    let mut spare = unsafe { CdSpare::new(x.as_mut_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), t.as_mut_ptr(), 4, &mut owner) };
    spare.extend_columns([1; 4], [2; 4], [1; 4], [3; 4]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { spare.assume_pushed(1) }));
    assert!(result.is_err(), "ASSUME_PUSHED_MUST_STAY_IN_ROOM");
    assert_eq!(spare.len(), 4);
    drop(spare);
    assert_eq!(owner.published, 4);
}
