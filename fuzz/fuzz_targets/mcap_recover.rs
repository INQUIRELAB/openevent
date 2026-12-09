//! MCAP recordings (profile `event-vision-sdk` v1): recovery in all three modes under several decode budgets, the record
//! walk, and the source declaration decoder.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_fuzz::ctl;
use unievent_record::mcap::{record_at, Cur};
use unievent_record::{recover_within, DecodeBudget, Mode, OwnedDeclaration};

fuzz_target!(|data: &[u8]| {
    let Some(([sel, budget], file)) = ctl::<2>(data) else { return };
    let mode = [Mode::Strict, Mode::PointInTime, Mode::Salvage][sel as usize % 3];
    let budget = match budget % 4 {
        0 => DecodeBudget::DEFAULT,
        1 => DecodeBudget::bounded(1 << 20),
        2 => DecodeBudget { per_record: 1 << 16, workspace: 1 << 20, aggregate: 1 << 22 },
        _ => DecodeBudget { per_record: 64, workspace: 4096, aggregate: 1 << 12 },
    };
    if let Ok(r) = recover_within(file, mode, &[], &[], budget) {
        let mut prev = 0;
        for rec in &r.records {
            assert!(rec.ord > prev, "ords not ascending");
            prev = rec.ord;
        }
        assert!(r.end_offset <= file.len() as u64, "end offset {} past the file's {} bytes", r.end_offset, file.len());
        assert!(r.k <= r.records.len() as u64);
        for (a, b) in &r.holes {
            assert!(a <= b && *b <= file.len() as u64);
        }
        assert!(r.retained <= budget.aggregate, "retained {} past the aggregate budget {}", r.retained, budget.aggregate);
    }
    // The raw record walk and the field cursor, from every offset a mutation can reach.
    if file.len() >= 8 {
        let mut at = 8;
        while let Some((_, body, end)) = record_at(file, at) {
            assert!(end > at && end <= file.len());
            let mut c = Cur::new(body);
            let _ = (c.u8(), c.u16(), c.u32(), c.u64(), c.str(), c.map(), c.bytes(), c.map_size());
            at = end;
        }
    }
    let _ = OwnedDeclaration::decode(file);
});
