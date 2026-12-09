//! unievent-stream: owned event columns that keep triggers and clock epochs in stream order, and the checks on
//! columns built from other data.

use unievent_core::{ClockEpoch, ClockEpochId, Geometry, Opening, Sink};
use unievent_stream::{EventBatch, Mark, SoaSink};

fn main() {
    let mut batch = EventBatch::new(Geometry::new(64, 48));
    {
        // A decoder writes through a sink. `SoaSink` keeps every word class: CD rows in columns, the rest as marks.
        let mut sink = SoaSink::new(&mut batch);
        sink.clock_epoch(ClockEpoch { id: ClockEpochId(1), tick_hz: 1_000_000, opening: Opening::Start }, 0);
        sink.cd_vector(0, 5, 1, 10, 0b101);
        sink.trigger(12, 0, true);
        sink.cd(9, 9, 0, 15);
        sink.flush();
    }
    println!("rows {}: x {:?} y {:?} p {:?} t {:?}", batch.len(), batch.x(), batch.y(), batch.p(), batch.t());
    for placed in batch.marks() {
        let what = match placed.mark {
            Mark::Trigger { t, id, value } => format!("trigger id {id} rising {value} at {t}"),
            Mark::Others { t, subtype, .. } => format!("others {subtype:#x} at {t}"),
            Mark::Epoch { t, epoch } => format!("epoch {} ({:?}) from {t}", epoch.id.0, epoch.opening),
        };
        println!("  mark after {} rows: {what}", placed.row);
    }
    println!("epoch of row 2: {:?}", batch.epoch_at(2).map(|e| e.id));

    // Both constructors take columns in the order (x, y, t, p).
    let built = EventBatch::from_columns(vec![1, 2], vec![1, 1], vec![5, 6], vec![1], Geometry::new(4, 4));
    println!("from_columns with 1 polarity for 2 rows: {:?}", built.err());
    let wide = EventBatch::try_from_wide_columns(&[1, 2], &[0, 0], &[5, 3], &[1, 0], Geometry::new(4, 4), true);
    println!("try_from_wide_columns, times 5 then 3, sorted required: {:?}", wide.err().map(|e| e.to_string()));
    let wide = EventBatch::try_from_wide_columns(&[1, 4], &[0, 0], &[5, 6], &[1, 0], Geometry::new(4, 4), false);
    println!("try_from_wide_columns, x = 4 in a 4-wide geometry: {:?}", wide.err().map(|e| e.to_string()));

    // A borrowed view of rows 1..3, as the encoders and representations take it.
    let slice = batch.as_slice().range(1, 3);
    println!("slice rows 1..3: x {:?} t {:?}, validate {:?}", slice.x, slice.t, slice.validate(true));
}
