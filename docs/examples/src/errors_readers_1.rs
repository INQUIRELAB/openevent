use std::io::Cursor;
use unievent_core::Geometry;
use unievent_evt::encode;
use unievent_evt::TimeBase;
use unievent_raw::dat::DatReader;
use unievent_raw::RawError;
use unievent_aedat::{AedatError, Aedat4Reader};
use unievent_hdf5::h5::H5Error;
use unievent_hdf5::Hdf5Reader;
use unievent_stream::EventBatch;

fn show(label: &str, err: impl std::fmt::Display) {
    println!("  {label}: {err}");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --- RawError variants ---
    println!("=== RawError ===");

    // Io: file not found.
    match DatReader::open("nonexistent_file.dat") {
        Err(RawError::Io(e)) => show("Io", e),
        Err(e) => println!("  unexpected error: {e}"),
        Ok(_) => println!("  unexpected: opened"),
    }

    // BadHeader: file too short for type/size bytes.
    let header_only = b"% Version 2\n".to_vec();
    match DatReader::new(Cursor::new(header_only)) {
        Err(RawError::BadHeader(msg)) => show("BadHeader", msg),
        Err(e) => println!("  unexpected error: {e}"),
        Ok(_) => println!("  unexpected: opened"),
    }

    // UnsupportedFormat: unknown DAT event type.
    let mut bad_type = b"% Version 2\n".to_vec();
    bad_type.extend_from_slice(&[0xFF, 8]);
    match DatReader::new(Cursor::new(bad_type)) {
        Err(RawError::UnsupportedFormat(msg)) => show("UnsupportedFormat", msg),
        Err(e) => println!("  unexpected error: {e}"),
        Ok(_) => println!("  unexpected: opened"),
    }

    // NoFormat: a RAW header with no format, evt or system_ID line.
    let no_fmt = b"% comment line\n".to_vec();
    match unievent_raw::RawReader::new(Cursor::new(no_fmt), TimeBase::FirstTimeHigh) {
        Err(RawError::NoFormat) => show("NoFormat", "header has neither a 'format' nor an 'evt' line"),
        Err(e) => println!("  unexpected error: {e}"),
        Ok(_) => println!("  unexpected: opened"),
    }

    // --- AedatError variants ---
    println!("\n=== AedatError ===");

    // NotAedat4: wrong magic bytes.
    match Aedat4Reader::new(Cursor::new(vec![0u8; 20])) {
        Err(AedatError::NotAedat4) => show("NotAedat4", "not an AEDAT 4 file"),
        Err(e) => println!("  unexpected error: {e}"),
        Ok(_) => println!("  unexpected: opened"),
    }

    // Corrupt: valid magic then a header size that exceeds the file.
    let mut short = b"#!AER-DAT4.0\r\n".to_vec();
    short.extend_from_slice(&999999u32.to_le_bytes());
    match Aedat4Reader::new(Cursor::new(short)) {
        Err(AedatError::Corrupt(msg)) => show("Corrupt", msg),
        Err(e) => println!("  unexpected error: {e}"),
        Ok(_) => println!("  unexpected: opened"),
    }

    // --- H5Error variants ---
    println!("\n=== H5Error ===");

    // NotHdf5: wrong signature.
    match Hdf5Reader::new(Cursor::new(vec![0u8; 100])) {
        Err(H5Error::NotHdf5) => show("NotHdf5", "not a valid HDF5 file"),
        Err(e) => println!("  unexpected error: {e}"),
        Ok(_) => println!("  unexpected: opened"),
    }

    // --- EncodeError variants ---
    println!("\n=== EncodeError ===");

    let g = Geometry::new(64, 48);

    // NotSorted: timestamps go backward.
    let batch = EventBatch::from_columns(
        vec![0, 1], vec![0, 1], vec![200, 100], vec![0, 1], g,
    )?;
    match encode::encode_evt2(&batch.as_slice()) {
        Err(e) => show("NotSorted", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    // NegativeTime.
    let batch = EventBatch::from_columns(
        vec![0], vec![0], vec![-1], vec![0], g,
    )?;
    match encode::encode_evt2(&batch.as_slice()) {
        Err(e) => show("NegativeTime", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    // OutOfGeometry: pixel beyond the geometry.
    let batch = EventBatch::from_columns(
        vec![100], vec![0], vec![1000], vec![0], g,
    )?;
    match encode::encode_evt2(&batch.as_slice()) {
        Err(e) => show("OutOfGeometry", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    // Unrepresentable: x >= 2048.
    let batch = EventBatch::from_columns(
        vec![2048], vec![0], vec![1000], vec![0], Geometry::new(4096, 4096),
    )?;
    match encode::encode_evt2(&batch.as_slice()) {
        Err(e) => show("Unrepresentable", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    // --- BatchError variants ---
    println!("\n=== BatchError ===");

    // LengthMismatch.
    match EventBatch::from_columns(vec![0, 1], vec![0], vec![100, 200], vec![0, 1], g) {
        Err(e) => show("LengthMismatch", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    // XOutOfRange.
    match EventBatch::try_from_wide_columns(&[100], &[0], &[1000], &[0], g, false) {
        Err(e) => show("XOutOfRange", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    // YOutOfRange.
    match EventBatch::try_from_wide_columns(&[0], &[100], &[1000], &[0], g, false) {
        Err(e) => show("YOutOfRange", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    // BadPolarity.
    match EventBatch::try_from_wide_columns(&[0], &[0], &[1000], &[5], g, false) {
        Err(e) => show("BadPolarity", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    // TimeNotSorted.
    match EventBatch::try_from_wide_columns(&[0, 1], &[0, 1], &[200, 100], &[0, 1], g, true) {
        Err(e) => show("TimeNotSorted", e),
        Ok(_) => println!("  unexpected: Ok"),
    }

    Ok(())
}
