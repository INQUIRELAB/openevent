use std::io::Cursor;
use unievent_hdf5::h5::H5Error;
use unievent_hdf5::Hdf5Reader;

// --- Inline HDF5 builder (the SDK's test builders are pub(crate)) ---

fn cd(t: i64, x: u16, y: u16, p: i16) -> [u8; 16] {
    let mut e = [0u8; 16];
    e[..2].copy_from_slice(&x.to_le_bytes());
    e[2..4].copy_from_slice(&y.to_le_bytes());
    e[4..6].copy_from_slice(&p.to_le_bytes());
    e[8..].copy_from_slice(&t.to_le_bytes());
    e
}

fn put(f: &mut [u8], at: usize, b: &[u8]) {
    f[at..at + b.len()].copy_from_slice(b);
}

fn object_header(f: &mut [u8], at: usize, msgs: &[(u16, Vec<u8>)]) {
    let mut body_bytes = Vec::new();
    for (t, d) in msgs {
        let mut d = d.clone();
        d.resize(d.len().div_ceil(8) * 8, 0);
        body_bytes.extend_from_slice(&t.to_le_bytes());
        body_bytes.extend_from_slice(&(d.len() as u16).to_le_bytes());
        body_bytes.extend_from_slice(&[0; 4]);
        body_bytes.extend(d);
    }
    let mut h = vec![1u8, 0];
    h.extend_from_slice(&(msgs.len() as u16).to_le_bytes());
    h.extend_from_slice(&1u32.to_le_bytes());
    h.extend_from_slice(&(body_bytes.len() as u32).to_le_bytes());
    h.extend_from_slice(&[0; 4]);
    h.extend(body_bytes);
    put(f, at, &h);
}

fn group(f: &mut [u8], at: usize, heap: usize, name_off: u64, child: u64) {
    let (tree, snod) = (at + 64, at + 128);
    let mut st = (tree as u64).to_le_bytes().to_vec();
    st.extend_from_slice(&(heap as u64).to_le_bytes());
    object_header(f, at, &[(0x11, st)]);
    let mut t = b"TREE".to_vec();
    t.extend_from_slice(&[0, 0]);
    t.extend_from_slice(&1u16.to_le_bytes());
    t.extend_from_slice(&u64::MAX.to_le_bytes());
    t.extend_from_slice(&u64::MAX.to_le_bytes());
    t.extend_from_slice(&0u64.to_le_bytes());
    t.extend_from_slice(&(snod as u64).to_le_bytes());
    t.extend_from_slice(&name_off.to_le_bytes());
    put(f, tree, &t);
    let mut s = b"SNOD".to_vec();
    s.extend_from_slice(&[1, 0]);
    s.extend_from_slice(&1u16.to_le_bytes());
    s.extend_from_slice(&name_off.to_le_bytes());
    s.extend_from_slice(&child.to_le_bytes());
    s.extend_from_slice(&[0; 24]);
    put(f, snod, &s);
}

fn hdf5(len: u64, ce: u32, chunks: &[(u64, Vec<[u8; 16]>)]) -> Vec<u8> {
    let (root, cdg, heap, ds, ctree, data) =
        (256usize, 512usize, 768usize, 1024usize, 1536usize, 2048usize);
    let stored: usize = chunks.iter().map(|c| 16 * c.1.len()).sum();
    let mut f = vec![0u8; data + stored + 64];
    put(&mut f, 0, b"\x89HDF\r\n\x1a\n");
    f[13] = 8;
    f[14] = 8;
    f[16] = 4;
    put(&mut f, 64, &(root as u64).to_le_bytes());
    let names = b"\0CD\0events\0\0";
    let mut h = b"HEAP".to_vec();
    h.extend_from_slice(&[0; 4]);
    h.extend_from_slice(&(names.len() as u64).to_le_bytes());
    h.extend_from_slice(&u64::MAX.to_le_bytes());
    h.extend_from_slice(&(heap as u64 + 32).to_le_bytes());
    h.extend_from_slice(names);
    put(&mut f, heap, &h);
    group(&mut f, root, heap, 1, cdg as u64);
    group(&mut f, cdg, heap, 4, ds as u64);
    let mut space = vec![1u8, 1, 0, 0, 0, 0, 0, 0];
    space.extend_from_slice(&len.to_le_bytes());
    let mut dtype = vec![0x36u8, 4, 0, 0];
    dtype.extend_from_slice(&16u32.to_le_bytes());
    for (name, off, size, signed) in [
        ("x", 0u8, 2u32, false),
        ("y", 2, 2, false),
        ("p", 4, 2, true),
        ("t", 8, 8, true),
    ] {
        dtype.extend_from_slice(name.as_bytes());
        dtype.extend_from_slice(&[0, off, 0x10, if signed { 0x08 } else { 0 }, 0, 0]);
        dtype.extend_from_slice(&size.to_le_bytes());
        dtype.extend_from_slice(&0u16.to_le_bytes());
        dtype.extend_from_slice(&(8 * size as u16).to_le_bytes());
    }
    let mut layout = vec![3u8, 2, 2];
    layout.extend_from_slice(&(ctree as u64).to_le_bytes());
    layout.extend_from_slice(&ce.to_le_bytes());
    layout.extend_from_slice(&16u32.to_le_bytes());
    let mut filters = vec![1u8, 1, 0, 0, 0, 0, 0, 0];
    filters.extend_from_slice(&0x8ECFu16.to_le_bytes());
    filters.extend_from_slice(&[0; 6]);
    object_header(
        &mut f,
        ds,
        &[(0x01, space), (0x03, dtype), (0x08, layout), (0x0B, filters)],
    );
    let mut t = b"TREE".to_vec();
    t.extend_from_slice(&[1, 0]);
    t.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
    t.extend_from_slice(&u64::MAX.to_le_bytes());
    t.extend_from_slice(&u64::MAX.to_le_bytes());
    let mut at = data;
    for (start, recs) in chunks {
        t.extend_from_slice(&(16 * recs.len() as u32).to_le_bytes());
        t.extend_from_slice(&1u32.to_le_bytes());
        t.extend_from_slice(&start.to_le_bytes());
        t.extend_from_slice(&0u64.to_le_bytes());
        t.extend_from_slice(&(at as u64).to_le_bytes());
        for r in recs {
            put(&mut f, at, r);
            at += 16;
        }
    }
    t.extend_from_slice(&[0; 24]);
    put(&mut f, ctree, &t);
    f
}

// --- End builder ---

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Refused modern layout: superblock version 2.
    println!("=== Refused modern layout (superblock v2) ===");
    let mut bytes = hdf5(1, 4, &[(0, vec![cd(1000, 10, 20, 1)])]);
    bytes[8] = 2; // superblock version 0 -> 2
    match Hdf5Reader::new(Cursor::new(bytes)) {
        Err(H5Error::Unsupported(msg)) => println!("H5Error::Unsupported: {msg}"),
        Err(e) => println!("unexpected error: {e}"),
        Ok(_) => println!("unexpected: opened"),
    }

    // 2. Failed chunk with ledger accounting: two chunks, one with ECF decode failure.
    println!("\n=== Failed chunk with ledger ===");
    let mut bytes = hdf5(
        8, // dataset extent: 8 events
        4, // chunk size: 4 events
        &[
            (0, vec![cd(100, 1, 2, 0), cd(200, 3, 4, 1), cd(300, 5, 6, 0), cd(400, 7, 8, 1)]),
            (4, vec![cd(500, 9, 10, 0), cd(600, 11, 12, 1), cd(700, 13, 14, 0), cd(800, 15, 16, 1)]),
        ],
    );
    // Patch the second chunk: set filter_mask from 1 (filter skipped) to 0 (filter applied),
    // so the reader tries ECF decode on the raw bytes and fails.
    // B-tree is at offset 1536; header is 24 bytes; each entry is 32 bytes.
    // Second entry's filter_mask is at 1536 + 24 + 32 + 4 = 1596.
    bytes[1596] = 0;
    // Corrupt the second chunk data so ECF decode fails.
    let second_chunk = 2048 + 4 * 16;
    for i in 0..64 {
        bytes[second_chunk + i] = 0xFF;
    }
    let mut reader = Hdf5Reader::new(Cursor::new(bytes))?;
    let (batch, ledger) = reader.read_all()?;
    println!("events:     {}", batch.len());
    println!("lost:       {:?}", ledger.events_lost());
    println!("{:?}", reader.counters);
    for r in ledger.records() {
        println!("  {:?} / {:?}: {:?}", r.stage, r.cause, r.events);
    }

    // 3. Open errors: no /CD group, a damaged group B-tree, and a chunk ECF cannot decode.
    println!("\n=== Open errors ===");
    let mut bytes = hdf5(1, 4, &[(0, vec![cd(1000, 10, 20, 1)])]);
    bytes[801..803].copy_from_slice(b"XX"); // the heap name "CD" -> "XX"
    match Hdf5Reader::new(Cursor::new(bytes)) {
        Err(e) => println!("no /CD group:      {e:?}"),
        Ok(_) => println!("no /CD group:      unexpected: opened"),
    }
    let mut bytes = hdf5(1, 4, &[(0, vec![cd(1000, 10, 20, 1)])]);
    bytes[320..324].copy_from_slice(b"XXXX"); // the root group's TREE signature
    match Hdf5Reader::new(Cursor::new(bytes)) {
        Err(e) => println!("damaged B-tree:    {e:?}"),
        Ok(_) => println!("damaged B-tree:    unexpected: opened"),
    }
    let mut out = Vec::new();
    match unievent_hdf5::ecf::decode_chunk(&[0xFF; 8], &mut out) {
        Err(e) => println!("ECF decode_chunk:  {e:?}"),
        Ok(n) => println!("ECF decode_chunk:  unexpected: {n} events"),
    }

    Ok(())
}
