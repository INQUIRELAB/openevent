//! unievent-lz4: LZ4 blocks decoded by the LZ4 1.10 C decoder into a vector, with the vector's own last bytes as
//! the history a block may refer to.

use unievent_lz4::decode_block;

fn main() {
    // Token 0x32: 3 literals ("abc"), then a match of 2 + 4 = 6 bytes at offset 3. Token 0x50: 5 last literals.
    let first = [0x32, b'a', b'b', b'c', 3, 0, 0x50, b'h', b'e', b'l', b'l', b'o'];
    let mut out = Vec::new();
    let r = decode_block(&first, &mut out, 64, 0);
    println!("first block:  {r:?} -> {:?}", String::from_utf8_lossy(&out));

    // Token 0x04: no literal, a match of 4 + 4 = 8 bytes at offset 5, which lies in the bytes already in `out`.
    // Token 0x50: 5 last literals. A block ends with at least 5 literals, or the decoder refuses it.
    let second = [0x04, 5, 0, 0x50, b'w', b'o', b'r', b'l', b'd'];
    let mut alone = Vec::new();
    println!("second block, no history:   {:?}", decode_block(&second, &mut alone, 64, 0));
    let history = out.len();
    let r = decode_block(&second, &mut out, 64, history);
    println!("second block, with history: {r:?} -> {:?}", String::from_utf8_lossy(&out));

    // `max` bounds the output: a block that needs more is refused and the vector is unchanged.
    let mut small = Vec::new();
    println!("first block, max 8: {:?}, {} bytes in the vector", decode_block(&first, &mut small, 8, 0), small.len());

    // A match with offset 0 breaks the format. The decoder decodes it and counts it.
    let zero = [0x32, b'a', b'b', b'c', 0, 0, 0x50, b'h', b'e', b'l', b'l', b'o'];
    let mut z = Vec::new();
    let r = decode_block(&zero, &mut z, 64, 0);
    println!("offset 0:     {r:?} -> {z:?}");
}
