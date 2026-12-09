//! Retained frame decoders. No untrusted count is used to reserve decoded event output.
use std::io::{Cursor, Read};
use crate::Compression;
use zstd::zstd_safe::{DCtx, InBuffer, OutBuffer, ResetDirective};

/// Each decoder is created when first used, then kept.
#[derive(Default)]
pub struct Codecs {
    lz4: Option<lz4_flex::frame::FrameDecoder<Cursor<Vec<u8>>>>,
    zstd: Option<DCtx<'static>>,
    zero_offsets: u64,
}
impl Codecs {
    /// The LZ4 matches with offset 0 of the last [`Codecs::expand`] (0 after any other): a match the LZ4 format
    /// forbids, decoded as the C library decodes it, as zero bytes.
    pub fn zero_offsets(&self) -> u64 {
        self.zero_offsets
    }

    pub fn expand(&mut self, compression: Compression, raw: &[u8], out: &mut Vec<u8>, limit: u64) -> Result<(), String> {
        self.zero_offsets = 0;
        out.clear();
        let limit = usize::try_from(limit).map_err(|_| "output limit exceeds address space")?;
        match compression {
            Compression::None => {
                if raw.len() > limit { return Err("decompressed size exceeds limit".into()); }
                // The reader borrows raw directly; this compatibility branch is used only by expand().
                out.extend_from_slice(raw);
                Ok(())
            }
            Compression::Lz4 | Compression::Lz4High => {
                if let Some(r) = crate::lz4frame::frame(raw, out, limit) {
                    return r.map(|z| self.zero_offsets = z);
                }
                out.clear();
                let known = if raw.get(..4) == Some(&[4, 34, 77, 24]) && raw.get(4).is_some_and(|f| f & 8 != 0) {
                    raw.get(6..14).map(|s| u64::from_le_bytes(s.try_into().unwrap()))
                } else { None };
                if known.is_some_and(|n| n > limit as u64) { return Err("decompressed size exceeds limit".into()); }
                let lz4 = self.lz4.get_or_insert_with(|| lz4_flex::frame::FrameDecoder::new(Cursor::new(Vec::new())));
                let input = lz4.get_mut();
                input.get_mut().clear();
                input.get_mut().extend_from_slice(raw);
                input.set_position(0);
                let result = bounded_read(lz4, out, limit, known.map(|n| n as usize));
                if result.is_err() || !closed(raw) {
                    // A failed frame may retain buffered bytes, history and checksum state, and a frame read without
                    // its end mark (cut at a block boundary, or stopped at an empty block) leaves the decoder inside
                    // it, where it would read the next packet's header as a block.
                    self.lz4 = None;
                }
                result.map_err(|e| format!("lz4: {e}"))
            }
            Compression::Zstd | Compression::ZstdHigh => {
                let zstd = self.zstd.get_or_insert_with(DCtx::create);
                zstd.reset(ResetDirective::SessionOnly).map_err(|e| format!("zstd reset: {e}"))?;
                let known = zstd::zstd_safe::get_frame_content_size(raw).ok().flatten();
                // Only a complete single frame may take the direct path. Concatenations use bounded streaming.
                if zstd::zstd_safe::find_frame_compressed_size(raw).ok() == Some(raw.len()) {
                    if let Some(n) = known {
                        if n > limit as u64 { return Err("decompressed size exceeds limit".into()); }
                        // The frame decodes into the spare capacity, never zero-filled first: `out` is empty, and
                        // zstd-safe's `WriteBuf` for `Vec` sets its length to the bytes the decoder reports written,
                        // none on an error, so no unwritten byte becomes part of it. libzstd refuses a frame that
                        // does not decode to exactly its declared size.
                        out.reserve(n as usize);
                        zstd.decompress(out, raw).map_err(|e| format!("zstd: {e}"))?;
                        return Ok(());
                    }
                }
                let mut input = InBuffer::around(raw);
                loop {
                    let old = input.pos;
                    let start = out.len();
                    let room = (limit.saturating_sub(start).saturating_add(1)).min(64 * 1024);
                    out.resize(start + room, 0);
                    let mut dst = OutBuffer::around(&mut out[start..]);
                    let remaining = zstd.decompress_stream(&mut dst, &mut input).map_err(|e| format!("zstd: {e}"))?;
                    let wrote = dst.pos();
                    out.truncate(start + wrote);
                    if out.len() > limit { return Err("decompressed size exceeds limit".into()); }
                    if remaining == 0 && input.pos == raw.len() { return Ok(()); }
                    if wrote == 0 && old == input.pos { return Err("zstd: incomplete frame".into()); }
                }
            }
        }
    }
}

/// Whether `raw` holds a standard LZ4 frame whose end mark lies inside it, every block before it with output: the
/// frames lz4_flex's decoder leaves at a frame boundary. Read from the block headers only.
fn closed(raw: &[u8]) -> bool {
    let Some(&[4, 34, 77, 24, flg, _]) = raw.get(..6) else { return false };
    let mut at = 7 + if flg & 0x08 != 0 { 8 } else { 0 } + if flg & 0x01 != 0 { 4 } else { 0 };
    let check = if flg & 0x10 != 0 { 4 } else { 0 };
    while let Some(w) = raw.get(at..at + 4) {
        let word = u32::from_le_bytes(w.try_into().unwrap());
        let len = (word & 0x7FFF_FFFF) as usize;
        if word == 0 {
            return true;
        }
        if len == 0 || (word & 0x8000_0000 == 0 && len == 1) {
            return false;
        }
        at += 4 + len + check;
    }
    false
}

fn bounded_read(reader: &mut impl Read, out: &mut Vec<u8>, limit: usize, known: Option<usize>) -> Result<(), std::io::Error> {
    // Pre-size once when the frame supplies a safe size; still read to EOF to check checksums and concatenations.
    if let Some(n) = known { out.reserve(n); }
    reader.take((limit as u64).saturating_add(1)).read_to_end(out)?;
    if out.len() > limit { return Err(std::io::Error::other("decompressed size exceeds limit")); }
    Ok(())
}
