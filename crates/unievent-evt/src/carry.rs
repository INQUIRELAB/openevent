//! Chunk-split independence. A decoder's `run` consumes every complete word and multi-word group of a slice and
//! returns how many bytes it used; it stops early only at an incomplete group at the end (fewer than
//! `MAX_GROUP` = 8 bytes). The bytes it leaves are carried and decoded with the next slice, so the output is the
//! same for every way of splitting the stream.

use unievent_core::Sink;

pub(crate) const CARRY: usize = 16;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Carry {
    pub buf: [u8; CARRY],
    pub len: usize,
}

pub(crate) trait Runner {
    fn run<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) -> usize;
    fn carry(&mut self) -> &mut Carry;
    /// The carry path's copy of `run`, kept out of line so the hot loop is inlined once.
    #[inline(never)]
    fn run_cold<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) -> usize {
        self.run(bytes, sink)
    }
}

#[inline(always)]
pub(crate) fn feed<R: Runner, S: Sink>(r: &mut R, mut input: &[u8], sink: &mut S) {
    // Complete the carried bytes first, 16 at a time; each pass consumes at least one word while input remains.
    loop {
        let c = r.carry();
        if c.len == 0 || input.is_empty() {
            break;
        }
        let take = (CARRY - c.len).min(input.len());
        c.buf[c.len..c.len + take].copy_from_slice(&input[..take]);
        c.len += take;
        input = &input[take..];
        let (buf, len) = (c.buf, c.len);
        let used = r.run_cold(&buf[..len], sink);
        let c = r.carry();
        c.buf[..len - used].copy_from_slice(&buf[used..len]);
        c.len = len - used;
    }
    if r.carry().len == 0 {
        let used = r.run(input, sink);
        let rest = &input[used..];
        debug_assert!(rest.len() < CARRY / 2);
        let c = r.carry();
        c.buf[..rest.len()].copy_from_slice(rest);
        c.len = rest.len();
    }
    sink.flush();
}
