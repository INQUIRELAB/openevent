//! The recorder branch: a [`PacketRecorder`] on its own thread, fed by its own lane. A recorder error ends that lane only:
//! capture and every other lane go on, and health accounts for everything the recording no longer holds (I6): packets
//! the branch received after the error as unwritten, the rest as the lane's losses.

use crate::{Branch, Item, LostBy, Reason, RecvError, Shared, Subscription};
use std::io;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::Arc;
use std::time::Instant;
use unievent_contract::BackendContract;

/// A sink for the exact record of a session. `unievent_record::SessionRecorder` implements this trait for MCAP archives.
pub trait PacketRecorder: Send {
    /// Installs this session's copy accounting before the branch receives its first packet. Adapters that copy
    /// packet buffers record the copy at allocation; implementations that borrow may keep the default.
    fn set_copies(&mut self, _copies: Arc<crate::Copies>) {}
    /// The declaration for a boot, before its first packet. Supervision may supply further boots to the same sink.
    fn source(&mut self, _declaration: &BackendContract<'_>) -> io::Result<()> { Ok(()) }
    /// One admitted packet in wire form (CONTRACT.md), in sequence order, with its host arrival at capture.
    /// `seq` is the packet's sequence within its source boot, matching the wire.
    fn packet(&mut self, seq: u64, wire: &[u8], arrived: Instant) -> io::Result<()>;
    /// Seqs `first..=last` within the current source boot that this recording does not hold, and who lost them.
    fn lost(&mut self, first: u64, last: u64, by: LostBy) -> io::Result<()>;
    /// The source-boot seqs after `after` are not accounted: capture stopped answering, or the lane ended on its own (control
    /// overflow, full, its branch failed). Nothing follows but the close.
    fn uncertain(&mut self, after: u64) -> io::Result<()>;
    /// Nothing follows; `reason` says why.
    fn close(&mut self, reason: &Reason) -> io::Result<()>;
}

pub(crate) fn branch(s: &Shared, sub: Subscription, mut rec: Box<dyn PacketRecorder>, b: &Branch) {
    let (mut failed, mut wrote_end) = (false, false);
    let mut source: Option<Arc<BackendContract<'static>>> = None;
    let mut base = 0;
    loop {
        let it = match sub.recv(s.cfg.poll) {
            Ok(it) => it,
            Err(RecvError::Timeout) => continue,
            Err(RecvError::Closed) => return,
        };
        if failed {
            if let Item::Packet(_) = it {
                b.unwritten.fetch_add(1, SeqCst);
            }
            continue;
        }
        let r = match &it {
            Item::Packet(d) => {
                let numbered = local(d.seq, d.packet().seq).map(|offset| base = offset);
                let declared = if source.as_ref().is_some_and(|old| Arc::ptr_eq(old, &d.source)) { Ok(()) }
                    else { rec.source(&d.source).map(|()| source = Some(Arc::clone(&d.source))) };
                numbered.and(declared).and_then(|()| rec.packet(d.packet().seq, d.bytes(), d.arrived)).map(|()| {
                b.written.fetch_add(1, SeqCst);
                // The last End concludes: a supervised source's next boot may follow an uncertain one.
                wrote_end = d.end;
                })
            },
            Item::Lost { first, last, by } => local(*first, base).and_then(|a| local(*last, base).and_then(|z| rec.lost(a, z, *by))),
            // Recorder lanes retain exact progress instead of using viewer compaction.
            Item::Skipped { .. } => Err(io::Error::new(io::ErrorKind::InvalidData, "recorder lane compacted progress")),
            Item::Uncertain { after } => local(*after, base).and_then(|after| rec.uncertain(after)).map(|()| wrote_end = false),
            // The lane is complete only once the recording holds the End record and closed cleanly. An uncertain
            // suffix never follows a received End, so a recording told of one never certifies.
            Item::Ended(why) => rec.close(why).map(|()| sub.0.recorded.store(wrote_end, SeqCst)),
        };
        if let Err(e) = r {
            failed = true;
            if let Item::Packet(_) = it {
                b.unwritten.fetch_add(1, SeqCst);
            }
            // Formatted outside every lock: an error's formatter may block.
            let why = e.to_string();
            let _ = b.failed.set(why.clone());
            sub.fail(why);
        }
    }
}

/// Removes the session offset without inventing a position for a range outside its current source boot.
fn local(seq: u64, base: u64) -> io::Result<u64> {
    seq.checked_sub(base).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "recording position precedes its source boot"))
}
