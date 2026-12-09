use crate::device::{Link, Stream};
use crate::protocol::{self, BIASES, OUTPUT_DISABLE, RO_CTRL};
use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

pub const FIRMWARE_BIASES: [u8; 13] = [0x7C, 0x53, 0x00, 0x66, 0x4D, 0x49, 0x5B, 0x14, 0x8C, 0x7C, 0x94, 0x74, 0x51];

#[derive(Debug)]
pub struct FakeState {
    pub regs: BTreeMap<u32, u32>,
    pub writes: Vec<(u32, u32)>,
    pub commands: usize,
    pub sensor_type: u8,
    pub serial: [u8; 4],
    pub stale: Vec<u8>,
    pub payload: Vec<u8>,
    pub cuts: Vec<usize>,
    pub at: usize,
    pub transfers: usize,
    pub allow: Option<usize>,
    pub unplug_at: Option<usize>,
    pub partial: usize,
    pub unplugged: bool,
    pub slept_us: u64,
    pub linger: Option<Duration>,
    pub cut_at: Option<Instant>,
    pub endless: bool,
    pub deaf: bool,
    pub slow: Option<Duration>,
    pub fail_commands: bool,
    pub bad_write_reply: Option<u32>,
    pub cancel_bytes: usize,
    pub cancelled: bool,
    pub stream_error: Option<(usize, io::ErrorKind)>,
    pub stuck: usize,
    pub ignore_writes: Option<u32>,
    pub unread_bits: BTreeMap<u32, u32>,
}

impl FakeState {
    pub fn streaming(&self) -> bool {
        self.regs.get(&RO_CTRL).is_some_and(|v| v & OUTPUT_DISABLE == 0) || (self.deaf && self.transfers > 0)
    }
}

#[derive(Clone)]
pub struct FakeLink(pub Arc<Mutex<FakeState>>);

impl FakeLink {
    pub fn new(payload: Vec<u8>, transfer: usize) -> Self {
        let cuts = (transfer..payload.len()).step_by(transfer.max(1)).chain([payload.len()]).collect();
        Self::with_cuts(payload, cuts)
    }

    pub fn with_cuts(payload: Vec<u8>, mut cuts: Vec<usize>) -> Self {
        cuts.retain(|&c| c <= payload.len());
        if cuts.last() != Some(&payload.len()) {
            cuts.push(payload.len());
        }
        let mut regs = BTreeMap::new();
        for (&(_, a), &b) in BIASES.iter().zip(&FIRMWARE_BIASES) {
            regs.insert(a, protocol::bias_word(b));
        }
        regs.insert(RO_CTRL, OUTPUT_DISABLE);
        FakeLink(Arc::new(Mutex::new(FakeState {
            regs,
            writes: Vec::new(),
            commands: 0,
            sensor_type: protocol::IMX636_TYPE,
            serial: [0x78, 0x56, 0x34, 0x12],
            stale: Vec::new(),
            payload,
            cuts,
            at: 0,
            transfers: 0,
            allow: None,
            unplug_at: None,
            partial: 0,
            unplugged: false,
            slept_us: 0,
            linger: None,
            cut_at: None,
            endless: false,
            deaf: false,
            slow: None,
            fail_commands: false,
            bad_write_reply: None,
            cancel_bytes: 0,
            cancelled: false,
            stream_error: None,
            stuck: 0,
            ignore_writes: None,
            unread_bits: BTreeMap::new(),
        })))
    }

    pub fn state(&self) -> std::sync::MutexGuard<'_, FakeState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn stale(self, bytes: Vec<u8>) -> Self {
        self.state().stale = bytes;
        self
    }

    pub fn unplug_after(self, transfers: usize) -> Self {
        self.state().unplug_at = Some(transfers);
        self
    }

    pub fn partial_at_unplug(self, bytes: usize) -> Self {
        self.state().partial = bytes;
        self
    }

    pub fn hold(self, transfers: usize) -> Self {
        self.state().allow = Some(transfers);
        self
    }

    pub fn linger(self, after_cutoff: Duration) -> Self {
        self.state().linger = Some(after_cutoff);
        self
    }

    pub fn endless_and_deaf(self) -> Self {
        {
            let mut s = self.state();
            s.endless = true;
            s.deaf = true;
        }
        self
    }

    pub fn cancel_holds(self, bytes: usize) -> Self {
        self.state().cancel_bytes = bytes;
        self
    }

    pub fn fail_stream_after(self, transfers: usize, kind: io::ErrorKind) -> Self {
        self.state().stream_error = Some((transfers, kind));
        self
    }

    pub fn never_complete(self, transfers: usize) -> Self {
        self.state().stuck = transfers;
        self
    }

    pub fn release(&self, transfers: usize) {
        let mut s = self.state();
        s.allow = Some(s.allow.unwrap_or(0) + transfers);
    }

    pub fn exhausted(&self) -> bool {
        let s = self.state();
        s.at == s.payload.len()
    }
}

fn gone() -> io::Error {
    io::Error::new(io::ErrorKind::NotConnected, "fake camera unplugged")
}

impl Link for FakeLink {
    fn sensor_type(&mut self) -> io::Result<u8> {
        let s = self.state();
        if s.unplugged {
            return Err(gone());
        }
        Ok(s.sensor_type)
    }

    fn command(&mut self, request: &[u8]) -> io::Result<Vec<u8>> {
        let slow = self.state().slow;
        if let Some(d) = slow {
            std::thread::sleep(d);
        }
        let mut s = self.state();
        if s.unplugged {
            return Err(gone());
        }
        if s.fail_commands {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "fake command pipe failed"));
        }
        s.commands += 1;
        if request.len() == 20 && request[..3] == [0x02, 0x01, 0x01] {
            let address = u32::from_le_bytes(request[12..16].try_into().expect("four bytes"));
            let mut reply = request.to_vec();
            if request[3] == 0x40 {
                let value = u32::from_le_bytes(request[16..20].try_into().expect("four bytes"));
                if s.ignore_writes != Some(address) {
                    let unread = s.unread_bits.get(&address).copied().unwrap_or(0);
                    s.regs.insert(address, value & !unread);
                }
                s.writes.push((address, value));
                if address == RO_CTRL && value & OUTPUT_DISABLE != 0 && s.cut_at.is_none() && s.transfers > 0 {
                    s.cut_at = Some(Instant::now());
                }
                if s.bad_write_reply == Some(address) {
                    reply[12] ^= 0x10;
                }
            } else {
                let value = s.regs.get(&address).copied().unwrap_or(0) | if matches!(address, 0xC0C4 | 0xD0C4) { 4 } else { 0 };
                reply[16..20].copy_from_slice(&value.to_le_bytes());
            }
            return Ok(reply);
        }
        if request.first() == Some(&protocol::SERIAL_REQUEST[0]) {
            let mut reply = vec![0u8; 16];
            reply[0] = request[0];
            reply[8..12].copy_from_slice(&s.serial);
            return Ok(reply);
        }
        Ok(request.to_vec())
    }

    fn sleep_us(&mut self, us: u32) {
        self.state().slept_us += u64::from(us);
    }

    fn stream(&mut self) -> io::Result<Box<dyn Stream>> {
        self.state().cancelled = false;
        Ok(Box::new(FakeStream(self.clone())))
    }

    fn versions(&mut self) -> Vec<(String, String)> {
        vec![("transport".into(), "fake".into())]
    }
}

struct FakeStream(FakeLink);

impl Stream for FakeStream {
    fn next(&mut self, out: &mut Vec<u8>, timeout: Duration) -> io::Result<bool> {
        let quiet = |t: Duration| {
            std::thread::sleep(t.min(Duration::from_millis(1)));
            Ok(false)
        };
        let mut s = self.0.state();
        if s.unplugged {
            return Err(gone());
        }
        if s.cancelled {
            let end = (s.at + s.cancel_bytes).min(s.payload.len());
            let start = s.at;
            out.extend_from_slice(&s.payload[start..end]);
            s.at = end;
            s.cancel_bytes = 0;
            drop(s);
            std::thread::sleep(timeout.min(Duration::from_millis(1)));
            return Ok(false);
        }
        if s.endless && s.at == s.payload.len() {
            s.at = 0;
        }
        let lingering = match (s.linger, s.cut_at) {
            (Some(l), Some(c)) => c.elapsed() >= l,
            _ => false,
        };
        if !s.streaming() && !lingering {
            if s.stale.is_empty() {
                drop(s);
                return quiet(timeout);
            }
            out.extend(std::mem::take(&mut s.stale));
            return Ok(true);
        }
        if let Some((n, kind)) = s.stream_error.filter(|&(n, _)| s.transfers >= n) {
            s.stream_error = None;
            return Err(io::Error::new(kind, format!("fake transfer failed after {n} transfers")));
        }
        if s.unplug_at.is_some_and(|n| s.transfers >= n) {
            s.unplugged = true;
            let end = (s.at + s.partial).min(s.payload.len());
            let start = s.at;
            out.extend_from_slice(&s.payload[start..end]);
            s.at = end;
            return Err(gone());
        }
        if s.at == s.payload.len() || (!lingering && s.allow.is_some_and(|a| s.transfers >= a)) {
            drop(s);
            return quiet(timeout);
        }
        let end = *s.cuts.iter().find(|&&c| c > s.at).expect("a cut at the payload's end");
        let start = s.at;
        out.extend_from_slice(&s.payload[start..end]);
        s.at = end;
        s.transfers += 1;
        Ok(true)
    }

    fn cancel(&mut self) {
        self.0.state().cancelled = true;
    }

    fn in_flight(&self) -> usize {
        let s = self.0.state();
        usize::from(s.cancelled && s.cancel_bytes > 0) + if s.cancelled { s.stuck } else { 0 }
    }
}
