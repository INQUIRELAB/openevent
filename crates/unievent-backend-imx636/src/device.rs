use crate::protocol::{self, Step, BIASES};
use std::io;
use std::time::{Duration, Instant};

pub trait Link: Send {
    fn sensor_type(&mut self) -> io::Result<u8>;
    fn command(&mut self, request: &[u8]) -> io::Result<Vec<u8>>;
    fn sleep_us(&mut self, us: u32);
    fn stream(&mut self) -> io::Result<Box<dyn Stream>>;
    fn versions(&mut self) -> Vec<(String, String)> {
        Vec::new()
    }
}

pub trait Stream: Send {
    fn next(&mut self, out: &mut Vec<u8>, timeout: Duration) -> io::Result<bool>;
    fn cancel(&mut self) {}
    fn in_flight(&self) -> usize {
        0
    }
}

pub fn lost(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::NotConnected | io::ErrorKind::ConnectionAborted | io::ErrorKind::BrokenPipe)
}

pub const FLUSH_QUIET: Duration = Duration::from_millis(100);
pub const FLUSH_LIMIT: Duration = Duration::from_secs(2);

pub struct Device<L: Link> {
    link: L,
    pub serial: Option<String>,
    pub sensor_type: u8,
    pub firmware: [u8; 13],
    pub biases: [u8; 13],
}

pub struct Booted {
    pub stream: Box<dyn Stream>,
    pub stale_bytes: u64,
}

impl<L: Link> Device<L> {
    pub fn open(mut link: L) -> io::Result<Self> {
        let sensor_type = link.sensor_type()?;
        if sensor_type != protocol::IMX636_TYPE && sensor_type != protocol::IMX646_TYPE {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("sensor type {sensor_type:#04x} is not an IMX636 (0x31) or IMX646 (0x35)")));
        }
        let mut serial = None;
        for request in protocol::PROBE {
            let reply = link.command(request)?;
            if request[0] == protocol::SERIAL_REQUEST[0] {
                serial = protocol::serial(&reply).or(serial);
            }
        }
        let mut d = Device { link, serial, sensor_type, firmware: [0; 13], biases: [0; 13] };
        for (i, &(_, a)) in BIASES.iter().enumerate() {
            d.firmware[i] = d.read(a)? as u8;
        }
        d.biases = d.firmware;
        Ok(d)
    }

    pub fn read(&mut self, address: u32) -> io::Result<u32> {
        let reply = self.link.command(&protocol::read_request(address))?;
        protocol::read_reply(address, &reply)
    }

    pub fn run(&mut self, steps: &[Step]) -> io::Result<()> {
        for &s in steps {
            match s {
                Step::Write(a, v) => {
                    let request = protocol::write_request(a, v);
                    protocol::write_reply(&request, &self.link.command(&request)?)?;
                }
                Step::Sleep(us) => self.link.sleep_us(us),
            }
        }
        Ok(())
    }

    pub fn boot(&mut self, offsets: &[i16; 13], external_trigger: bool, mask: &[(u16, u16)]) -> io::Result<Booted> {
        self.boot_with(offsets, external_trigger, mask, &mut |_| Ok(()))
    }

    pub fn boot_with(&mut self, offsets: &[i16; 13], external_trigger: bool, mask: &[(u16, u16)], before_start: &mut dyn FnMut(&mut Self) -> io::Result<()>) -> io::Result<Booted> {
        self.run(&protocol::stop())?;
        self.run(&protocol::destroy())?;
        self.run(&protocol::init(external_trigger))?;
        let mut stream = self.link.stream()?;
        let mut stale_bytes = 0u64;
        let mut buf = Vec::with_capacity(protocol::TRANSFER_BYTES);
        let until = Instant::now() + FLUSH_LIMIT;
        loop {
            buf.clear();
            let got = stream.next(&mut buf, FLUSH_QUIET);
            stale_bytes += buf.len() as u64;
            if !got? || buf.is_empty() {
                break;
            }
            if Instant::now() >= until {
                return Err(io::Error::new(io::ErrorKind::TimedOut, format!("the data endpoint did not go quiet within {FLUSH_LIMIT:?} before start ({stale_bytes} bytes drained)")));
            }
        }
        self.link.command(&protocol::SERIAL_REQUEST)?;
        for i in 0..13 {
            self.biases[i] = protocol::biased(self.firmware[i], offsets[i]);
        }
        self.run(&protocol::configure(&self.biases, mask))?;
        before_start(self)?;
        self.run(&protocol::start())?;
        Ok(Booted { stream, stale_bytes })
    }

    pub fn cutoff(&mut self) -> io::Result<()> {
        self.run(&protocol::stop())
    }

    pub fn halt(&mut self) -> Vec<String> {
        let restore = protocol::configure(&self.firmware, &[]);
        let mut failed = Vec::new();
        for (what, steps) in [("restore biases", &restore[..13]), ("stop", &protocol::stop()[..]), ("destroy", &protocol::destroy()[..])] {
            if let Err(e) = self.run(steps) {
                failed.push(format!("{what}: {e}"));
            }
        }
        failed
    }

    pub fn versions(&mut self) -> Vec<(String, String)> {
        let mut v = vec![("sensor_type".to_string(), format!("{:#04x}", self.sensor_type))];
        v.extend(BIASES.iter().zip(self.biases).map(|(&(n, _), b)| (format!("bias_{n}"), b.to_string())));
        v.extend(self.link.versions());
        v
    }
}
