use crate::device::{Link, Stream};
use crate::protocol::{self, COMMAND_IN, COMMAND_OUT, DATA_IN, INTERFACE, PRODUCT, SENSOR_TYPE_REQUEST, TRANSFER_BYTES, VENDOR};
use nusb::transfer::{Buffer, Bulk, ControlIn, ControlType, In, Out, Recipient, TransferError};
use nusb::{Endpoint, MaybeFuture};
use std::io;
use std::time::Duration;

pub const TIMEOUT: Duration = Duration::from_secs(1);
pub const IN_FLIGHT: usize = crate::IN_FLIGHT_TRANSFERS;
const REPLY_BYTES: usize = 1024;

pub struct UsbLink {
    interface: nusb::Interface,
    out: Endpoint<Bulk, Out>,
    reply: Endpoint<Bulk, In>,
    speed: Option<nusb::Speed>,
    location: String,
    transfer: usize,
    in_flight: usize,
}

fn transfer<D: nusb::transfer::EndpointDirection>(ep: &mut Endpoint<Bulk, D>, buf: Buffer) -> io::Result<Buffer> {
    let c = ep.transfer_blocking(buf, TIMEOUT);
    match c.status {
        Ok(()) => Ok(c.buffer),
        Err(TransferError::Cancelled) => Err(io::Error::new(io::ErrorKind::TimedOut, format!("USB transfer on endpoint {:#04x} timed out after {TIMEOUT:?}", ep.endpoint_address()))),
        Err(e) => Err(e.into()),
    }
}

impl UsbLink {
    pub fn list() -> io::Result<Vec<nusb::DeviceInfo>> {
        Ok(nusb::list_devices().wait()?.filter(|d| d.vendor_id() == VENDOR && d.product_id() == PRODUCT).collect())
    }

    pub fn open(info: &nusb::DeviceInfo) -> io::Result<Self> {
        let device = info.open().wait()?;
        let interface = device.claim_interface(INTERFACE).wait()?;
        let out = interface.endpoint::<Bulk, Out>(COMMAND_OUT)?;
        let reply = interface.endpoint::<Bulk, In>(COMMAND_IN)?;
        Ok(UsbLink { interface, out, reply, speed: device.speed(), location: format!("{info:?}"), transfer: TRANSFER_BYTES, in_flight: IN_FLIGHT })
    }

    pub fn with_transfers(mut self, bytes: usize, in_flight: usize) -> Self {
        (self.transfer, self.in_flight) = (bytes.max(512) & !511, in_flight.max(1));
        self
    }

    pub fn find(serial: Option<&str>) -> io::Result<Self> {
        let found = Self::list()?;
        if found.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("no IDS uEye EVS camera (USB {VENDOR:04x}:{PRODUCT:04x}) is connected, or its driver is not WinUSB/libusb-accessible")));
        }
        let mut seen = Vec::new();
        for info in &found {
            let mut link = Self::open(info)?;
            let Some(want) = serial else { return Ok(link) };
            let got = link.command(&protocol::SERIAL_REQUEST).ok().and_then(|r| protocol::serial(&r));
            if got.as_deref() == Some(want) {
                return Ok(link);
            }
            seen.push(got.unwrap_or_else(|| "unreadable".into()));
        }
        Err(io::Error::new(io::ErrorKind::NotFound, format!("no IDS uEye EVS camera with serial {}: found {seen:?}", serial.unwrap_or_default())))
    }
}

impl Link for UsbLink {
    fn sensor_type(&mut self) -> io::Result<u8> {
        let r = self
            .interface
            .control_in(ControlIn { control_type: ControlType::Vendor, recipient: Recipient::Device, request: SENSOR_TYPE_REQUEST, value: 0, index: 0, length: 2 }, TIMEOUT)
            .wait()
            .map_err(io::Error::from)?;
        r.first().copied().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty sensor-type reply"))
    }

    fn command(&mut self, request: &[u8]) -> io::Result<Vec<u8>> {
        let sent = transfer(&mut self.out, Buffer::from(request.to_vec()))?;
        if sent.len() != request.len() {
            return Err(io::Error::new(io::ErrorKind::WriteZero, format!("short command write: {} of {} bytes", sent.len(), request.len())));
        }
        Ok(transfer(&mut self.reply, Buffer::new(REPLY_BYTES))?.into_vec())
    }

    fn sleep_us(&mut self, us: u32) {
        std::thread::sleep(Duration::from_micros(u64::from(us)));
    }

    fn stream(&mut self) -> io::Result<Box<dyn Stream>> {
        Ok(Box::new(UsbStream { ep: self.interface.endpoint::<Bulk, In>(DATA_IN)?, spare: Vec::new(), cancelled: false, transfer: self.transfer, in_flight: self.in_flight }))
    }

    fn versions(&mut self) -> Vec<(String, String)> {
        vec![("usb_speed".into(), format!("{:?}", self.speed)), ("usb_device".into(), self.location.clone()), ("transport".into(), "nusb 0.2.9 bulk".into())]
    }
}

struct UsbStream {
    ep: Endpoint<Bulk, In>,
    spare: Vec<Buffer>,
    cancelled: bool,
    transfer: usize,
    in_flight: usize,
}

impl Stream for UsbStream {
    fn next(&mut self, out: &mut Vec<u8>, timeout: Duration) -> io::Result<bool> {
        while !self.cancelled && self.ep.pending() < self.in_flight {
            let mut b = self.spare.pop().unwrap_or_else(|| self.ep.allocate(self.transfer));
            b.clear();
            b.set_requested_len(self.transfer);
            self.ep.submit(b);
        }
        let Some(c) = self.ep.wait_next_complete(timeout) else { return Ok(false) };
        let status = c.status;
        out.extend_from_slice(&c.buffer[..c.actual_len.min(c.buffer.len())]);
        self.spare.push(c.buffer);
        match status {
            Ok(()) => Ok(true),
            Err(TransferError::Cancelled) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    fn cancel(&mut self) {
        self.cancelled = true;
        self.ep.cancel_all();
    }

    fn in_flight(&self) -> usize {
        self.ep.pending()
    }
}
