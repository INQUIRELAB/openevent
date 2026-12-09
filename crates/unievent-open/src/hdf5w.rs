use crate::registry::{EventSlice, EventStreamWriter, FormatWriter};
use crate::OpenError;
use std::fs::File;
use std::io::{BufWriter, Write};
use unievent_core::Geometry;

pub(crate) struct Writer;

fn header_json(header: &[(String, String)]) -> Result<Option<Vec<u8>>, OpenError> {
    Ok((!header.is_empty()).then(|| serde_json::to_vec(&header.iter().map(|(k, v)| [k.as_str(), v.as_str()]).collect::<Vec<_>>())).transpose()?)
}

fn create(path: &str) -> Result<BufWriter<File>, OpenError> {
    Ok(BufWriter::with_capacity(1 << 20, File::create(path)?))
}

fn close(w: BufWriter<File>) -> Result<(), OpenError> {
    w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(())
}

impl FormatWriter for Writer {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        let json = header_json(header)?;
        let mut w = create(path)?;
        unievent_hdf5::plain::write_event_list(&mut w, ev.x, ev.y, ev.t, ev.p, ev.geometry.width as u32, ev.geometry.height as u32, json.as_deref())?;
        w.flush()?;
        close(w)?;
        Ok(13 * ev.len() as u64)
    }

    fn stream(&self, path: &str, geometry: Geometry, header: &[(String, String)]) -> Result<Option<Box<dyn EventStreamWriter>>, OpenError> {
        let w = unievent_hdf5::plain::EventListWriter::new(create(path)?, geometry.width as u32, geometry.height as u32)?;
        Ok(Some(Box::new(ListStream { w, json: header_json(header)?, n: 0 })))
    }
}

struct ListStream {
    w: unievent_hdf5::plain::EventListWriter<BufWriter<File>>,
    json: Option<Vec<u8>>,
    n: u64,
}

impl EventStreamWriter for ListStream {
    fn push(&mut self, ev: &EventSlice<'_>) -> Result<(), OpenError> {
        self.w.push(ev.x, ev.y, ev.t, ev.p)?;
        self.n += ev.len() as u64;
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<u64, OpenError> {
        let ListStream { w, json, n } = *self;
        let (_, mut file) = w.finish(json.as_deref())?;
        file.flush()?;
        close(file)?;
        Ok(13 * n)
    }
}

pub(crate) struct Openeb;

impl FormatWriter for Openeb {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        let mut s = self.stream(path, ev.geometry, header)?.expect("the OpenEB layout streams");
        s.push(ev)?;
        s.finish()
    }

    fn stream(&self, path: &str, geometry: Geometry, header: &[(String, String)]) -> Result<Option<Box<dyn EventStreamWriter>>, OpenError> {
        let w = unievent_hdf5::plain::OpenebWriter::new(create(path)?, geometry.width as u32, geometry.height as u32, header)?;
        Ok(Some(Box::new(OpenebStream(w))))
    }
}

struct OpenebStream(unievent_hdf5::plain::OpenebWriter<BufWriter<File>>);

impl EventStreamWriter for OpenebStream {
    fn push(&mut self, ev: &EventSlice<'_>) -> Result<(), OpenError> {
        self.0.push(ev.x, ev.y, ev.p, ev.t)?;
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<u64, OpenError> {
        let (bytes, mut file) = self.0.finish()?;
        file.flush()?;
        close(file)?;
        Ok(bytes)
    }
}
