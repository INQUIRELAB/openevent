use crate::{decode_all, detect, Kind, OpenError, Request};
use unievent_core::Sink;
use unievent_evt::TimeBase;

#[derive(Default)]
pub struct Columns {
    pub x: Vec<u16>,
    pub y: Vec<u16>,
    pub p: Vec<u8>,
    pub t: Vec<i64>,
}

impl Sink for Columns {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.cd(x0 + m.trailing_zeros() as u16, y, p, t);
            m &= m - 1;
        }
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.x.push(x);
        self.y.push(y);
        self.p.push(p);
        self.t.push(t);
    }
    fn cd_columns(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64]) {
        self.x.extend_from_slice(x);
        self.y.extend_from_slice(y);
        self.p.extend_from_slice(p);
        self.t.extend_from_slice(t);
    }
    fn reserve_events(&mut self, n: usize) {
        self.x.reserve(n);
        self.y.reserve(n);
        self.p.reserve(n);
        self.t.reserve(n);
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn request(o: &unievent_datasets::Options) -> Request {
    Request { format: o.format.clone(), stream: o.stream.clone(), geometry: o.geometry, columns: o.columns.clone(), chip: o.chip.clone(), convention: o.convention.clone(),
        time_unit: o.time_unit.clone(), timestamp_unit: o.timestamp_unit.clone(), max_events: o.max_events, drop_columns: o.drop_columns.clone(), strict_geometry: o.strict_geometry, ..Request::default() }
}

pub fn registered(path: &str, format: Option<&str>) -> Result<bool, OpenError> {
    Ok(detect(path, format)? == Kind::Registered)
}

pub fn recording(path: &str, options: unievent_datasets::Options) -> Result<unievent_datasets::Recording, OpenError> {
    let req = request(&options);
    let mut cols = Columns::default();
    let opened = decode_all(path, &req, TimeBase::FirstTimeHigh, &mut cols)?;
    let (w, h) = opened.geometry.ok_or("the registered reader returned no geometry")?;
    let regressions = cols.t.windows(2).filter(|w| w[1] < w[0]).count() as u64;
    let mut header = opened.header;
    header.push(("dataset.time_unit".into(), opened.time_unit.into()));
    let first = cols.t.first().copied();
    let mut events = unievent_stream::EventBatch::from_columns(cols.x, cols.y, cols.t, cols.p, unievent_core::Geometry::new(w, h)).map_err(|e| format!("{e:?}"))?;
    if let Some(t) = first {
        events.open_epoch(unievent_core::ClockEpoch { id: unievent_core::ClockEpochId(1), tick_hz: 1_000_000, opening: unievent_core::Opening::Start }, t);
    }
    let file_size = if crate::sources::generated(path).is_some() { 0 } else { std::fs::metadata(path)?.len() };
    Ok(unievent_datasets::Recording { events, ledger: opened.ledger, format: opened.format, header, file_size, time_unit: opened.time_unit, time_regressions: regressions })
}

pub fn dataset_probe(path: &str, options: unievent_datasets::Options) -> Result<(unievent_datasets::Recording, bool), OpenError> {
    if registered(path, options.format.as_deref())? {
        return Ok((recording(path, options)?, true));
    }
    Ok(unievent_datasets::probe(path, options)?)
}

pub fn dataset_open(path: &str, options: unievent_datasets::Options) -> Result<unievent_datasets::Recording, OpenError> {
    if registered(path, options.format.as_deref())? {
        return recording(path, options);
    }
    Ok(unievent_datasets::open(path, options)?)
}
