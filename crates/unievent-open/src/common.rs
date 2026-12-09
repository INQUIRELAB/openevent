use crate::{Kind, OpenError, Opened};
use unievent_core::count::{Count, Unit};
use unievent_core::Sink;
use unievent_evidence::{AcquisitionId, Cause, LossLedger, Stage};

pub(crate) const GEOMETRY_KEY: &str = "event_vision_sdk.geometry";

pub(crate) fn ledger_for(path: &str) -> Result<LossLedger, OpenError> {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(LossLedger::for_acquisition(AcquisitionId::mint())),
        Err(e) => return Err(e.into()),
    };
    Ok(LossLedger::for_acquisition(AcquisitionId::for_file(std::path::Path::new(path), &meta)))
}

pub(crate) fn parse_geometry(s: &str) -> Option<(u16, u16)> {
    let (w, h) = s.trim().split_once('x')?;
    let g = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (g.0 > 0 && g.1 > 0).then_some(g)
}

pub(crate) fn geometry(stored: Option<(u16, u16)>, asked: Option<(u16, u16)>, what: &str) -> Result<(u16, u16), OpenError> {
    match (stored, asked) {
        (Some(s), Some(a)) if s != a => Err(format!("caller geometry {}x{} disagrees with the {what} file's {}x{}", a.0, a.1, s.0, s.1).into()),
        (Some(g), _) | (None, Some(g)) => Ok(g),
        (None, None) => Err(format!("the {what} file does not declare geometry; pass geometry=(width,height)").into()),
    }
}

pub(crate) struct Columns {
    pub x: Vec<u16>,
    pub y: Vec<u16>,
    pub p: Vec<u8>,
    pub t: Vec<i64>,
}

impl Columns {
    pub fn with_capacity(n: usize) -> Self {
        Columns { x: Vec::with_capacity(n), y: Vec::with_capacity(n), p: Vec::with_capacity(n), t: Vec::with_capacity(n) }
    }

    pub fn push(&mut self, row: usize, x: i64, y: i64, p: i64, t: i64, g: (u16, u16)) -> Result<(), OpenError> {
        if !(0..g.0 as i64).contains(&x) || !(0..g.1 as i64).contains(&y) {
            return Err(format!("record {row}: coordinate ({x},{y}) outside {}x{}", g.0, g.1).into());
        }
        if p != 0 && p != 1 {
            return Err(format!("record {row}: polarity {p} is not binary").into());
        }
        self.x.push(x as u16);
        self.y.push(y as u16);
        self.p.push(p as u8);
        self.t.push(t);
        Ok(())
    }

    pub fn deliver(self, path: &str, format: &str, g: (u16, u16), header: Vec<(String, String)>, sink: &mut dyn Sink) -> Result<Opened, OpenError> {
        self.deliver_with(ledger_for(path)?, true, format, g, header, sink)
    }

    pub(crate) fn deliver_with(self, mut ledger: LossLedger, unknown_io: bool, format: &str, g: (u16, u16), mut header: Vec<(String, String)>, sink: &mut dyn Sink) -> Result<Opened, OpenError> {
        let regressions = self.t.windows(2).filter(|w| w[1] < w[0]).count() as u64;
        ledger.anomaly(Stage::Decode, "time_regressions", regressions);
        if regressions != 0 {
            ledger.record(Stage::Decode, Cause::TimestampRegression, 0, 0, Count::exact(Unit::Events, 0), None);
        }
        if unknown_io {
            ledger.record(Stage::Io, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        sink.reserve_events(self.t.len());
        if let Some(&t) = self.t.first() {
            sink.clock_epoch(unievent_core::ClockEpoch { id: unievent_core::ClockEpochId(1), tick_hz: 1_000_000, opening: unievent_core::Opening::Start }, t);
        }
        sink.cd_columns(&self.x, &self.y, &self.p, &self.t);
        sink.flush();
        header.retain(|(k, _)| k != GEOMETRY_KEY);
        Ok(Opened { kind: Kind::Registered, format: format.into(), geometry: Some(g), header, ledger, time_unit: "us", archive: None })
    }
}

pub(crate) fn exact_micros(token: &str, unit: &str) -> Result<i64, String> {
    exact_ticks(token, unit, false)
}

pub(crate) fn exact_ticks(token: &str, unit: &str, nanos: bool) -> Result<i64, String> {
    let (neg, digits) = match token.strip_prefix('-') { Some(d) => (true, d), None => (false, token.strip_prefix('+').unwrap_or(token)) };
    let (int, frac) = digits.split_once('.').unwrap_or((digits, ""));
    if int.is_empty() && frac.is_empty() || !int.bytes().all(|b| b.is_ascii_digit()) || !frac.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("timestamp {token:?} is not a decimal number"));
    }
    let base: u32 = match unit { "s" => 6, "ms" => 3, "us" => 0, "ns" => 0, _ => return Err(format!("unsupported time_unit {unit:?}; choose us, ns, ms or s")) };
    let scale = if nanos && unit != "ns" { base + 3 } else { base };
    let frac = frac.trim_end_matches('0');
    let tick = if nanos { "nanoseconds" } else { "microseconds" };
    let lossy = || format!("timestamp {token:?} {unit} cannot be represented losslessly in integer {tick}");
    if frac.len() > scale as usize { return Err(lossy()); }
    let mut v: i128 = if int.is_empty() { 0 } else { int.parse::<i128>().map_err(|_| lossy())? };
    v = v * 10i128.pow(scale) + if frac.is_empty() { 0 } else { frac.parse::<i128>().map_err(|_| lossy())? * 10i128.pow(scale - frac.len() as u32) };
    if unit == "ns" && !nanos {
        if v % 1000 != 0 { return Err(lossy()); }
        v /= 1000;
    }
    let v = if neg { -v } else { v };
    i64::try_from(v).map_err(|_| lossy())
}

pub(crate) fn no_breaks(header: &[(String, String)], what: &str) -> Result<(), OpenError> {
    if header.iter().any(|(k, v)| k.contains(['\n', '\r']) || v.contains(['\n', '\r'])) {
        return Err(format!("a {what} header line cannot hold a line break").into());
    }
    Ok(())
}
