use crate::{Options, Video};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use unievent_contract::{Record, StreamTail};
use unievent_core::Each;
use unievent_evidence::{Cause, Count, LossLedger, Stage, Unit};
use unievent_evt::{Decoder, Evt21Decoder};
use unievent_session::{Builder, Config, Item, Lane, LostBy, Policy, Reason, RecvError, Tail};

pub struct Capture {
    pub source: String,
    pub simulator: String,
    pub width: u16,
    pub height: u16,
    pub events: u64,
    pub on: u64,
    pub off: u64,
    pub packets: u64,
    pub bytes: u64,
    pub source_lost: u64,
    pub storage_lost: u64,
    pub lost: u64,
    pub backward_steps: u64,
    pub first_t: Option<i64>,
    pub last_t: Option<i64>,
    pub ended: Option<String>,
    pub tail: String,
    pub admitted: u64,
    pub declared_frames: Option<u64>,
    pub decoded_frames: u64,
    pub frame_count_check: String,
    pub frame_times: String,
    pub decoder_messages: Vec<String>,
    pub decode_damage: Vec<String>,
    pub clean: bool,
    pub published: bool,
    pub ledger: LossLedger,
}

impl Capture {
    pub fn report(&self) -> String {
        format!(
            "source={}\nsimulator={}\ngeometry={}x{}\nevents={}\non_events={}\noff_events={}\npackets={}\npayload_bytes={}\nsource_lost_packets={}\nstorage_lost_packets={}\nlane_lost={}\nbackward_steps={}\nfirst_t_us={}\nlast_t_us={}\ndeclared_frames={}\ndecoded_frames={}\nframe_count_check={}\nframe_times={}\ndecoder_messages={}\ndecode_damage={}\nended={}\ntail={}\nadmitted={}\nledger={}\nledger_clean={}\npublished={}\n",
            self.source, self.simulator, self.width, self.height, self.events, self.on, self.off, self.packets, self.bytes, self.source_lost, self.storage_lost, self.lost,
            self.backward_steps, self.first_t.map_or("none".into(), |t| t.to_string()), self.last_t.map_or("none".into(), |t| t.to_string()),
            self.declared_frames.map_or("none".into(), |n| n.to_string()), self.decoded_frames, self.frame_count_check, self.frame_times, self.decoder_messages.len(), self.decode_damage.len(),
            self.ended.as_deref().unwrap_or("none"), self.tail, self.admitted, self.ledger.to_json(), self.clean, self.published,
        )
    }
}

struct Output {
    destination: PathBuf,
    temporary: PathBuf,
    writer: io::BufWriter<std::fs::File>,
}

pub fn create_temporary(path: &Path, suffix: &str) -> io::Result<(PathBuf, std::fs::File)> {
    let name = path.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("{}: needs a file name", path.display())))?;
    for n in 0..1000u32 {
        let temporary = path.with_file_name(format!(".{}.{}.{n}.{suffix}", name.to_string_lossy(), std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io::Error::new(e.kind(), format!("creating {}: {e}", temporary.display()))),
        }
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{}: 1000 temporary names beside it are taken", path.display())))
}

impl Output {
    fn create(path: &Path) -> io::Result<Self> {
        let (temporary, file) = create_temporary(path, "part")?;
        Ok(Output { destination: path.to_path_buf(), temporary, writer: io::BufWriter::with_capacity(4 << 20, file) })
    }
    fn publish(mut self) -> io::Result<()> {
        self.writer.flush()?;
        self.writer.get_ref().sync_all()?;
        std::fs::rename(&self.temporary, &self.destination)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.temporary);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Losses {
    pub source: u64,
    pub storage: u64,
    pub lane: u64,
}

impl Losses {
    pub fn record(&self, ledger: &mut LossLedger) {
        if self.source > 0 {
            ledger.record_packets(Stage::Capture, Cause::SequenceGap, self.source, Count::at_least(Unit::Events, 0));
        }
        let transport = self.lane.max(self.storage);
        if transport > 0 {
            ledger.record_packets(Stage::Transport, Cause::QueueOverflow, transport, Count::at_least(Unit::Events, 0));
        }
    }
}

pub fn refuse_input_as_output(input: &Path, out: &Path) -> io::Result<()> {
    if unievent_backend::same_file(input, out) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("output {} is the input {}: refusing to overwrite it", out.display(), input.display())));
    }
    Ok(())
}

pub fn capture(path: &Path, o: Options, out: Option<&Path>, secs: Option<f64>, credits: usize) -> io::Result<Capture> {
    if let Some(out) = out {
        refuse_input_as_output(path, out)?;
    }
    let backend = Video::open(path, o)?;
    let decoded = backend.decoded();
    let g = backend.geometry();
    let max_packet = backend.options().max_packet as usize;
    let (source, simulator) = (backend.source(), backend.options().describe());
    let mut output = out.map(Output::create).transpose()?;
    if let Some(w) = output.as_mut() {
        w.writer.write_all(backend.raw_header().as_bytes())?;
    }
    let defaults = Config::default();
    let control = credits + 3;
    let cfg = Config { slots: credits + control + defaults.reserve, slot_bytes: max_packet, max_bytes: max_packet, ..defaults };
    let refused = |e: &dyn std::fmt::Debug| io::Error::other(format!("session: {e:?}"));
    let mut builder = Builder::new(cfg).map_err(|e| refused(&e))?;
    let lane = builder.subscribe("capture", Lane { credits, control, policy: Policy::Required { fail: true } }).map_err(|e| refused(&e))?;
    let session = builder.start(backend);
    let mut decoder = Evt21Decoder::new().with_geometry(g.width, g.height);
    let mut c = Capture {
        source, simulator, width: g.width, height: g.height, events: 0, on: 0, off: 0, packets: 0, bytes: 0, source_lost: 0, storage_lost: 0, lost: 0,
        backward_steps: 0, first_t: None, last_t: None, ended: None, tail: String::new(), admitted: 0, declared_frames: None, decoded_frames: 0, frame_count_check: String::new(), frame_times: String::new(),
        decoder_messages: Vec::new(), decode_damage: Vec::new(), clean: false, published: false, ledger: LossLedger::new(),
    };
    let (mut source_end, mut uncertain, mut werr) = (None, false, None::<io::Error>);
    let (mut source_seen, mut lane_seen) = (0u64, 0u64);
    let t0 = Instant::now();
    let mut stopped = false;
    let ended = loop {
        if !stopped && secs.is_some_and(|s| t0.elapsed().as_secs_f64() >= s) {
            session.stop();
            stopped = true;
        }
        let item = match lane.recv(Duration::from_millis(50)) {
            Ok(it) => it,
            Err(RecvError::Timeout) => continue,
            Err(_) => break None,
        };
        match item {
            Item::Packet(d) => d.with(|p| {
                if let Record::End { last_committed_seq, tail } = p.record {
                    source_end = Some((last_committed_seq, tail));
                }
                let Record::RawPacket(bytes) = p.record else { return };
                c.packets += 1;
                c.bytes += bytes.len() as u64;
                decoder.decode(bytes, &mut Each(|_x, _y, pol, t| {
                    c.events += 1;
                    if pol != 0 { c.on += 1 } else { c.off += 1 }
                    if c.last_t.is_some_and(|l| t < l) {
                        c.backward_steps += 1;
                    }
                    c.first_t.get_or_insert(t);
                    c.last_t = Some(t);
                }));
                if let (Some(w), None) = (output.as_mut(), werr.as_ref()) {
                    if let Err(e) = w.writer.write_all(bytes) {
                        werr = Some(e);
                        session.stop();
                    }
                }
            }),
            Item::Lost { first, last, by } => {
                match by {
                    LostBy::Source => source_seen += last - first + 1,
                    LostBy::Lane => lane_seen += last - first + 1,
                }
                decoder.gap();
            }
            Item::Skipped { lost, .. } => {
                lane_seen += lost;
                if lost > 0 {
                    decoder.gap();
                }
            }
            Item::Uncertain { .. } => {
                uncertain = true;
                decoder.gap();
            }
            Item::Ended(why) => break Some(why),
        }
    };
    session.stop();
    let health = match session.finish(Duration::from_secs(10)) {
        Ok(h) => h,
        Err(running) => running.0,
    };
    if let Some(e) = werr {
        return Err(io::Error::new(e.kind(), format!("writing the recording: {e}")));
    }
    let d = decoded.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    (c.declared_frames, c.decoded_frames, c.decoder_messages, c.decode_damage) = (d.declared, d.frames, d.messages.clone(), d.damage.clone());
    c.ended = ended.as_ref().map(|r| format!("{r:?}"));
    c.admitted = health.admitted;
    c.tail = format!("{:?}", health.tail);
    let losses = Losses {
        source: source_seen.max(health.source_lost),
        storage: health.starved + health.oversize,
        lane: health.lanes.iter().find(|l| l.name == "capture").map_or(lane_seen, |l| l.lost.max(lane_seen)),
    };
    (c.source_lost, c.storage_lost, c.lost) = (losses.source, losses.storage, losses.lane);
    losses.record(&mut c.ledger);
    c.ledger.anomaly(Stage::Transport, "refused_packets", health.refused);
    c.ledger.anomaly(Stage::Transport, "bytes_missing", health.bytes_missing);
    c.ledger.anomaly(Stage::Transport, "overlapping_extents", health.overlaps);
    c.ledger.anomaly(Stage::Decode, "decode_damage", d.damage.len() as u64);
    c.ledger.anomaly(Stage::Decode, "frame_count_verification_unavailable", d.count_unverified.is_some() as u64);
    c.ledger.anomaly(Stage::Decode, "presentation_times_unavailable", d.times_assumed.is_some() as u64);
    c.frame_count_check = match (&d.count_unverified, d.declared) {
        (Some(why), _) => format!("frame count verification unavailable: {why}"),
        (None, Some(n)) => format!("{} of {n} declared frames decoded", d.frames),
        (None, None) => "the container declares no frame count".into(),
    };
    c.frame_times = d.times_assumed.clone().unwrap_or_else(|| "as the source states them".into());
    let complete = matches!(source_end, Some((_, StreamTail::Complete))) && matches!(health.tail, Tail::Complete { .. });
    let missing = d.declared.map_or(0, |n| n.saturating_sub(d.frames));
    let unknown = Count::at_least(Unit::Events, 0);
    match &ended {
        Some(Reason::SourceFailed(_)) => c.ledger.record_frames(Stage::Capture, Cause::SourceError, missing, 0, 0, unknown, None),
        _ if d.short() => c.ledger.record_frames(Stage::Decode, Cause::TruncatedStream, missing, 0, 0, unknown, None),
        _ if !complete || uncertain => c.ledger.record_frames(Stage::Capture, Cause::TruncatedStream, 0, 0, 0, unknown, None),
        _ => {}
    }
    c.clean = ended == Some(Reason::SourceEnded) && complete && !uncertain && c.backward_steps == 0 && c.ledger.is_clean();
    if let Some(w) = output {
        if c.clean {
            w.publish()?;
            c.published = true;
        }
    }
    Ok(c)
}
