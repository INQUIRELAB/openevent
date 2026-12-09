//! Batches of decoded events cut at every transition (I5): a batch holds consecutive `Decoded` packets, and
//! `RawPacket`s of a format it decodes (EVT 2.1), of one configuration reference and one clock epoch; any other item
//! (a control record, a loss, raw data it cannot decode, the end) closes it and passes through in order, so no
//! delivered batch spans a transition.
//!
//! With [`Batcher::decoding_raw`], raw packets are decoded by the batcher's own decoder, kept in step with the source's at every boundary the source
//! announces through the contract's discontinuity causes ([`unievent_backend::Follow`]): cleared where the source's
//! was cleared, doubted where it was doubted, cleared at every loss the lane reports, and started afresh at a new
//! boot, and cleared before a packet whose source bytes do not continue the ones before (a byte witness).
//! So a generic consumer decodes exactly what the source's own decoder did, and counts what it could not place
//! ([`Batcher::raw_counters`]).

use crate::{Copies, Delivery, Item, RecvError, Subscription, Values, BATCH_COPY};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::{Discontinuity, Follow};
use unievent_contract::{Evidence, Record};
use unievent_core::{ClockEpochId, ConfigRef, Geometry};
use unievent_evidence::DecodeCounters;
use unievent_evt::{Decoder, Evt21Decoder, TimeBase};
use unievent_stream::{EventBatch, SoaSink};

/// Decoded events of consecutive packets under one configuration and clock epoch.
#[derive(Debug)]
pub struct Batch {
    /// Each packet's seq, configuration reference and clock epoch, in order.
    pub parts: Vec<(u64, ConfigRef, ClockEpochId)>,
    /// Counter readings owned in packet order; each entry names its delivery seq in `parts`.
    /// Packets without readings have no entry. Readings stay cumulative and retain all flags and native units.
    pub evidence: Vec<PacketEvidence>,
    /// The values in effect (see [`Delivery::values`]).
    pub values: Option<Values>,
    pub events: EventBatch,
}

/// Owned counter readings attached to one batched packet.
#[derive(Debug)]
pub struct PacketEvidence {
    /// Session delivery sequence, matching a `Batch::parts` entry.
    pub seq: u64,
    /// Readings as published on that packet, including unknown, wrapped and saturated flags.
    pub readings: Vec<Evidence>,
}

#[derive(Debug)]
pub enum Batched {
    Events(Batch),
    /// Every item that is not a `Decoded` packet, in order.
    Item(Item),
}

/// When a batch closes: at `events` events (a packet is never split), at `parts` packets (empty packets add parts
/// but no events), or `age` after its first packet.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub events: usize,
    pub parts: usize,
    pub age: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { events: 4096, parts: 256, age: Duration::from_millis(50) }
    }
}

pub struct Batcher {
    sub: Subscription,
    clock: crate::seam::Clock,
    geometry: Geometry,
    limits: Limits,
    copies: Arc<Copies>,
    open: Option<(Batch, Instant)>,
    held: Option<Item>,
    raw: Option<Raw>,
    decode_raw: bool,
}

/// The decoder of a source's raw packets, and the boundaries it follows.
struct Raw {
    decoder: Evt21Decoder,
    follow: Follow,
}

impl Raw {
    fn fresh(g: Geometry) -> Evt21Decoder {
        Evt21Decoder::new().with_geometry(g.width, g.height).with_time_base(TimeBase::Absolute).with_tolerant_wrap(true)
    }
}

impl Batcher {
    /// `copies` is the session's ([`crate::Session::copies`]).
    pub fn new(sub: Subscription, geometry: Geometry, limits: Limits, copies: Arc<Copies>) -> Self {
        Batcher { clock: sub.0.clock.clone(), sub, geometry, limits, copies, open: None, held: None, raw: None, decode_raw: false }
    }

    /// Decodes the lane's raw packets into the batches too, when its source declares EVT 2.1. For a source that
    /// publishes its events only as raw words (a sensor backend); one that publishes the same events as `Decoded`
    /// records as well (the synthetic source) would have them twice.
    pub fn decoding_raw(mut self) -> Self {
        self.decode_raw = true;
        self
    }

    /// The counters of the decoder of raw packets (words it could not place, out of geometry, ...), once one ran.
    pub fn raw_counters(&self) -> Option<&DecodeCounters> {
        self.raw.as_ref().map(|r| r.decoder.counters())
    }

    /// Keeps the raw decoder in step before the next item, when the lane's source declares EVT 2.1: every packet's
    /// boundaries, every loss.
    fn follow(&mut self, it: &Item) {
        if !self.decode_raw || self.sub.format() != Some("EVT21") {
            return;
        }
        let g = self.geometry;
        let raw = self.raw.get_or_insert_with(|| Raw { decoder: Raw::fresh(g), follow: Follow::default() });
        match it {
            Item::Packet(d) => {
                match raw.follow.before(&d.packet()) {
                    Discontinuity::None => {}
                    Discontinuity::Gap => raw.decoder.gap(),
                    Discontinuity::Possible => raw.decoder.possible_gap(),
                    Discontinuity::Boot => raw.decoder = Raw::fresh(g),
                }
                // source bytes missing before this packet, or counted twice: its bytes do not continue
                // the ones before
                if d.bytes_witness().is_some() {
                    raw.decoder.gap();
                }
            }
            Item::Lost { .. } | Item::Uncertain { .. } => raw.decoder.gap(),
            Item::Skipped { lost, .. } => { if *lost > 0 { raw.decoder.gap(); } }
            Item::Ended(_) => {}
        }
    }

    fn joins(b: &Batch, d: &Delivery) -> bool {
        b.parts.last().is_some_and(|last| last.0 + 1 == d.seq && last.1 == d.config && last.2 == d.clock_epoch)
    }

    fn close(&mut self) -> Option<Batched> {
        self.open.take().map(|(b, _)| Batched::Events(b))
    }

    /// The next batch or item, waiting at most `timeout`; an open batch is closed when it reaches its limits.
    pub fn next(&mut self, timeout: Duration) -> Result<Batched, RecvError> {
        loop {
            let wait = self.open.as_ref().map_or(timeout, |(_, t)| timeout.min(self.limits.age.saturating_sub(self.clock.now().saturating_duration_since(*t))));
            let it = match self.held.take() {
                Some(it) => it,
                None => match self.sub.recv(wait) {
                    Ok(it) => {
                        self.follow(&it);
                        it
                    }
                    Err(e) => return self.close().ok_or(e),
                },
            };
            let raw = self.raw.is_some();
            let decoded = matches!(&it, Item::Packet(d) if !d.control && match d.packet().record {
                Record::Decoded(_) => true,
                Record::RawPacket(_) => raw,
                _ => false,
            });
            if !decoded {
                return Ok(match self.close() {
                    Some(b) => {
                        self.held = Some(it);
                        b
                    }
                    None => Batched::Item(it),
                });
            }
            let Item::Packet(d) = it else { unreachable!() };
            if self.open.as_ref().is_some_and(|(b, _)| !Self::joins(b, &d)) {
                if let Some(b) = self.close() {
                    self.held = Some(Item::Packet(d));
                    return Ok(b);
                }
            }
            let (b, opened) = self.open.get_or_insert_with(|| (Batch { parts: Vec::new(), evidence: Vec::new(), values: d.values.clone(), events: EventBatch::new(self.geometry) }, self.clock.now()));
            b.parts.push((d.seq, d.config, d.clock_epoch));
            if !d.packet().evidence.is_empty() {
                b.evidence.push(PacketEvidence { seq: d.seq, readings: d.packet().evidence.iter().collect() });
            }
            match d.packet().record {
                Record::Decoded(e) => {
                    b.events.reserve(e.len());
                    e.iter().for_each(|e| b.events.push(e.x, e.y, e.p as u8, e.t));
                }
                Record::RawPacket(bytes) => {
                    if let Some(r) = self.raw.as_mut() {
                        // the source publishes whole words: a frame's own words, with no marker among them
                        r.decoder.decode_frame(bytes, &mut SoaSink::new(&mut b.events));
                    }
                }
                _ => {}
            }
            self.copies.add(BATCH_COPY);
            crate::seam::at(crate::seam::At::BatchPart);
            let full = b.events.len() >= self.limits.events || b.parts.len() >= self.limits.parts || self.clock.now().saturating_duration_since(*opened) >= self.limits.age;
            if full {
                if let Some(b) = self.close() {
                    return Ok(b);
                }
            }
        }
    }
}
