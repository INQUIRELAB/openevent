//! Live event sources over a network, and the sender that feeds them.
//!
//! - [`source::NetSource`] receives UDP datagrams or one TCP connection, in our sequenced framing ([`wire`]) or in
//!   AEStream's UDP word format, and publishes contract packets like any other backend: the same session, ledger,
//!   recorder and viewers take it.
//! - Loss on our framing is exact: each packet carries its seq and the count of events before it, so a missing
//!   packet rises the [`source::GAP_PACKETS`] and [`source::GAP_EVENTS`] counters by exactly what never arrived.
//! - [`send`] streams sensor words (a recording, looped with its time shifted, or generated events) at a set rate.
//!   A live sender cannot wait: when its queue is full it drops whole packets, still numbering them, so the
//!   receiver counts them.

pub mod send;
pub mod source;
pub mod wire;

pub use source::{NetSource, NetStats, Options, Stall, Transport, Wire};
