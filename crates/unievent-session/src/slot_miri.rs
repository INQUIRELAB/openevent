//! Direct Miri coverage of Slot's raw pointer reads, one-time CRC write, Send/Sync sharing and unique-owner reuse.
use super::*;
use unievent_contract::{Coverage, Entries, Extensions};
use unievent_core::StreamId;

fn packet(bytes: &[u8], seq: u64) -> Packet<'_> {
    Packet {
        stream: StreamId(1), boot: BootId(1), contract: 1, seq,
        clock_epoch: ClockEpochId(1), tick_hz: 1_000_000, ticks: None,
        config: ConfigRef::Transition(unievent_core::ConfigEpochId(0)), coverage: Coverage::Packet,
        evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record: Record::RawPacket(bytes),
    }
}

#[test]
fn slot_seals_once_across_readers_and_reuses_unique_storage() {
    let crcs = Arc::new(AtomicU64::new(0));
    let mut slot = Arc::new(Slot::new(0, Arc::clone(&crcs), Arc::default()));
    for (seq, payload) in [(1, vec![1, 2, 3, 4]), (2, vec![7; 256]), (3, vec![9]) ] {
        let packet = packet(&payload, seq);
        let length = encoded_len(&packet).unwrap();
        assert!(encode(&mut slot, &packet, length));
        assert_eq!(slot.packet(), packet);
        assert_eq!(crcs.load(SeqCst), seq - 1);
        let held = Arc::clone(&slot);
        assert!(!encode(&mut slot, &packet, length), "shared slot was writable");
        let reader = std::thread::spawn(move || {
            assert_eq!(held.packet().seq, seq);
            let wire = held.wire();
            assert_eq!(Packet::decode(wire).unwrap().seq, seq);
            wire.to_vec()
        });
        let local_wire = slot.wire().to_vec();
        assert_eq!(reader.join().unwrap(), local_wire);
        assert_eq!(crcs.load(SeqCst), seq, "CRC must seal once for both readers");
        assert_eq!(Arc::strong_count(&slot), 1);
    }
}
