//! Terminal publication, losing allocation reclamation and the lane-owned raw pointer's lifetime.
use super::*;
use std::sync::Barrier;

fn lane() -> Arc<LaneState> {
    lane_state(seam::Clock::default(), &Config::default(), "terminal-miri",
        Lane { credits: 1, control: 2, policy: Policy::DropNewest }, false, Credits::default())
}

#[test]
fn today_term_first_publisher_stays_readable_until_lane_drop() {
    let lane = lane();
    assert!(lane.term().is_none());
    assert!(lane.publish(Terminal { marks: vec![Mark::Lost(2, 3, LostBy::Lane), Mark::Suffix], reason: Reason::Stopped }));
    let held = lane.term().unwrap();
    // Keep this borrow across another thread's losing publication and destruction of its String/Vec.
    let other = Arc::clone(&lane);
    let loser = thread::spawn(move || other.publish(Terminal {
        marks: vec![Mark::Skipped(4, 6, 1)], reason: Reason::SourceFailed("losing allocation".repeat(8)),
    }));
    assert!(!loser.join().unwrap(), "TERM_WINNER_MUST_NOT_BE_REPLACED");
    assert!(std::ptr::eq(held, lane.term().unwrap()), "terminal pointer changed after a losing publication");
    assert_eq!(held.reason, Reason::Stopped);
    assert!(matches!(held.marks.as_slice(), [Mark::Lost(2, 3, LostBy::Lane), Mark::Suffix]));
    // Miri checks that the losing record was freed and dropping the last lane frees the winning record once.
}

#[test]
fn term_racing_publishers_leave_one_readable_winner() {
    let lane = lane();
    let start = Arc::new(Barrier::new(3));
    let handles: Vec<_> = ["capture", "watchdog"].into_iter().map(|name| {
        let lane = Arc::clone(&lane);
        let start = Arc::clone(&start);
        thread::spawn(move || {
            start.wait();
            (name, lane.publish(Terminal { marks: vec![Mark::Suffix], reason: Reason::SourceFailed(name.into()) }))
        })
    }).collect();
    start.wait();
    let results: Vec<_> = handles.into_iter().map(|handle| handle.join().unwrap()).collect();
    assert_eq!(results.iter().filter(|(_, won)| *won).count(), 1);
    let name = results.iter().find(|(_, won)| *won).unwrap().0;
    assert_eq!(lane.term().unwrap().reason, Reason::SourceFailed(name.into()));
    assert!(matches!(lane.term().unwrap().marks.as_slice(), [Mark::Suffix]));
}
