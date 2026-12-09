//! Browser-independent checks execute the production JavaScript, with Node and a minimal DOM.
use std::path::PathBuf;
use std::process::Command;

fn check(name: &str) {
    run("tests/meters_web.js", name);
}

fn run(file: &str, name: &str) {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(file);
    let result = Command::new("node").arg(script).arg(name).output()
        .unwrap_or_else(|e| panic!("JavaScript behavior tests need Node: {e}"));
    assert!(result.status.success(), "{name}:\n{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
}

#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn calm_tooltip_requires_open_recording() { check("calm_tooltip_requires_open_recording"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn live_ledger_waits_for_first_delivery() { check("live_ledger_waits_for_first_delivery"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn raw_file_ledger_uses_sdk_event_loss() { check("raw_file_ledger_uses_sdk_event_loss"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn file_transport_preserves_playback_time_and_controls() { check("file_transport_preserves_playback_time_and_controls"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn scaled_file_reports_shrink_factor() { check("scaled_file_reports_shrink_factor"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn notification_gaps_remain_visible_and_not_clean() { check("notification_gaps_remain_visible_and_not_clean"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn basic_reports_file_loss_shrink_and_notification_gaps() { check("basic_reports_file_loss_shrink_and_notification_gaps"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn comments_match_list_and_disk_event_behavior() { check("comments_match_list_and_disk_event_behavior"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn basic_accepts_the_server_meter_schema() { check("basic_accepts_the_server_meter_schema"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn hidden_page_pings_so_the_server_does_not_drop_it_as_idle() { check("hidden_page_pings_so_the_server_does_not_drop_it_as_idle"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn loss_markers_stay_bounded_for_a_page_left_open() { check("loss_markers_stay_bounded_for_a_page_left_open"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn an_idle_sensor_without_controls_is_asked_at_most_once_per_5_s() { run("tests/imx636_web.js", "an_idle_sensor_without_controls_is_asked_at_most_once_per_5_s"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn a_sensor_studio_has_no_controls_for_is_not_asked_again() { run("tests/imx636_web.js", "a_sensor_studio_has_no_controls_for_is_not_asked_again"); }
#[test] #[ignore = "requires Node; cargo xtask runs this suite when Node is available"] fn the_live_label_names_the_sensor_and_its_geometry() { run("tests/imx636_web.js", "the_live_label_names_the_sensor_and_its_geometry"); }
