//! Pool budgets used by the Python live camera and replay session.
use unievent_session::Config;

pub(crate) const CONTROL: usize = 8;

pub(crate) fn session_config(credits: usize, max_packet: usize) -> Result<Config, String> {
    let defaults = Config::default();
    // One data slot per requested lane credit, plus its control records and the capture reserve.
    let slots = credits.checked_add(CONTROL).and_then(|n| n.checked_add(defaults.reserve))
        .ok_or_else(|| "session: credits exceed pool capacity".to_string())?;
    // Reserve one backend packet per slot so admission does not grow a slot while capturing.
    Ok(Config { slots, slot_bytes: max_packet, max_bytes: max_packet, ..defaults })
}
