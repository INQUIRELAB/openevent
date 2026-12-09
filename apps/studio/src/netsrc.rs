//! Network sources for `--dev`: `udp://HOST:PORT` and `tcp://HOST:PORT` (our sequenced EVT 2.1 framing) and
//! `aestream://HOST:PORT` (AEStream's UDP words) and `ros2-dvs://HOST:PORT` (ROS 2 event arrays, one CDR message per
//! datagram). Studio streams them through the same session as the camera.

/// The sources `--dev` takes besides a V4L2 device and `replay:FILE`, as Studio lists them.
pub const KINDS: [(&str, &str); 4] = [("udp://", "UDP stream (EVT 2.1, sequenced)"), ("tcp://", "TCP stream (EVT 2.1, sequenced)"), ("aestream://", "AEStream UDP"), ("ros2-dvs://", "ROS 2 dvs_msgs/EventArray (CDR over UDP)")];

fn ros2_dvs(b: &[u8], out: &mut Vec<(u16, u16, u8, i64)>) -> Result<(), String> {
    unievent_datasets::ros2_event_array(b, &mut |x, y, p, t| out.push((x, y, p, t))).map(|_| ())
}

pub fn is_network(dev: &str) -> bool {
    KINDS.iter().any(|k| dev.starts_with(k.0))
}

/// The display name of a network `--dev`.
pub fn name(dev: &str) -> &'static str {
    KINDS.iter().find(|k| dev.starts_with(k.0)).map_or("network", |k| k.1)
}

#[cfg(test)]
mod tests {
    #[test]
    fn studio_lists_and_opens_every_network_source() {
        for (scheme, _) in super::KINDS {
            let dev = format!("{scheme}127.0.0.1:0");
            assert!(super::is_network(&dev), "STUDIO_LISTS_NETWORK_SOURCES {dev}");
            assert!(super::open(&dev).is_ok(), "STUDIO_OPENS_NETWORK_SOURCES {dev}");
        }
        assert!(!super::is_network("/dev/video0") && !super::is_network("replay:x.raw"));
    }
}

pub fn open(dev: &str) -> Result<unievent_backend_net::NetSource, String> {
    use unievent_backend_net::{NetSource, Options, Transport, Wire};
    let (scheme, addr) = dev.split_once("://").ok_or_else(|| format!("{dev}: expected SCHEME://HOST:PORT"))?;
    let addr = std::net::ToSocketAddrs::to_socket_addrs(addr).map_err(|e| format!("{addr}: {e}"))?.next().ok_or_else(|| format!("{addr}: no address"))?;
    let (t, w) = match scheme {
        "udp" => (Transport::Udp, Wire::Ours(unievent_evt::EvtFormat::Evt21)),
        "tcp" => (Transport::Tcp, Wire::Ours(unievent_evt::EvtFormat::Evt21)),
        "aestream" => (Transport::Udp, Wire::AeStream),
        "ros2-dvs" => (Transport::Udp, Wire::Messages("ROS 2 dvs_msgs/msg/EventArray", ros2_dvs)),
        s => return Err(format!("{s}://: expected udp, tcp or aestream")),
    };
    NetSource::bind(Options::new(t, addr, w)).map_err(|e| format!("{dev}: {e}"))
}
