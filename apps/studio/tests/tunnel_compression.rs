//! A loopback URL can be an SSH tunnel across a slow link.
#[test]
fn loopback_tunnels_negotiate_compact_display_planes() {
    let script = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/tunnel_compression.js");
    let result = std::process::Command::new("node").arg(script).output().expect("Node is required");
    assert!(result.status.success(), "TUNNEL_COMPRESSION_REQUIRED:\n{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
}
