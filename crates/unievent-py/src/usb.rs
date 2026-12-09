use pyo3::prelude::*;
use unievent_usb_host::preflight::{open_ready, Helper, RealHost};

const HELPER: &str = "import sys;sys.path[:0]=[sys.argv[1]];from event_vision_sdk import _native as u;sys.exit(u._usb_helper(sys.argv[2:]))";

#[pyfunction]
pub fn _usb_helper(args: Vec<String>) -> i32 {
    unievent_usb_host::main_status(&args)
}

/// Make the host ready to open an IMX636 USB camera: runs the one-time driver or permission step when the camera is plugged in
/// and returns "ready"; `relaunch=True` may restart this process.
#[pyfunction]
#[pyo3(signature = (relaunch = false))]
pub fn usb_preflight(py: Python<'_>, relaunch: bool) -> PyResult<String> {
    let sys = py.import("sys")?;
    let exe: String = sys.getattr("executable")?.extract()?;
    let file: String = py.import("event_vision_sdk")?.getattr("__file__")?.extract()?;
    let root = std::path::Path::new(&file).parent().and_then(std::path::Path::parent).map(|p| p.display().to_string()).unwrap_or_default();
    let argv: Vec<String> = std::iter::once(exe.clone()).chain(sys.getattr("argv")?.extract::<Vec<String>>()?).collect();
    let mut host = RealHost { helper: Helper { program: exe.into(), prefix: vec!["-c".into(), HELPER.into(), root] }, relaunch_argv: relaunch.then_some(argv) };
    py.detach(|| open_ready(&mut host, || unievent_backend_imx636::usb::UsbLink::find(None).map(drop)))
        .map(|()| "ready".to_string())
        .map_err(|e| std::io::Error::from(e).into())
}
