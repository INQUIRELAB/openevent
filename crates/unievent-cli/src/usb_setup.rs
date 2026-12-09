pub use unievent_usb_host::wants;

pub fn run(args: &[String]) -> super::R {
    match unievent_usb_host::main_status(args) {
        0 => Ok(()),
        code => super::reported_status(code),
    }
}
