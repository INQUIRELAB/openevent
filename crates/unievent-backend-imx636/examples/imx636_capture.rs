use std::io::Write;
use std::time::Duration;
use unievent_backend::Backend;
use unievent_backend_imx636::capture::{read_mask, record, write_sidecar};
use unievent_backend_imx636::usb::UsbLink;
use unievent_backend_imx636::{Imx636, Options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let out = get("--out").ok_or("usage: imx636_capture --out FILE.raw [--secs N] [--serial S] [--queue TRANSFERS] [--mask FILE.csv|none]")?;
    let secs: f64 = get("--secs").map_or(Ok(10.0), |s| s.parse())?;
    let mut o = Options::default();
    if let Some(q) = get("--queue") {
        o.queue = q.parse()?;
    }
    if let Some(m) = get("--mask").filter(|m| m != "none") {
        o.mask = read_mask(&std::fs::read_to_string(&m)?)?;
    }
    let b = Imx636::open(UsbLink::find(get("--serial").as_deref())?, o)?;
    let versions: Vec<String> = b.contract().identity.versions.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mut w = std::io::BufWriter::new(std::fs::File::create(&out)?);
    let s = record(b, &mut w, Duration::from_secs_f64(secs))?;
    w.flush()?;
    write_sidecar(std::path::Path::new(&out), &s)?;
    print!("{}device={}
out={out}
", s.report(), versions.join(";"));
    std::process::exit(s.exit_code())
}
