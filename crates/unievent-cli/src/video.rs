use std::path::Path;
use unievent_backend_video as video;

use crate::usage_error;

fn source_options(spec: &str, sim: Option<&str>) -> Result<(std::path::PathBuf, video::Options), Box<dyn std::error::Error>> {
    let (path, mut o) = video::parse_source(spec).map_err(usage_error)?;
    if let Some(list) = sim {
        o.apply(list).map_err(usage_error)?;
    }
    Ok((path, o))
}

pub fn capture(args: &[String]) -> super::R {
    let (mut source, mut out, mut sim, mut secs, mut credits) = (None::<&str>, None::<&str>, None::<&str>, None::<f64>, 1024usize);
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = args.get(i + 1).map(String::as_str).filter(|v| !v.is_empty() && !v.starts_with("--")).ok_or_else(|| usage_error(format!("{flag} needs a value")))?;
        match flag {
            "--source" => source = Some(value),
            "--out" => out = Some(value),
            "--sim" => sim = Some(value),
            "--secs" => secs = Some(value.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0).ok_or_else(|| usage_error("--secs needs a finite positive number"))?),
            "--credits" => credits = value.parse::<usize>().ok().filter(|v| *v > 0).ok_or_else(|| usage_error("--credits needs a positive integer"))?,
            o => return Err(usage_error(format!("unknown option {o} for capture --source (known: --source --out --sim --secs --credits)"))),
        }
        i += 2;
    }
    let source = source.ok_or_else(|| usage_error("capture --source needs video:<file or image folder>"))?;
    if video::strip(source).is_none() {
        return Err(usage_error(format!("--source {source}: sources are video:<file or image folder>[?key=value,...]; the camera is the default without --source")));
    }
    let out = out.ok_or_else(|| usage_error("capture --source needs --out FILE"))?;
    let (path, o) = source_options(source, sim)?;
    let c = video::capture::capture(&path, o, Some(Path::new(out)), secs, credits)?;
    let report = c.report();
    print!("{report}");
    if !c.published {
        return Err(format!("the capture is not clean; {out} and {out}.ledger.txt were not written").into());
    }
    std::fs::write(format!("{out}.ledger.txt"), &report).map_err(|e| format!("writing {out}.ledger.txt: {e}"))?;
    Ok(())
}

pub fn convert(input: &str, out: &str, to: Option<&str>, sim: Option<&str>) -> super::R {
    let (path, o) = source_options(input, sim)?;
    video::capture::refuse_input_as_output(&path, Path::new(out))?;
    let direct = to == Some("evt21") || (to.is_none() && Path::new(out).extension().is_some_and(|e| e.eq_ignore_ascii_case("raw")));
    let target = if direct { out.to_string() } else { video::capture::create_temporary(Path::new(out), "sim.raw")?.0.display().to_string() };
    let c = match video::capture::capture(&path, o, Some(Path::new(&target)), None, 1024) {
        Ok(c) => c,
        Err(e) => {
            if !direct {
                let _ = std::fs::remove_file(&target);
            }
            return Err(e.into());
        }
    };
    println!("simulated events={} on={} off={} geometry={}x{} ledger={} {}", c.events, c.on, c.off, c.width, c.height, c.ledger.to_json(), c.simulator);
    if !c.clean {
        if !direct {
            let _ = std::fs::remove_file(&target);
        }
        return Err(format!("the simulation did not end clean; {out} was not written: {}", c.report().replace('\n', " ")).into());
    }
    if direct {
        return Ok(());
    }
    let r = crate::convert(&target, out, to, &crate::Request::default(), false);
    std::fs::remove_file(&target).map_err(|e| format!("removing {target}: {e}"))?;
    r
}
