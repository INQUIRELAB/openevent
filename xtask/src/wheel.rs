use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, PartialEq, Eq)]
pub struct Tags {
    pub name: String,
    pub version: String,
    pub python: Vec<String>,
    pub abi: Vec<String>,
    pub platform: Vec<String>,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Os {
    Linux,
    MacOs,
    Windows,
}

const LINUX_ARCH: &[&str] = &["x86_64", "aarch64", "i686", "armv7l", "ppc64le", "s390x"];
const MAC_ARCH: &[&str] = &["x86_64", "arm64", "universal2"];

fn digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn glibc_style(rest: &str, arches: &[&str]) -> Option<String> {
    let mut parts = rest.splitn(3, '_');
    let (major, minor, arch) = (parts.next()?, parts.next()?, parts.next()?);
    (digits(major) && digits(minor) && arches.contains(&arch)).then(|| arch.to_string())
}

pub fn platform(tag: &str) -> Result<(Os, String), String> {
    let bad = || format!("platform tag '{tag}' is not a valid wheel platform");
    if let Some(rest) = tag.strip_prefix("manylinux_").or_else(|| tag.strip_prefix("musllinux_")) {
        return glibc_style(rest, LINUX_ARCH).map(|a| (Os::Linux, a)).ok_or_else(bad);
    }
    for legacy in ["manylinux2014_", "manylinux2010_", "manylinux1_"] {
        if let Some(arch) = tag.strip_prefix(legacy) {
            return LINUX_ARCH.contains(&arch).then(|| (Os::Linux, arch.to_string())).ok_or_else(bad);
        }
    }
    if let Some(arch) = tag.strip_prefix("linux_") {
        return Err(format!("platform tag '{tag}' is a bare linux tag; PyPI accepts only manylinux or musllinux (arch {arch})"));
    }
    if let Some(rest) = tag.strip_prefix("macosx_") {
        return glibc_style(rest, MAC_ARCH).map(|a| (Os::MacOs, a)).ok_or_else(bad);
    }
    match tag {
        "win_amd64" => Ok((Os::Windows, "x86_64".into())),
        "win_arm64" => Ok((Os::Windows, "aarch64".into())),
        "win32" => Ok((Os::Windows, "i686".into())),
        _ => Err(bad()),
    }
}

pub fn parse_name(file: &str) -> Result<Tags, String> {
    let stem = file.strip_suffix(".whl").ok_or_else(|| format!("'{file}' does not end in .whl"))?;
    let parts: Vec<&str> = stem.split('-').collect();
    let (name, version, rest) = match parts.as_slice() {
        [n, v, py, abi, plat] => (n, v, [py, abi, plat]),
        [n, v, build, py, abi, plat] => {
            if !build.starts_with(|c: char| c.is_ascii_digit()) {
                return Err(format!("'{file}': build tag '{build}' must start with a digit"));
            }
            (n, v, [py, abi, plat])
        }
        _ => return Err(format!("'{file}' has {} dash-separated fields; a wheel name has 5 or 6", parts.len())),
    };
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.') {
        return Err(format!("'{file}': distribution name '{name}' is not normalized"));
    }
    let split = |s: &str| s.split('.').map(String::from).collect::<Vec<_>>();
    let tags = Tags { name: name.to_string(), version: version.to_string(), python: split(rest[0]), abi: split(rest[1]), platform: split(rest[2]) };
    for p in &tags.platform {
        platform(p)?;
    }
    Ok(tags)
}

pub fn target_matches(target: &str, os: Os, arch: &str) -> bool {
    let want = if target.contains("linux") {
        Os::Linux
    } else if target.contains("apple") {
        Os::MacOs
    } else if target.contains("windows") {
        Os::Windows
    } else {
        return false;
    };
    let tarch = target.split('-').next().unwrap_or("");
    let tarch = if tarch == "arm64" { "aarch64" } else { tarch };
    let arch_ok = arch == "universal2" || arch == tarch || (os == Os::MacOs && arch == "arm64" && tarch == "aarch64");
    want == os && arch_ok
}

fn field_values<'a>(text: &'a str, key: &str) -> Vec<&'a str> {
    let head = text.split("\n\n").next().unwrap_or("");
    head.lines().filter_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix(':'))).map(str::trim).collect()
}

fn normalize(name: &str) -> String {
    name.to_ascii_lowercase().replace(['-', '.'], "_")
}

pub fn check(path: &Path, target: Option<&str>) -> Result<String, Vec<String>> {
    let file = path.file_name().and_then(|f| f.to_str()).unwrap_or_default().to_string();
    let tags = parse_name(&file).map_err(|e| vec![e])?;
    let mut bad = Vec::new();
    let oses: BTreeSet<_> = tags.platform.iter().map(|p| platform(p).map(|(o, _)| o as u8).unwrap_or(9)).collect();
    if oses.len() != 1 {
        bad.push(format!("{file}: platform tags mix operating systems"));
    }
    let (os, arch) = platform(&tags.platform[0]).map_err(|e| vec![e])?;
    if let Some(t) = target {
        if !target_matches(t, os, &arch) {
            bad.push(format!("{file}: platform {} does not match target {t}", tags.platform[0]));
        }
    }
    if tags.abi != ["abi3"] || tags.python.len() != 1 || !tags.python[0].starts_with("cp3") {
        bad.push(format!("{file}: expected one cp3X python tag with abi3, found {}-{}", tags.python.join("."), tags.abi.join(".")));
    }
    let mut zip = match std::fs::File::open(path).map_err(|e| e.to_string()).and_then(|f| zip::ZipArchive::new(f).map_err(|e| e.to_string())) {
        Ok(z) => z,
        Err(e) => return Err(vec![format!("{file}: not a readable zip: {e}")]),
    };
    let names: Vec<String> = zip.file_names().map(String::from).collect();
    let mut read = |suffix: &str| -> Option<String> {
        let n = names.iter().find(|n| n.ends_with(suffix) && n.split('/').count() == 2)?.clone();
        let mut s = String::new();
        zip.by_name(&n).ok()?.read_to_string(&mut s).ok()?;
        Some(s.replace("\r\n", "\n"))
    };
    let (wheel, meta) = (read(".dist-info/WHEEL"), read(".dist-info/METADATA"));
    let Some(wheel) = wheel else { return Err(vec![format!("{file}: no .dist-info/WHEEL")]) };
    let Some(meta) = meta else { return Err(vec![format!("{file}: no .dist-info/METADATA")]) };
    let mut want = BTreeSet::new();
    for py in &tags.python {
        for abi in &tags.abi {
            for plat in &tags.platform {
                want.insert(format!("{py}-{abi}-{plat}"));
            }
        }
    }
    let have: BTreeSet<String> = field_values(&wheel, "Tag").into_iter().map(String::from).collect();
    if have != want {
        bad.push(format!("{file}: WHEEL tags {have:?} differ from the file name's {want:?}"));
    }
    if field_values(&wheel, "Root-Is-Purelib") != ["false"] {
        bad.push(format!("{file}: Root-Is-Purelib must be false for a compiled wheel"));
    }
    let mname = field_values(&meta, "Name").first().map(|s| normalize(s)).unwrap_or_default();
    if mname != normalize(&tags.name) {
        bad.push(format!("{file}: METADATA Name '{mname}' differs from the file name's '{}'", tags.name));
    }
    if field_values(&meta, "Version").first().copied() != Some(tags.version.as_str()) {
        bad.push(format!("{file}: METADATA Version differs from the file name's '{}'", tags.version));
    }
    let systems: Vec<&str> = field_values(&meta, "Classifier").into_iter().filter(|c| c.starts_with("Operating System ::")).collect();
    let family = match os {
        Os::Linux => "Operating System :: POSIX :: Linux",
        Os::MacOs => "Operating System :: MacOS",
        Os::Windows => "Operating System :: Microsoft :: Windows",
    };
    if !systems.is_empty() && !systems.iter().any(|c| *c == "Operating System :: OS Independent" || c.starts_with(family)) {
        bad.push(format!("{file}: METADATA classifiers {systems:?} do not include '{family}'"));
    }
    let ext = if os == Os::Windows { ".pyd" } else { ".so" };
    let natives: Vec<&String> = names.iter().filter(|n| n.ends_with(".so") || n.ends_with(".pyd") || n.ends_with(".dylib") || n.ends_with(".dll")).collect();
    if !natives.iter().any(|n| n.ends_with(ext)) {
        bad.push(format!("{file}: no {ext} extension module for a {os:?} wheel"));
    }
    if let Some(n) = natives.iter().find(|n| (os == Os::Windows) != (n.ends_with(".pyd") || n.ends_with(".dll"))) {
        bad.push(format!("{file}: {n} is the wrong binary kind for a {os:?} wheel"));
    }
    if bad.is_empty() {
        Ok(format!("{file}: tags {} match WHEEL and METADATA ({} files)", want.into_iter().collect::<Vec<_>>().join(","), names.len()))
    } else {
        Err(bad)
    }
}

pub fn build(ws: &Path, out: &Path, targets: &[String]) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let before: BTreeSet<PathBuf> = wheels(out)?.into_iter().collect();
    for t in targets {
        let mut c = Command::new(std::env::var("PYTHON").unwrap_or_else(|_| "python3".into()));
        c.args(["-m", "maturin", "build", "--release", "--locked", "--manifest-path"]).arg(ws.join("crates/unievent-py/Cargo.toml"));
        c.args(["--target", t, "--out"]).arg(out);
        let s = c.status().map_err(|e| format!("maturin: {e}"))?;
        if !s.success() {
            return Err(format!("maturin build for {t} failed ({s})"));
        }
    }
    Ok(wheels(out)?.into_iter().filter(|w| !before.contains(w)).collect())
}

fn wheels(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| e.to_string())?.filter_map(Result::ok).map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "whl")).collect();
    v.sort();
    Ok(v)
}

pub fn host_target() -> String {
    let out = Command::new("rustc").arg("-vV").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    out.lines().find_map(|l| l.strip_prefix("host: ")).unwrap_or("x86_64-unknown-linux-gnu").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make(dir: &Path, file: &str, tags: &[&str], classifiers: &[&str], native: &str) -> PathBuf {
        let p = dir.join(file);
        let mut z = zip::ZipWriter::new(std::fs::File::create(&p).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        let mut wheel = String::from("Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\n");
        for t in tags {
            wheel += &format!("Tag: {t}\n");
        }
        let mut meta = String::from("Metadata-Version: 2.4\nName: event-vision-sdk\nVersion: 1.0.0\n");
        for c in classifiers {
            meta += &format!("Classifier: {c}\n");
        }
        meta += "\nreadme body\nName: ignored\n";
        for (n, body) in [("event_vision_sdk-1.0.0.dist-info/WHEEL", wheel), ("event_vision_sdk-1.0.0.dist-info/METADATA", meta), (native, String::new())] {
            z.start_file(n, o).unwrap();
            z.write_all(body.as_bytes()).unwrap();
        }
        z.finish().unwrap();
        p
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("xtask_wheel_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    const OSES: &[&str] = &["Operating System :: POSIX :: Linux", "Operating System :: MacOS", "Operating System :: Microsoft :: Windows"];

    #[test]
    fn shipped_windows_name_with_commit_suffix_is_rejected() {
        let e = parse_name("event_vision_sdk-1.0.0-cp39-abi3-win_amd64_deadbee.whl").unwrap_err();
        assert!(e.contains("win_amd64_deadbee"), "{e}");
    }

    #[test]
    fn valid_names_parse_for_five_platforms() {
        for (plat, os, arch) in [
            ("manylinux_2_28_x86_64", Os::Linux, "x86_64"),
            ("manylinux_2_28_aarch64", Os::Linux, "aarch64"),
            ("macosx_11_0_arm64", Os::MacOs, "arm64"),
            ("macosx_10_12_x86_64", Os::MacOs, "x86_64"),
            ("win_amd64", Os::Windows, "x86_64"),
        ] {
            let t = parse_name(&format!("event_vision_sdk-1.0.0-cp39-abi3-{plat}.whl")).unwrap();
            assert_eq!(t.platform, vec![plat.to_string()]);
            assert_eq!(platform(plat).unwrap(), (os, arch.to_string()));
        }
        assert!(parse_name("event_vision_sdk-1.0.0-cp39-abi3-linux_x86_64.whl").is_err());
        assert!(parse_name("event_vision_sdk-1.0.0-x1-cp39-abi3-win_amd64.whl").is_err());
        assert!(parse_name("event_vision_sdk-1.0.0-1-cp39-abi3-win_amd64.whl").is_ok());
    }

    #[test]
    fn targets_match_platforms() {
        assert!(target_matches("x86_64-unknown-linux-gnu", Os::Linux, "x86_64"));
        assert!(target_matches("aarch64-apple-darwin", Os::MacOs, "arm64"));
        assert!(target_matches("x86_64-pc-windows-msvc", Os::Windows, "x86_64"));
        assert!(!target_matches("x86_64-pc-windows-msvc", Os::Linux, "x86_64"));
        assert!(!target_matches("aarch64-unknown-linux-gnu", Os::Linux, "x86_64"));
    }

    #[test]
    fn consistent_wheels_pass_and_each_defect_is_named() {
        let d = scratch("check");
        let good = make(&d, "event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_x86_64.whl", &["cp39-abi3-manylinux_2_28_x86_64"], OSES, "event_vision_sdk/_native.abi3.so");
        check(&good, Some("x86_64-unknown-linux-gnu")).unwrap();
        let win = make(&d, "event_vision_sdk-1.0.0-cp39-abi3-win_amd64.whl", &["cp39-abi3-win_amd64"], OSES, "event_vision_sdk/_native.pyd");
        check(&win, Some("x86_64-pc-windows-msvc")).unwrap();
        let linux_meta = make(&d, "event_vision_sdk-1.0.0-cp39-abi3-win_arm64.whl", &["cp39-abi3-win_arm64"], &["Operating System :: POSIX :: Linux"], "event_vision_sdk/_native.pyd");
        assert!(check(&linux_meta, None).unwrap_err().iter().any(|e| e.contains("Microsoft :: Windows")));
        let mismatch = make(&d, "event_vision_sdk-1.0.0-cp39-abi3-macosx_11_0_arm64.whl", &["cp39-abi3-manylinux_2_28_x86_64"], OSES, "event_vision_sdk/_native.abi3.so");
        assert!(check(&mismatch, None).unwrap_err().iter().any(|e| e.contains("WHEEL tags")));
        let wrong_bin = make(&d, "event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_aarch64.whl", &["cp39-abi3-manylinux_2_28_aarch64"], OSES, "event_vision_sdk/_native.pyd");
        assert!(check(&wrong_bin, Some("aarch64-unknown-linux-gnu")).unwrap_err().iter().any(|e| e.contains(".so extension")));
        assert!(check(&good, Some("x86_64-pc-windows-msvc")).unwrap_err().iter().any(|e| e.contains("does not match target")));
        let renamed = d.join("event_vision_sdk-1.0.0-cp39-abi3-win_amd64_deadbee.whl");
        std::fs::copy(&win, &renamed).unwrap();
        assert!(check(&renamed, None).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn pyproject_lists_every_shipped_os() {
        let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/unievent-py/pyproject.toml")).unwrap();
        for os in OSES {
            assert!(text.contains(&format!("\"{os}\"")), "pyproject.toml misses {os}");
        }
    }
}
