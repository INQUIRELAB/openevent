use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const FILES: [(&str, &str, bool); 4] = [
    ("hand_wave2", "crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw", false),
    ("sparklers", "data/sparklers.raw", true),
    ("jets", "data/200_jets_at_200hz.raw", true),
    ("sparklers_dat", "out_extra/dat/sparklers_cd.dat", true),
];
const BASELINES: &str = "xtask/perf/baselines.toml";
const ROUNDS: usize = 15;
const REFRESH_ROUNDS: usize = 9;
const THREADS: usize = 4;
const FLOOR: f64 = 0.9;
const RUN_SECS: u64 = 600;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Baselines {
    commit: String,
    tree: String,
    cpu: String,
    python: String,
    numpy: String,
    cells: Vec<Cell>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    file: String,
    path: String,
    #[allow(dead_code)]
    ratio: f64,
}

type Rounds = BTreeMap<(String, String), Vec<(f64, u64)>>;

pub(crate) enum Speed {
    Judged(String),
    NotRun(String),
}

pub(crate) fn check(ws: &Path, root: Option<&Path>, refresh: Option<&str>, trees: Trees) -> Result<Speed, String> {
    if let Some(commit) = refresh {
        head_is(ws, commit)?;
    }
    let cpu = cpu_model()?;
    let base: Option<Baselines> = match std::fs::read_to_string(ws.join(BASELINES)) {
        Ok(s) => Some(toml::from_str(&s).map_err(|e| format!("{BASELINES}: {e}"))?),
        Err(_) if refresh.is_some() => None,
        Err(e) => return Err(format!("{BASELINES}: {e}")),
    };
    if refresh.is_none() {
        let b = base.as_ref().expect("baselines are read unless refreshing");
        return match trees.base {
            Some(other) => paired(ws, trees.head.unwrap_or(ws), other, root, b),
            None => Ok(Speed::NotRun(format!("speed times the tree against a tree of {} in the same run; none was given (--perf-base <dir>). The stored ratios ({}, Python {}) are only refreshed", b.commit, b.cpu, b.python))),
        };
    }
    let numpy = base.as_ref().map_or("2.2.6".to_string(), |b| b.numpy.clone());
    let files: Vec<(&str, PathBuf)> = FILES.iter().filter_map(|&(n, f, ext)| match (ext, root) {
        (false, _) => Some((n, ws.join(f))),
        (true, Some(r)) => Some((n, r.join(f))),
        (true, None) => None,
    }).collect();
    if let Some((n, f)) = files.iter().find(|(_, f)| !f.is_file()) {
        return Err(format!("{n}: {} is missing", f.display()));
    }
    let logs = ws.join("target/gate-tests");
    std::fs::create_dir_all(&logs).map_err(|e| e.to_string())?;
    let target = super::target_dir(ws);
    let built = Instant::now();
    super::checked_command(super::cargo(ws, &["build", "--release", "-p", "unievent-perf"]), &logs.join("perf-build.log"))?;
    let python = release_wheel(ws, &target, &logs, &numpy)?;
    let (pyv, npv) = versions(&python)?;
    let built = built.elapsed().as_secs();
    let measured = Instant::now();
    let args: Vec<String> = files.iter().map(|(n, f)| format!("{n}={}", f.display())).collect();
    let mut rounds = Rounds::new();
    for r in 0..if refresh.is_some() { REFRESH_ROUNDS } else { ROUNDS } {
        let mut native = Command::new(target.join("release/unievent-perf"));
        native.args(["--rounds", "1", "--threads", &THREADS.to_string()]).args(&args).current_dir(&target);
        let mut py = Command::new(&python);
        py.arg(ws.join("xtask/perf/py_perf.py")).args(["--rounds", "1"]).args(&args).current_dir(&target)
            .env_remove("PYTHONPATH").env_remove("PYTHONHOME").env("OPENBLAS_NUM_THREADS", "1");
        for (c, log) in [(native, format!("perf-native-{r}.log")), (py, format!("perf-python-{r}.log"))] {
            for (k, mut v) in measure(c, &logs.join(log))? {
                rounds.entry(k).or_default().append(&mut v);
            }
        }
    }
    let measured = measured.elapsed().as_secs();
    same_counts(&files, &rounds)?;
    let n = rounds.values().next().map_or(0, Vec::len);
    let timing = format!("built in {built} s, measured in {measured} s, {n} rounds in separate processes, {} of {} files ({})", files.len(), FILES.len(),
        if root.is_some() { "data root given" } else { "no --data-root: committed file only" });
    let commit = refresh.expect("only a refresh reaches the stored ratios");
    let tree = Command::new("git").args(["rev-parse", "HEAD^{tree}"]).current_dir(ws).output().map_err(|e| format!("--refresh: git rev-parse: {e}"))?;
    let tree = String::from_utf8_lossy(&tree.stdout).trim().to_string();
    let mut out = format!("commit = \"{commit}\"\ntree = \"{tree}\"\ncpu = \"{cpu}\"\npython = \"{pyv}\"\nnumpy = \"{npv}\"\ncells = [\n");
    for ((f, p), r) in &rounds {
        out.push_str(&format!("    {{ file = \"{f}\", path = \"{p}\", ratio = {:.4} }},\n", median(r.iter().map(|x| x.0).collect())));
    }
    out.push_str("]\n");
    std::fs::write(ws.join(BASELINES), out).map_err(|e| format!("{BASELINES}: {e}"))?;
    Ok(Speed::Judged(format!("refreshed {BASELINES} from {commit}: {} cells; {timing}", rounds.len())))
}

/// The trees the speed step times: `head` (default: the workspace) against `base`, a tree of the baselines' commit
/// with the perf drivers.
#[derive(Clone, Copy, Default)]
pub(crate) struct Trees<'a> {
    pub head: Option<&'a Path>,
    pub base: Option<&'a Path>,
}

fn same_counts(files: &[(&str, PathBuf)], rounds: &Rounds) -> Result<(), String> {
    for (n, _) in files {
        let counts: BTreeSet<(u64, &str)> = rounds.iter().filter(|((f, _), _)| f == n).flat_map(|((_, p), r)| r.iter().map(move |&(_, c)| (c, p.as_str()))).collect();
        let distinct: BTreeSet<u64> = counts.iter().map(|c| c.0).collect();
        if distinct.len() != 1 { return Err(format!("{n}: the paths deliver different event counts: {counts:?}")); }
    }
    Ok(())
}

/// One tree's built drivers.
struct Built {
    native: PathBuf,
    python: PathBuf,
    script: PathBuf,
}

fn build(tree: &Path, logs: &Path, numpy: &str) -> Result<Built, String> {
    std::fs::create_dir_all(logs).map_err(|e| e.to_string())?;
    let target = tree.join("target");
    let mut c = super::cargo(tree, &["build", "--release", "-p", "unievent-perf"]);
    c.env("CARGO_TARGET_DIR", &target);
    super::checked_command(c, &logs.join("perf-build.log"))?;
    let python = release_wheel(tree, &target, logs, numpy)?;
    Ok(Built { native: target.join("release/unievent-perf"), python, script: tree.join("xtask/perf/py_perf.py") })
}

/// Every path of `head` and of `base` timed in the same run, on the CPUs of one L3 cache, the two trees
/// alternating which goes first in each round; each path is judged by the median over rounds of base time over
/// head time.
fn paired(ws: &Path, head: &Path, base: &Path, root: Option<&Path>, b: &Baselines) -> Result<Speed, String> {
    let files: Vec<(&str, PathBuf)> = FILES.iter().filter_map(|&(n, f, ext)| match (ext, root) {
        (false, _) => Some((n, ws.join(f))),
        (true, Some(r)) => Some((n, r.join(f))),
        (true, None) => None,
    }).collect();
    if let Some((n, f)) = files.iter().find(|(_, f)| !f.is_file()) {
        return Err(format!("{n}: {} is missing", f.display()));
    }
    if !base.join("xtask/perf/py_perf.py").is_file() || !base.join("crates/unievent-perf/Cargo.toml").is_file() {
        return Err(format!("--perf-base {}: not a tree with the perf drivers", base.display()));
    }
    let id = verify_base(head, base, b)?;
    let cpus = one_l3()?;
    let list = cpus.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
    let logs = ws.join("target/gate-tests");
    let built = Instant::now();
    let trees = [build(head, &logs.join("perf-head"), &b.numpy)?, build(base, &logs.join("perf-base"), &b.numpy)?];
    let built = built.elapsed().as_secs();
    let measured = Instant::now();
    let args: Vec<String> = files.iter().map(|(n, f)| format!("{n}={}", f.display())).collect();
    let mut rounds: [Rounds; 2] = Default::default();
    let mut cache = Vec::new();
    for r in 0..ROUNDS {
        cache.push(format!("page cache before round {r}: {}", cache_state(&files)));
        for kind in ["native", "python"] {
            for i in [r % 2, 1 - r % 2] {
                let t = &trees[i];
                let mut c = Command::new("taskset");
                c.args(["-c", &list]).current_dir(logs.as_path());
                if kind == "native" {
                    c.arg(&t.native).args(["--rounds", "1", "--threads", &THREADS.to_string()]);
                } else {
                    c.arg(&t.python).arg(&t.script).args(["--rounds", "1"]).env_remove("PYTHONPATH").env_remove("PYTHONHOME").env("OPENBLAS_NUM_THREADS", "1");
                }
                c.args(&args);
                for (k, mut v) in measure_times(c, &logs.join(format!("perf-{}-{kind}-{r}.log", ["head", "base"][i])))? {
                    rounds[i].entry(k).or_default().append(&mut v);
                }
            }
        }
    }
    let measured = measured.elapsed().as_secs();
    for t in &rounds {
        same_counts(&files, t)?;
    }
    let timing = format!("base tree {id} verified; built in {built} s, measured in {measured} s, {ROUNDS} rounds of both trees interleaved in separate processes on CPUs {list} (one L3), {} of {} files ({})",
        files.len(), FILES.len(), if root.is_some() { "data root given" } else { "no --data-root: committed file only" });
    let with_cache = |d: String| format!("{d}
{}", cache.join("
"));
    judge_paired(b, &rounds[0], &rounds[1], root.is_some(), &timing).map(with_cache).map_err(with_cache).map(Speed::Judged)
}

fn verify_base(head: &Path, base: &Path, b: &Baselines) -> Result<String, String> {
    let canon = |p: &Path| p.canonicalize().map_err(|e| format!("{}: {e}", p.display()));
    if canon(head)? == canon(base)? {
        return Err(format!("--perf-base {}: the candidate tree cannot be its own base", base.display()));
    }
    if b.tree.is_empty() {
        return Err(format!("{BASELINES} names no source tree for {}, so --perf-base cannot be verified", b.commit));
    }
    let id = tree_id(base)?;
    if id != b.tree {
        return Err(format!("--perf-base {}: its source tree is {id}, not {} of {}", base.display(), b.tree, b.commit));
    }
    Ok(id)
}

fn tree_id(dir: &Path) -> Result<String, String> {
    let index = std::env::temp_dir().join(format!("xtask-tree-id-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos())));
    let git = |args: &[&str]| {
        let out = Command::new("git").args(["-c", "core.autocrlf=false", "-c", "core.safecrlf=false"]).args(args).env("GIT_DIR", &index).env("GIT_WORK_TREE", dir).current_dir(dir).output()
            .map_err(|e| format!("git {}: {e}", args.join(" ")))?;
        if !out.status.success() { return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim())); }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let id = git(&["init", "-q"]).and_then(|_| git(&["add", "-A", "-f", "--", ".", ":(exclude)target"])).and_then(|_| git(&["write-tree"]));
    let _ = std::fs::remove_dir_all(&index);
    id.map_err(|e| format!("{}: source tree id: {e}", dir.display()))
}

fn cache_state(files: &[(&str, PathBuf)]) -> String {
    let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mib = |k: &str| info.lines().find_map(|l| l.strip_prefix(k)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map_or("unknown".to_string(), |v| (v / 1024).to_string());
    let mut s = format!("Cached {} MiB, Buffers {} MiB, MemFree {} MiB", mib("Cached:"), mib("Buffers:"), mib("MemFree:"));
    for (n, f) in files {
        let out = Command::new("fincore").args(["--bytes", "--noheadings", "--output", "RES,SIZE"]).arg(f).output().ok().filter(|o| o.status.success());
        let cols: Vec<String> = out.map(|o| String::from_utf8_lossy(&o.stdout).split_whitespace().map(str::to_string).collect()).unwrap_or_default();
        s.push_str(&match cols.as_slice() {
            [res, size] => format!("; {n} {res} of {size} bytes resident"),
            _ => format!("; {n} residency unknown (fincore gave no reading)"),
        });
    }
    s
}

fn judge_paired(b: &Baselines, head: &Rounds, base: &Rounds, full: bool, timing: &str) -> Result<String, String> {
    let mut lines = Vec::new();
    let (mut failed, mut seen) = (0, 0);
    for c in &b.cells {
        let key = (c.file.clone(), c.path.clone());
        let (Some(h), Some(o)) = (head.get(&key), base.get(&key)) else {
            let external = FILES.iter().any(|&(n, _, ext)| n == c.file && ext);
            if external && !full && !head.contains_key(&key) { continue; }
            failed += 1;
            lines.push(format!("{} {}: not measured on both trees", c.file, c.path));
            continue;
        };
        if h.len() != o.len() || h.is_empty() {
            failed += 1;
            lines.push(format!("{} {}: {} rounds against {}", c.file, c.path, h.len(), o.len()));
            continue;
        }
        if let Some(r) = h.iter().zip(o).position(|(h, o)| h.1 != o.1) {
            failed += 1;
            lines.push(format!("{} {}: round {r} delivered {} events on the tree and {} on the base", c.file, c.path, h[r].1, o[r].1));
            continue;
        }
        seen += 1;
        let s: Vec<f64> = h.iter().zip(o).map(|(h, o)| o.0 / h.0).collect();
        let (lo, hi) = s.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let under = s.iter().filter(|&&x| x < FLOOR).count();
        let m = median(s.clone());
        let verdict = if m < FLOOR || 2 * under > s.len() { failed += 1; "SLOW" } else if under > 0 { "dips" } else { "ok" };
        let per = s.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ");
        lines.push(format!("{} {}: {m:.3}x of {} paired (rounds {lo:.2} to {hi:.2}) {verdict} [{per}]", c.file, c.path, b.commit));
    }
    for k in head.keys().filter(|k| !b.cells.iter().any(|c| c.file == k.0 && c.path == k.1)) {
        failed += 1;
        lines.push(format!("{} {}: no baseline", k.0, k.1));
    }
    let head = format!("{failed} of {seen} paths under {FLOOR}x of {} in the paired median or in most rounds; {timing}", b.commit);
    let detail = std::iter::once(head).chain(lines).collect::<Vec<_>>().join("\n");
    if failed == 0 { Ok(detail) } else { Err(detail) }
}

/// The CPUs this process may use that share one L3 cache: the group holding the most of them.
fn one_l3() -> Result<Vec<usize>, String> {
    let status = std::fs::read_to_string("/proc/self/status").map_err(|e| format!("/proc/self/status: {e}"))?;
    let allowed = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).ok_or("/proc/self/status names no Cpus_allowed_list")?;
    let allowed = cpu_list(allowed.trim())?;
    let mut groups = Vec::new();
    for &c in &allowed {
        let dir = format!("/sys/devices/system/cpu/cpu{c}/cache");
        let shared = (0..8).find_map(|i| {
            let level = std::fs::read_to_string(format!("{dir}/index{i}/level")).ok()?;
            (level.trim() == "3").then(|| std::fs::read_to_string(format!("{dir}/index{i}/shared_cpu_list")).ok()).flatten()
        }).ok_or_else(|| format!("{dir}: no L3 cache listed"))?;
        groups.push(cpu_list(shared.trim())?);
    }
    Ok(l3_group(&allowed, &groups))
}

fn l3_group(allowed: &[usize], groups: &[Vec<usize>]) -> Vec<usize> {
    let mut best: Vec<usize> = Vec::new();
    for g in groups {
        let mine: Vec<usize> = allowed.iter().copied().filter(|c| g.contains(c)).collect();
        if mine.len() > best.len() {
            best = mine;
        }
    }
    best
}

fn cpu_list(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',').filter(|p| !p.is_empty()) {
        let n = |x: &str| x.trim().parse::<usize>().map_err(|e| format!("cpu list {s}: {e}"));
        match part.split_once('-') {
            Some((a, b)) => out.extend(n(a)?..=n(b)?),
            None => out.push(n(part)?),
        }
    }
    Ok(out)
}

/// The path's own time per call, in seconds, and its event count, per (file, path).
fn measure_times(c: Command, log: &Path) -> Result<Rounds, String> {
    let (code, out) = super::run_with_deadline(c, log, Duration::from_secs(RUN_SECS))?;
    if code != Some(0) { return Err(format!("perf driver failed ({code:?}); {}", log.display())); }
    let mut rounds = Rounds::new();
    for line in out.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let [file, path, _, _, t, n] = f.as_slice() else { return Err(format!("{}: unexpected line {line}", log.display())) };
        let t = t.parse::<f64>().map_err(|e| format!("{}: {line}: {e}", log.display()))?;
        let n = n.parse::<u64>().map_err(|e| format!("{}: {line}: {e}", log.display()))?;
        rounds.entry((file.to_string(), path.to_string())).or_default().push((t, n));
    }
    Ok(rounds)
}

fn head_is(ws: &Path, commit: &str) -> Result<(), String> {
    let out = Command::new("git").args(["rev-parse", "--verify", "HEAD"]).current_dir(ws).output().map_err(|e| format!("--refresh: git rev-parse HEAD: {e}"))?;
    let head = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !out.status.success() || head.is_empty() {
        return Err(format!("--refresh {commit}: the tree is not a git checkout, so its commit cannot be confirmed"));
    }
    if commit.len() < 7 || !head.starts_with(&commit.to_ascii_lowercase()) {
        return Err(format!("--refresh {commit}: HEAD is {head}; baselines are recorded only from the commit the tree is"));
    }
    Ok(())
}

fn measure(c: Command, log: &Path) -> Result<Rounds, String> {
    let (code, out) = super::run_with_deadline(c, log, Duration::from_secs(RUN_SECS))?;
    if code != Some(0) { return Err(format!("perf driver failed ({code:?}); {}", log.display())); }
    let mut rounds = Rounds::new();
    for line in out.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let [file, path, _, r, t, n] = f.as_slice() else { return Err(format!("{}: unexpected line {line}", log.display())) };
        let num = |s: &str| s.parse::<f64>().map_err(|e| format!("{}: {line}: {e}", log.display()));
        let n = n.parse::<u64>().map_err(|e| format!("{}: {line}: {e}", log.display()))?;
        rounds.entry((file.to_string(), path.to_string())).or_default().push((num(r)? / num(t)?, n));
    }
    Ok(rounds)
}

fn release_wheel(ws: &Path, target: &Path, logs: &Path, numpy: &str) -> Result<PathBuf, String> {
    let venv = target.join("perf-python");
    let mut create = Command::new("python3");
    create.args(["-m", "venv"]).arg(&venv).current_dir(ws);
    super::checked_command(create, &logs.join("perf-venv.log"))?;
    let python = venv.join("bin/python");
    let mut tools = Command::new(&python);
    tools.args(["-m", "pip", "install", "maturin>=1.9,<2", &format!("numpy=={numpy}")]);
    super::checked_command(tools, &logs.join("perf-tools.log"))?;
    let out = target.join("perf-wheel");
    let _ = std::fs::remove_dir_all(&out);
    let mut build = Command::new(&python);
    build.args(["-m", "maturin", "build", "--release", "--manifest-path"]).arg(ws.join("crates/unievent-py/Cargo.toml"))
        .arg("--interpreter").arg(&python).arg("--out").arg(&out).current_dir(ws);
    super::checked_command(build, &logs.join("perf-wheel.log"))?;
    let wheels: Vec<PathBuf> = std::fs::read_dir(&out).map_err(|e| e.to_string())?.filter_map(Result::ok).map(|f| f.path())
        .filter(|p| p.extension().is_some_and(|e| e == "whl")).collect();
    let [wheel] = wheels.as_slice() else { return Err(format!("expected one release wheel, found {}", wheels.len())) };
    let mut install = Command::new(&python);
    install.args(["-m", "pip", "install", "--force-reinstall", "--no-deps"]).arg(wheel);
    super::checked_command(install, &logs.join("perf-install.log"))?;
    Ok(python)
}

fn versions(python: &Path) -> Result<(String, String), String> {
    let out = Command::new(python).args(["-c", "import platform, numpy; print(platform.python_version(), numpy.__version__)"]).output().map_err(|e| e.to_string())?;
    let s = String::from_utf8_lossy(&out.stdout);
    let mut it = s.split_whitespace();
    match (it.next(), it.next()) {
        (Some(p), Some(n)) => Ok((p.to_string(), n.to_string())),
        _ => Err(format!("python and numpy versions: {s}")),
    }
}

fn cpu_model() -> Result<String, String> {
    let s = std::fs::read_to_string("/proc/cpuinfo").map_err(|e| format!("/proc/cpuinfo: {e}"))?;
    s.lines().find_map(|l| l.strip_prefix("model name").and_then(|r| r.split_once(':')).map(|(_, m)| m.trim().to_string()))
        .ok_or_else(|| "/proc/cpuinfo names no model".to_string())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn judged(rounds: &[f64]) -> Result<String, String> {
        let b = Baselines { commit: "0123456".into(), tree: String::new(), cpu: String::new(), python: String::new(), numpy: String::new(), cells: vec![Cell { file: "hand_wave2".into(), path: "native_whole".into(), ratio: 1.0 }] };
        let key = ("hand_wave2".to_string(), "native_whole".to_string());
        let head: Rounds = [(key.clone(), rounds.iter().map(|&x| (1.0 / x, 1)).collect())].into();
        let base: Rounds = [(key, rounds.iter().map(|_| (1.0, 1)).collect())].into();
        judge_paired(&b, &head, &base, true, "")
    }

    #[test]
    fn a_median_under_the_floor_fails_even_when_one_round_reaches_it() {
        assert!(judged(&[0.6, 0.62, 0.64, 0.66, 1.29]).is_err(), "SPEED_MEDIAN_UNDER_FLOOR_MUST_FAIL");
        assert!(judged(&[0.85, 0.89, 0.95, 1.0, 1.1]).is_ok());
    }

    #[test]
    fn most_rounds_under_the_floor_fail() {
        assert!(judged(&[0.5, 0.6, 0.7, 1.5, 1.6]).is_err(), "SPEED_MOST_ROUNDS_UNDER_FLOOR_MUST_FAIL");
        assert!(judged(&[0.5, 0.6, 1.5, 1.6]).is_ok());
    }

    #[test]
    fn a_path_is_judged_by_base_time_over_head_time_round_by_round() {
        let b = Baselines { commit: "0123456".into(), tree: String::new(), cpu: String::new(), python: String::new(), numpy: String::new(), cells: vec![Cell { file: "jets".into(), path: "native_whole".into(), ratio: 3.0 }] };
        let key = ("jets".to_string(), "native_whole".to_string());
        let base: Rounds = [(key.clone(), vec![(1.0, 7), (2.0, 7), (1.0, 7)])].into();
        let slower: Rounds = [(key.clone(), vec![(1.15, 7), (2.3, 7), (1.15, 7)])].into();
        let drifted: Rounds = [(key.clone(), vec![(1.0, 7), (2.05, 7), (1.02, 7)])].into();
        assert!(judge_paired(&b, &slower, &base, true, "").is_err(), "SPEED_PAIRED_HEAD_15_PERCENT_SLOWER_MUST_FAIL");
        assert!(judge_paired(&b, &drifted, &base, true, "").is_ok(), "the stored ratio plays no part in the paired rule");
        assert!(judge_paired(&b, &base, &Rounds::new(), true, "").is_err(), "SPEED_PATH_MISSING_ON_BASE_MUST_FAIL");
    }

    #[test]
    fn paired_rounds_with_different_event_counts_fail() {
        let b = Baselines { commit: "0123456".into(), tree: String::new(), cpu: String::new(), python: String::new(), numpy: String::new(), cells: vec![Cell { file: "jets".into(), path: "native_whole".into(), ratio: 1.0 }] };
        let key = ("jets".to_string(), "native_whole".to_string());
        let base: Rounds = [(key.clone(), vec![(1.0, 7), (1.0, 7), (1.0, 7)])].into();
        let other: Rounds = [(key.clone(), vec![(1.0, 7), (1.0, 8), (1.0, 7)])].into();
        assert!(judge_paired(&b, &base, &base, true, "").is_ok());
        let r = judge_paired(&b, &other, &base, true, "");
        assert!(r.as_ref().is_err_and(|e| e.contains("round 1")), "SPEED_PAIRED_COUNTS_MUST_MATCH: {r:?}");
    }

    #[test]
    fn the_base_must_be_the_tree_the_baselines_name() {
        let root = std::env::temp_dir().join(format!("xtask-perf-base-{}", std::process::id()));
        let (base, head) = (root.join("base"), root.join("head"));
        for (d, text) in [(&base, "base"), (&head, "head")] {
            std::fs::create_dir_all(d.join("target")).unwrap();
            std::fs::write(d.join("src.txt"), text).unwrap();
            std::fs::write(d.join("target/build.bin"), "built").unwrap();
        }
        let id = tree_id(&base).unwrap();
        let named = |tree: &str| Baselines { commit: "0123456".into(), tree: tree.into(), cpu: String::new(), python: String::new(), numpy: String::new(), cells: vec![] };
        assert!(verify_base(&head, &base, &named(&id)).is_ok(), "the named tree must be accepted");
        std::fs::write(base.join("target/build.bin"), "rebuilt").unwrap();
        assert!(verify_base(&head, &base, &named(&id)).is_ok(), "build output must not change the tree id");
        assert!(verify_base(&base, &base, &named(&id)).is_err(), "SPEED_CANDIDATE_CANNOT_BE_ITS_OWN_BASE");
        assert!(verify_base(&base, &head, &named(&id)).is_err(), "SPEED_BASE_MUST_BE_THE_NAMED_TREE");
        assert!(verify_base(&head, &base, &named("")).is_err(), "SPEED_BASELINES_MUST_NAME_A_TREE");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    #[cfg_attr(not(target_os = "linux"), ignore = "page cache state comes from /proc/meminfo and fincore, which exist on Linux only")]
    fn page_cache_state_is_read_before_a_round() {
        let f = std::env::temp_dir().join(format!("xtask-perf-cache-{}", std::process::id()));
        std::fs::write(&f, vec![7u8; 4096]).unwrap();
        let s = cache_state(&[("probe", f.clone())]);
        std::fs::remove_file(&f).unwrap();
        assert!(s.contains("Cached ") && s.contains("MemFree ") && !s.contains("unknown MiB"), "SPEED_PAGE_CACHE_STATE_RECORDED: {s}");
        assert!(s.contains("probe ") && (s.contains("bytes resident") || s.contains("residency unknown")), "SPEED_FILE_RESIDENCY_RECORDED: {s}");
    }

    #[test]
    fn the_cpus_are_the_allowed_ones_of_one_l3() {
        let groups = [vec![32, 33, 34, 35, 36, 37, 38, 39], vec![40, 41, 42, 43, 44, 45, 46, 47], vec![48, 49, 50, 51, 52, 53, 54, 55]];
        let allowed = cpu_list("36-51").unwrap();
        let per: Vec<Vec<usize>> = allowed.iter().map(|&c| groups.iter().find(|g| g.contains(&c)).unwrap().clone()).collect();
        assert_eq!(l3_group(&allowed, &per), (40..=47).collect::<Vec<_>>(), "SPEED_MUST_RUN_INSIDE_ONE_L3");
        assert_eq!(cpu_list("1,3-4").unwrap(), vec![1, 3, 4]);
    }

    #[test]
    fn refresh_refuses_a_commit_that_is_not_head() {
        let ws = std::env::temp_dir().join(format!("xtask-refresh-head-{}", std::process::id()));
        std::fs::create_dir_all(&ws).unwrap();
        let git = |args: &[&str]| Command::new("git").args(["-c", "user.name=t", "-c", "user.email=t@t"]).args(args).current_dir(&ws).output().unwrap();
        assert!(head_is(&ws, "0123456").is_err(), "a tree that is not a checkout must be refused");
        git(&["init", "-q"]);
        git(&["commit", "-q", "--allow-empty", "-m", "head"]);
        let head = String::from_utf8(git(&["rev-parse", "HEAD"]).stdout).unwrap();
        assert!(head_is(&ws, &head[..7]).is_ok(), "the tree's own commit must be accepted");
        assert!(head_is(&ws, "0123456").is_err(), "REFRESH_MUST_NAME_HEAD");
        assert!(head_is(&ws, &head[..3]).is_err(), "a 3-character prefix names no commit");
        std::fs::remove_dir_all(&ws).unwrap();
    }
}
