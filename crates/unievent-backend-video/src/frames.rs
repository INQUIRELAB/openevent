use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

pub struct Frame {
    pub t: i64,
    pub width: u16,
    pub height: u16,
    pub gray: Vec<u8>,
}

pub trait Frames: Send {
    fn next_frame(&mut self) -> io::Result<Option<Frame>>;
    fn describe(&self) -> String;
    fn decoded(&self) -> Decoded;
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((r as u32 * 4899 + g as u32 * 9617 + b as u32 * 1868 + 8192) >> 14) as u8
}

fn token(r: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut s = String::new();
    loop {
        let mut c = [0u8];
        if r.read(&mut c)? == 0 {
            return Ok((!s.is_empty()).then_some(s));
        }
        match c[0] {
            b'#' if s.is_empty() => {
                let mut line = Vec::new();
                r.read_until(b'\n', &mut line)?;
            }
            c if c.is_ascii_whitespace() => {
                if !s.is_empty() {
                    return Ok(Some(s));
                }
            }
            c => s.push(c as char),
        }
    }
}

pub fn read_pnm(r: &mut impl BufRead) -> io::Result<Option<(u16, u16, Vec<u8>)>> {
    let Some(magic) = token(r)? else { return Ok(None) };
    let channels = match magic.as_str() {
        "P5" => 1,
        "P6" => 3,
        m => return Err(bad(format!("PNM magic {m:?}: only P5 and P6 are read"))),
    };
    let mut num = || -> io::Result<u32> { token(r)?.and_then(|t| t.parse().ok()).ok_or_else(|| bad("PNM header")) };
    let (w, h, max) = (num()?, num()?, num()?);
    if max != 255 || w == 0 || h == 0 || w > 2048 || h > 2048 {
        return Err(bad(format!("PNM {w}x{h} maxval {max}: only 8-bit images of 1 to 2048 pixels a side are read")));
    }
    let mut buf = vec![0u8; (w * h * channels) as usize];
    r.read_exact(&mut buf)?;
    let gray = if channels == 1 { buf } else { buf.chunks_exact(3).map(|c| luma(c[0], c[1], c[2])).collect() };
    Ok(Some((w as u16, h as u16, gray)))
}

pub fn read_png(path: &Path) -> io::Result<(u16, u16, Vec<u8>)> {
    let file = std::fs::File::open(path)?;
    let mut dec = png::Decoder::new(BufReader::new(file));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().map_err(|e| bad(format!("{}: {e}", path.display())))?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or_else(|| bad("PNG too large"))?];
    let info = reader.next_frame(&mut buf).map_err(|e| bad(format!("{}: {e}", path.display())))?;
    let (w, h) = (info.width, info.height);
    if w == 0 || h == 0 || w > 2048 || h > 2048 {
        return Err(bad(format!("{}: {w}x{h}: each side must be 1 to 2048 pixels", path.display())));
    }
    let px = &buf[..info.buffer_size()];
    let gray = match info.color_type {
        png::ColorType::Grayscale => px.to_vec(),
        png::ColorType::GrayscaleAlpha => px.chunks_exact(2).map(|c| c[0]).collect(),
        png::ColorType::Rgb => px.chunks_exact(3).map(|c| luma(c[0], c[1], c[2])).collect(),
        png::ColorType::Rgba => px.chunks_exact(4).map(|c| luma(c[0], c[1], c[2])).collect(),
        png::ColorType::Indexed => return Err(bad("indexed PNG after expansion")),
    };
    Ok((w as u16, h as u16, gray))
}

pub fn ffmpeg() -> String {
    std::env::var("EVENT_VISION_SDK_FFMPEG").unwrap_or_else(|_| "ffmpeg".into())
}

fn scale_args(size: Option<(u16, u16)>) -> Vec<String> {
    match size {
        Some((w, h)) => vec!["-vf".into(), format!("scale={w}:{h}:flags=area")],
        None => Vec::new(),
    }
}

fn decode_one(path: &Path, size: Option<(u16, u16)>) -> io::Result<(u16, u16, Vec<u8>)> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if size.is_none() {
        if ext == "png" {
            return read_png(path);
        }
        if ext == "pgm" || ext == "ppm" {
            let mut r = BufReader::new(std::fs::File::open(path)?);
            return read_pnm(&mut r)?.ok_or_else(|| bad(format!("{}: the file holds no image", path.display())));
        }
    }
    let out = Command::new(ffmpeg())
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(scale_args(size))
        .args(["-frames:v", "1", "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "-"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("running {}: {e}", ffmpeg())))?;
    if !out.status.success() {
        return Err(bad(format!("{} on {}: {}", ffmpeg(), path.display(), String::from_utf8_lossy(&out.stderr).trim())));
    }
    read_pnm(&mut &out.stdout[..])?.ok_or_else(|| bad(format!("{}: the decoder returned no frame", path.display())))
}

const IMAGE: [&str; 6] = ["png", "pgm", "ppm", "jpg", "jpeg", "bmp"];

pub struct ImageDir {
    dir: PathBuf,
    files: Vec<PathBuf>,
    times: Vec<i64>,
    at: usize,
    size: Option<(u16, u16)>,
}

pub fn read_times(path: &Path) -> io::Result<Vec<i64>> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let field = line.split([' ', ',', '\t']).find(|f| !f.is_empty()).unwrap_or(line);
        let s: f64 = field.parse().map_err(|_| bad(format!("{}:{}: {field:?} is not a time in seconds", path.display(), n + 1)))?;
        if !s.is_finite() {
            return Err(bad(format!("{}:{}: time is not finite", path.display(), n + 1)));
        }
        out.push((s * 1e6).round() as i64);
    }
    Ok(out)
}

impl ImageDir {
    pub fn open(dir: &Path, fps: Option<f64>, size: Option<(u16, u16)>) -> io::Result<Self> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| IMAGE.contains(&e.to_ascii_lowercase().as_str())))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(bad(format!("{}: no PNG, PGM, PPM, JPEG or BMP images", dir.display())));
        }
        let stamps = dir.join("timestamps.txt");
        let times = if stamps.exists() && fps.is_none() {
            let t = read_times(&stamps)?;
            if t.len() != files.len() {
                return Err(bad(format!("{}: {} times for {} images", stamps.display(), t.len(), files.len())));
            }
            t
        } else {
            let fps = fps.unwrap_or(30.0);
            (0..files.len()).map(|i| (i as f64 * 1e6 / fps).round() as i64).collect()
        };
        if times.windows(2).any(|w| w[1] <= w[0]) {
            return Err(bad(format!("{}: frame times must increase", dir.display())));
        }
        Ok(ImageDir { dir: dir.to_path_buf(), files, times, at: 0, size })
    }
}

impl Frames for ImageDir {
    fn next_frame(&mut self) -> io::Result<Option<Frame>> {
        let Some(path) = self.files.get(self.at) else { return Ok(None) };
        let (width, height, gray) = decode_one(path, self.size)?;
        let t = self.times[self.at];
        self.at += 1;
        Ok(Some(Frame { t, width, height, gray }))
    }
    fn describe(&self) -> String {
        format!("{} images in {}", self.files.len(), self.dir.display())
    }
    fn decoded(&self) -> Decoded {
        Decoded { declared: Some(self.files.len() as u64), frames: self.at as u64, ..Decoded::default() }
    }
}

pub fn ffprobe() -> String {
    if let Ok(p) = std::env::var("EVENT_VISION_SDK_FFPROBE") {
        return p;
    }
    let f = PathBuf::from(ffmpeg());
    match f.file_name().and_then(|n| n.to_str()) {
        Some(n) if f.parent().is_some_and(|d| !d.as_os_str().is_empty()) && n.starts_with("ffmpeg") => f.with_file_name(n.replacen("ffmpeg", "ffprobe", 1)).display().to_string(),
        _ => "ffprobe".into(),
    }
}

fn probe(path: &Path, entry: &str) -> Result<Option<String>, String> {
    let out = Command::new(ffprobe())
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", entry, "-of", "csv=p=0"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("running {}: {e}", ffprobe()))?;
    if !out.status.success() {
        return Err(format!("{} on {}: {}: {}", ffprobe(), path.display(), out.status, String::from_utf8_lossy(&out.stderr).trim()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let field = text.lines().next().unwrap_or("").trim().trim_end_matches(',');
    Ok((!field.is_empty() && field != "N/A").then(|| field.to_string()))
}

pub fn declared_frames(path: &Path) -> Result<Option<u64>, String> {
    match probe(path, "stream=nb_frames")? {
        None => Ok(None),
        Some(f) => f.parse().map(Some).map_err(|_| format!("{} on {}: frame count {f:?} is not a number", ffprobe(), path.display())),
    }
}

pub fn has_filter(name: &str) -> io::Result<bool> {
    let out = Command::new(ffmpeg())
        .args(["-hide_banner", "-nostdin", "-filters"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("running {}: {e}", ffmpeg())))?;
    Ok(out.status.success() && String::from_utf8_lossy(&out.stdout).lines().any(|l| l.split_whitespace().nth(1) == Some(name)))
}

enum Stamp {
    Pts(i64),
    Missing,
}

struct Log {
    lines: Vec<String>,
    messages: Vec<String>,
    damage: Vec<String>,
}

pub fn is_damage(line: &str) -> bool {
    if ["[error]", "[fatal]", "[panic]"].iter().any(|l| line.contains(l)) {
        return true;
    }
    let l = line.to_ascii_lowercase();
    ["corrupt", "conceal", "missing reference", "missing picture", "truncat", "partial file", "invalid data", "error while decoding", "prematurely", "packet mismatch", "invalid nal"]
        .iter()
        .any(|k| l.contains(k))
}

fn parse_rational(s: &str) -> Option<(i128, i128)> {
    let (n, d) = s.trim().split_once('/')?;
    let (n, d) = (n.trim().parse::<i128>().ok()?, d.trim().parse::<i128>().ok()?);
    (n > 0 && d > 0).then_some((n, d))
}

fn read_log(err: impl Read, stamps: std::sync::mpsc::Sender<Stamp>, base: std::sync::Arc<std::sync::Mutex<Option<(i128, i128)>>>) -> Log {
    let mut log = Log { lines: Vec::new(), messages: Vec::new(), damage: Vec::new() };
    for line in BufReader::new(err).split(b'\n') {
        let Ok(line) = line else { break };
        let line = String::from_utf8_lossy(&line).trim_end_matches('\r').to_string();
        if line.contains("Parsed_showinfo") {
            if let Some(i) = line.find("config in time_base:") {
                let tb = line[i + 20..].split(',').next().and_then(parse_rational);
                *base.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = tb;
            } else if line.contains(" n:") {
                if let Some(i) = line.find(" pts:") {
                    let field = line[i + 5..].split_whitespace().next().unwrap_or("");
                    let _ = stamps.send(field.parse().map_or(Stamp::Missing, Stamp::Pts));
                }
            }
            continue;
        }
        if ["[warning]", "[error]", "[fatal]", "[panic]"].iter().any(|l| line.contains(l)) {
            if is_damage(&line) {
                log.damage.push(line.clone());
            }
            log.messages.push(line.clone());
        }
        if log.lines.len() < 64 {
            log.lines.push(line);
        }
    }
    log
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decoded {
    pub declared: Option<u64>,
    pub frames: u64,
    pub messages: Vec<String>,
    pub damage: Vec<String>,
    pub count_unverified: Option<String>,
    pub times_assumed: Option<String>,
}

impl Decoded {
    pub fn short(&self) -> bool {
        self.declared.is_some_and(|d| self.frames < d)
    }
}

pub struct VideoFile {
    path: PathBuf,
    child: Child,
    out: BufReader<ChildStdout>,
    fps: Option<f64>,
    rate: Option<(i128, i128)>,
    stamped: bool,
    at: u64,
    first_pts: Option<i64>,
    last_t: Option<i64>,
    stamps: std::sync::mpsc::Receiver<Stamp>,
    base: std::sync::Arc<std::sync::Mutex<Option<(i128, i128)>>>,
    log: Option<std::thread::JoinHandle<Log>>,
    declared: Option<u64>,
    count_unverified: Option<String>,
    times_assumed: Option<String>,
    messages: Vec<String>,
    damage: Vec<String>,
}

fn round_div(a: i128, b: i128) -> i128 {
    (2 * a + b).div_euclid(2 * b)
}

impl VideoFile {
    pub fn open(path: &Path, fps: Option<f64>, size: Option<(u16, u16)>) -> io::Result<Self> {
        if !path.is_file() {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("{}: no such video file", path.display())));
        }
        let (declared, count_unverified) = match declared_frames(path) {
            Ok(n) => (n, None),
            Err(e) => (None, Some(e)),
        };
        let showinfo = has_filter("showinfo")?;
        let (mut rate, mut times_assumed) = (None, None);
        if !showinfo && fps.is_none() {
            let r = probe(path, "stream=r_frame_rate").ok().flatten().as_deref().and_then(parse_rational);
            let (n, d) = r.ok_or_else(|| bad(format!("{} has no showinfo filter and {} declares no frame rate, so the frame times of {} cannot be read; set fps= to assign them", ffmpeg(), ffprobe(), path.display())))?;
            rate = Some((n, d));
            times_assumed = Some(format!("{} has no showinfo filter; frames are timed at the declared rate {n}/{d} fps", ffmpeg()));
        }
        let mut filters: Vec<String> = size.map(|(w, h)| format!("scale={w}:{h}:flags=area")).into_iter().collect();
        if showinfo {
            filters.push("showinfo".into());
        }
        let mut cmd = Command::new(ffmpeg());
        cmd.args(["-hide_banner", "-nostats", "-nostdin", "-loglevel", "+level+info", "-i"]).arg(path);
        if !filters.is_empty() {
            cmd.args(["-vf", &filters.join(",")]);
        }
        let mut child = cmd
            .args(["-fps_mode", "passthrough", "-enc_time_base:v", "1/1000000", "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| io::Error::new(e.kind(), format!("running {}: {e}", ffmpeg())))?;
        let out = BufReader::with_capacity(1 << 20, child.stdout.take().expect("piped stdout"));
        let err = child.stderr.take().expect("piped stderr");
        let (tx, stamps) = std::sync::mpsc::channel();
        let base = std::sync::Arc::new(std::sync::Mutex::new(None));
        let shared = std::sync::Arc::clone(&base);
        let log = std::thread::spawn(move || read_log(err, tx, shared));
        Ok(VideoFile {
            path: path.to_path_buf(), child, out, fps, rate, stamped: showinfo, at: 0, first_pts: None, last_t: None, stamps, base, log: Some(log), declared, count_unverified,
            times_assumed, messages: Vec::new(), damage: Vec::new(),
        })
    }

    fn time(&mut self) -> io::Result<i64> {
        let stamp = if self.stamped {
            Some(self.stamps.recv().map_err(|_| bad(format!("{}: missing presentation time: {} reported none for frame {}", self.path.display(), ffmpeg(), self.at)))?)
        } else {
            None
        };
        if let Some(fps) = self.fps {
            return Ok((self.at as f64 * 1e6 / fps).round() as i64);
        }
        let range = |us: i128| i64::try_from(us).map_err(|_| bad(format!("{}: frame {} lies outside the 64-bit microsecond range", self.path.display(), self.at)));
        if let Some((n, d)) = self.rate {
            return range(round_div(self.at as i128 * d * 1_000_000, n));
        }
        let Some(Stamp::Pts(pts)) = stamp else {
            return Err(bad(format!("{}: missing presentation time for frame {}; set fps= to assign frame times", self.path.display(), self.at)));
        };
        let (num, den) = self.base.lock().unwrap_or_else(std::sync::PoisonError::into_inner).ok_or_else(|| bad(format!("{}: {} reported no time base", self.path.display(), ffmpeg())))?;
        let first = *self.first_pts.get_or_insert(pts);
        let t = range(round_div((pts as i128 - first as i128) * num * 1_000_000, den))?;
        if let Some(prev) = self.last_t.filter(|&prev| t <= prev) {
            return Err(bad(format!("{}: non-increasing presentation time: frame {} at {t} us does not follow frame {} at {prev} us; set fps= to assign frame times", self.path.display(), self.at, self.at - 1)));
        }
        self.last_t = Some(t);
        Ok(t)
    }

    fn finish_log(&mut self) -> Log {
        self.log.take().and_then(|h| h.join().ok()).unwrap_or(Log { lines: Vec::new(), messages: Vec::new(), damage: Vec::new() })
    }
}

impl Frames for VideoFile {
    fn next_frame(&mut self) -> io::Result<Option<Frame>> {
        match read_pnm(&mut self.out)? {
            Some((width, height, gray)) => {
                let t = self.time()?;
                self.at += 1;
                Ok(Some(Frame { t, width, height, gray }))
            }
            None => {
                let status = self.child.wait()?;
                let log = self.finish_log();
                (self.messages, self.damage) = (log.messages, log.damage);
                if !status.success() {
                    return Err(bad(format!("{} on {}: {status}: {}", ffmpeg(), self.path.display(), log.lines.join("\n").trim())));
                }
                if self.at == 0 {
                    return Err(bad(format!("{}: no frames decoded", self.path.display())));
                }
                Ok(None)
            }
        }
    }
    fn describe(&self) -> String {
        match (self.fps, self.rate) {
            (Some(fps), _) => format!("{} at {fps} fps (set) through {}", self.path.display(), ffmpeg()),
            (None, Some((n, d))) => format!("{} at its declared rate {n}/{d} fps through {}", self.path.display(), ffmpeg()),
            (None, None) => format!("{} at its presentation times through {}", self.path.display(), ffmpeg()),
        }
    }
    fn decoded(&self) -> Decoded {
        Decoded {
            declared: self.declared, frames: self.at, messages: self.messages.clone(), damage: self.damage.clone(), count_unverified: self.count_unverified.clone(), times_assumed: self.times_assumed.clone(),
        }
    }
}

impl Drop for VideoFile {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn open(path: &Path, fps: Option<f64>, size: Option<(u16, u16)>) -> io::Result<Box<dyn Frames>> {
    if path.is_dir() {
        Ok(Box::new(ImageDir::open(path, fps, size)?))
    } else {
        Ok(Box::new(VideoFile::open(path, fps, size)?))
    }
}
