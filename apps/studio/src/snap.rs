//! Snapshots: the rendered frame the user saw, through the same colour table as the browser, as a PNG
//! with a JSON sidecar. The Views sheet is drawn by the browser from the tiles on screen and stored here.

use crate::engine::{lock, new_id, utc, valid_id, Frame, Orient, Plane};
use crate::state::Shared;
use serde_json::{json, Value};
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const SIDECAR_MAX: u64 = 256 << 10;
pub const PNG_MAX: u64 = 16 << 20;
const SNAPSHOT_LIMIT: usize = 2000;
static STORAGE: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn read_bounded(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    crate::files::read(path.parent().ok_or_else(|| io::Error::other("Invalid path."))?, path, limit)
}

fn storage_admit(sh: &Shared, automatic: bool) -> Result<(), String> {
    let space = crate::clips::disk(&sh.data_dir);
    #[cfg(test)]
    let space = (*lock(&sh.snapshot_test_space)).or(space);
    crate::clips::Clips::check_floor(space)?;
    if automatic { return Ok(()); }
    let dir = snap_dir(sh);
    let mut count = 0;
    for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(id) = name.strip_suffix(".png").filter(|id| valid_id('s', id)) else { continue };
        let motion = read_bounded(&dir.join(format!("{id}.json")), SIDECAR_MAX).ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .is_some_and(|m| m["kind"] == "motion" && m["clip_id"].as_str().is_some_and(|id| valid_id('c', id)));
        if !motion { count += 1; }
        if count >= SNAPSHOT_LIMIT { return Err("Snapshot limit reached (2,000). Delete snapshots to continue.".into()); }
    }
    Ok(())
}

pub use unievent_show::Theme;

pub fn snap_dir(sh: &Shared) -> PathBuf {
    sh.data_dir.join("snapshots")
}

/// A snapshot file name (`<id>.png` or `<id>.json`) as a path, or None when it is not one.
pub fn file_path(sh: &Shared, name: &str) -> Option<PathBuf> {
    let (id, ext) = name.rsplit_once('.')?;
    (valid_id('s', id) && (ext == "png" || ext == "json")).then(|| snap_dir(sh).join(name))
}

/// The plane as RGB at `scale`: a voxel plane's four stacked bins are laid out 2 x 2, a space-time plane gets its
/// guide squares.
/// The plane as the page shows it: each square (the view, or each voxel bin) flipped and turned by `o`, with the
/// page's own map. Space-time is drawn oriented on the server already.
fn oriented(p: &Plane, o: Orient) -> Plane {
    let mut q = p.clone();
    let n = p.w as usize;
    if p.mode == 6 || (o.fx == 1 && o.fy == 1 && o.rot & 3 == 0) || n == 0 || p.h as usize % n != 0 {
        return q;
    }
    for b in 0..p.h as usize / n {
        let base = b * n * n;
        for y in 0..n {
            for x in 0..n {
                let (ox, oy) = crate::views::orient_xy(o, n as f32, x as f32, y as f32);
                let (ox, oy) = (ox.round() as usize, oy.round() as usize);
                if ox < n && oy < n {
                    q.data[base + oy * n + ox] = p.data[base + y * n + x];
                }
            }
        }
    }
    q
}

pub fn to_rgb(p: &Plane, th: &Theme, scale: u32) -> (u32, u32, Vec<u8>) {
    let lut = th.lut(p.mode);
    let (w, h) = (p.w as u32, p.h as u32);
    let (gw, gh, place): (u32, u32, Box<dyn Fn(u32, u32) -> Option<u8>>) = if p.mode == 7 {
        let bh = h / 4;
        let g = 4;
        (2 * w + g, 2 * bh + g, Box::new(move |x, y| {
            let (bx, by) = (x / (w + g), y / (bh + g));
            let (ix, iy) = (x % (w + g), y % (bh + g));
            (bx < 2 && by < 2 && ix < w && iy < bh).then(|| p.data[(((by * 2 + bx) * bh + iy) * w + ix) as usize])
        }))
    } else {
        (w, h, Box::new(move |x, y| Some(p.data[(y * w + x) as usize])))
    };
    let mut rgb = vec![0u8; (gw * gh * 3) as usize];
    let panel = if th.light() { [0xE6, 0xE6, 0xE2] } else { [0x13, 0x13, 0x14] };
    for y in 0..gh {
        for x in 0..gw {
            let c = place(x, y).map_or(panel, |b| lut[b as usize]);
            let o = ((y * gw + x) * 3) as usize;
            rgb[o..o + 3].copy_from_slice(&c);
        }
    }
    if p.mode == 6 {
        let guide: Vec<_> = lut[0].iter().zip(if th.light() { [20u8, 20, 22] } else { [236, 236, 236] }).map(|(&b, i)| (b as f64 + (i as f64 - b as f64) * 0.24) as u8).collect();
        let s = gw as f64;
        let (side, k, d) = (0.52 * s, 0.70, 0.34 * s);
        let wid = side.max(d + side * k);
        let (fx, fy) = ((s - wid) / 2.0, s - 0.07 * s - side);
        let sq = |a: f64| (fx + d * a, fy - d * a, side * (1.0 - (1.0 - k) * a));
        // real.js: rasterize at the plane resolution with Math.round and Bresenham, then scale the picture.
        let mut line = |x0: f64, y0: f64, x1: f64, y1: f64, under: bool| {
            let (mut x0, mut y0, x1, y1) = ((x0 + 0.5).floor() as i32, (y0 + 0.5).floor() as i32, (x1 + 0.5).floor() as i32, (y1 + 0.5).floor() as i32);
            let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
            let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
            let mut err = dx + dy;
            for _ in 0..4 * gw {
                if x0 >= 0 && y0 >= 0 && x0 < gw as i32 && y0 < gh as i32 {
                    let o = ((y0 as u32 * gw + x0 as u32) * 3) as usize;
                    if !under || rgb[o..o + 3] == lut[0] {
                        rgb[o..o + 3].copy_from_slice(&guide);
                    }
                }
                if x0 == x1 && y0 == y1 { break; }
                let e2 = 2 * err;
                if e2 >= dy { err += dy; x0 += sx; }
                if e2 <= dx { err += dx; y0 += sy; }
            }
        };
        let (f, b) = (sq(0.0), sq(1.0));
        line(b.0, b.1, b.0 + b.2, b.1, true);
        line(b.0 + b.2, b.1, b.0 + b.2, b.1 + b.2, true);
        line(b.0 + b.2, b.1 + b.2, b.0, b.1 + b.2, true);
        line(b.0, b.1 + b.2, b.0, b.1, true);
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            line(f.0 + u * f.2, f.1 + v * f.2, b.0 + u * b.2, b.1 + v * b.2, true);
        }
        line(f.0, f.1, f.0 + f.2, f.1, false);
        line(f.0 + f.2, f.1, f.0 + f.2, f.1 + f.2, false);
        line(f.0 + f.2, f.1 + f.2, f.0, f.1 + f.2, false);
        line(f.0, f.1 + f.2, f.0, f.1, false);
    }
    let scale = scale.clamp(1, 8);
    if scale == 1 {
        return (gw, gh, rgb);
    }
    let (sw, sh) = (gw * scale, gh * scale);
    let mut scaled = vec![0u8; (sw * sh * 3) as usize];
    for y in 0..sh {
        for x in 0..sw {
            let src = (((y / scale) * gw + x / scale) * 3) as usize;
            let dst = ((y * sw + x) * 3) as usize;
            scaled[dst..dst + 3].copy_from_slice(&rgb[src..src + 3]);
        }
    }
    (sw, sh, scaled)
}

pub fn write_plane_png(path: &Path, p: &Plane, th: &Theme, scale: u32, text: Option<&str>) -> Result<(), String> {
    let mut file = CreatedFile::new(path.to_path_buf()).map_err(|e| format!("{}: {e}", path.display()))?;
    let (w, h, rgb) = to_rgb(p, th, scale.clamp(1, 8));
    write_png(&mut file, w, h, &rgb, text)?;
    file.keep = true;
    Ok(())
}

/// Saves the frame `seq` (or the newest one) as `<id>.png` plus `<id>.json`.
pub fn take(sh: &Arc<Shared>, seq: Option<u32>, theme: &Theme, scale: u32) -> Result<Value, String> {
    let (frame, substituted): (Arc<Frame>, bool) = {
        let r = lock(&sh.recent);
        let newest = r.back().cloned().ok_or("No picture yet: the source has not produced a frame.")?;
        match seq {
            Some(s) => match r.iter().rev().find(|f| f.seq == s) {
                Some(f) => (f.clone(), false),
                None => (newest, true),
            },
            None => (newest, false),
        }
    };
    let mut v = save_frame(sh, &frame, theme, scale, "manual", None)?;
    v["substituted"] = json!(substituted);
    Ok(v)
}

/// Writes one frame as a snapshot (manual, or a motion clip's peak).
pub fn save_frame(sh: &Arc<Shared>, frame: &Frame, theme: &Theme, scale: u32, kind: &str, clip: Option<&str>) -> Result<Value, String> {
    save_frame_with(sh, frame, theme, scale, kind, clip, || {
        let n = sh.next_n();
        (n, new_id('s', n))
    })
}

fn save_frame_with(sh: &Arc<Shared>, frame: &Frame, theme: &Theme, scale: u32, kind: &str, clip: Option<&str>, next: impl FnMut() -> (u64, String)) -> Result<Value, String> {
    let _storage = lock(&STORAGE);
    storage_admit(sh, kind == "motion" && clip.is_some())?;
    let scale = scale.clamp(1, 8);
    let src = lock(&sh.source).clone();
    let c = &frame.cfg;
    let (w, h, rgb) = to_rgb(&oriented(&frame.main, c.orient), theme, scale);
    let mut files = reserve_snapshot(&snap_dir(sh), next)?;
    let (n, id) = (files.n, &files.id);
    let side = json!({
        "schema": 1, "id": id, "n": n, "name": format!("snap_{}", utc(std::time::SystemTime::now()).1), "time_utc": crate::engine::now_utc(), "kind": kind,
        "sensor_t_us": frame.t_us, "seq": frame.seq, "paused": frame.paused, "drawn_from": frame.source,
        "source": { "kind": src.kind, "name": src.name, "path": src.path },
        "render": { "mode": c.mode.name(), "polarity": c.polarity, "window_us": c.window_us, "decay_tau_us": c.decay_tau_us, "count_max": c.count_max,
                    "motion_events": c.motion_events, "rhythm_window_us": c.rhythm_window_us, "spacetime_depth_us": c.spacetime_depth_us, "voxel_window_us": c.voxel_window_us,
                    "afterglow": c.afterglow, "theme": theme.id, "scale": scale },
        "events_in_frame": frame.events_in_window,
        "rate_ev_s": frame.rate[0], "on_ev_s": frame.rate[1], "off_ev_s": frame.rate[2],
        "size": [w, h], "file": format!("{id}.png"),
        "clip_id": clip, "orient": { "fx": c.orient.fx, "fy": c.orient.fy, "rot": c.orient.rot },
    });
    let text = serde_json::to_string_pretty(&side).map_err(|e| e.to_string())?;
    write_png(&mut files.png, w, h, &rgb, Some(&text))?;
    write_side(&mut files.side, &text)?;
    files.commit();
    sh.lists_changed();
    Ok(side)
}

/// Stores a sheet PNG the browser drew from the tiles on screen, with its sidecar.
pub fn save_upload(sh: &Arc<Shared>, png: &[u8], meta: Value) -> Result<Value, String> {
    save_upload_with(sh, png, meta, || {
        let n = sh.next_n();
        (n, new_id('s', n))
    })
}

fn save_upload_with(sh: &Arc<Shared>, png: &[u8], meta: Value, next: impl FnMut() -> (u64, String)) -> Result<Value, String> {
    let _storage = lock(&STORAGE);
    storage_admit(sh, false)?;
    if png.len() < 8 || &png[..8] != b"\x89PNG\r\n\x1a\n" || png.len() > 16 << 20 {
        return Err("That is not a PNG picture of at most 16 MB.".into());
    }
    let mut files = reserve_snapshot(&snap_dir(sh), next)?;
    let (n, id) = (files.n, &files.id);
    let mut side = json!({ "schema": 1, "id": id, "n": n, "name": format!("views_{}", utc(std::time::SystemTime::now()).1), "time_utc": crate::engine::now_utc(), "kind": "manual", "file": format!("{id}.png") });
    if let (Value::Object(s), Value::Object(m)) = (&mut side, meta) {
        for (k, v) in m {
            s.entry(k).or_insert(v);
        }
    }
    let text = serde_json::to_string_pretty(&side).map_err(|e| e.to_string())?;
    files.png.file.as_mut().unwrap().write_all(png).map_err(|e| e.to_string())?;
    write_side(&mut files.side, &text)?;
    files.commit();
    sh.lists_changed();
    Ok(side)
}

/// Owns only a pathname it created exclusively; a failed attempt never removes somebody else's output.
struct CreatedFile {
    path: PathBuf,
    file: Option<File>,
    keep: bool,
}

impl CreatedFile {
    fn new(path: PathBuf) -> io::Result<Self> {
        let file = OpenOptions::new().write(true).create_new(true).open(&path)?;
        Ok(Self { path, file: Some(file), keep: false })
    }
}

impl Drop for CreatedFile {
    fn drop(&mut self) {
        // Close before removal: Windows does not permit removing an open output file.
        drop(self.file.take());
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

struct SnapshotFiles {
    n: u64,
    id: String,
    png: CreatedFile,
    side: CreatedFile,
}

impl SnapshotFiles {
    fn commit(&mut self) {
        self.png.keep = true;
        self.side.keep = true;
    }
}

fn reserve_snapshot(dir: &Path, mut next: impl FnMut() -> (u64, String)) -> Result<SnapshotFiles, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    loop {
        let (n, id) = next();
        let png = match CreatedFile::new(dir.join(format!("{id}.png"))) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        };
        let side = match CreatedFile::new(dir.join(format!("{id}.json"))) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        };
        return Ok(SnapshotFiles { n, id, png, side });
    }
}

fn write_side(file: &mut CreatedFile, text: &str) -> Result<(), String> {
    if text.len() as u64 > SIDECAR_MAX { return Err("Snapshot metadata is too large.".into()); }
    file.file.as_mut().unwrap().write_all(text.as_bytes()).map_err(|e| e.to_string())
}

fn write_png(file: &mut CreatedFile, w: u32, h: u32, rgb: &[u8], text: Option<&str>) -> Result<(), String> {
    let mut out = BufWriter::new(file.file.as_mut().unwrap());
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        if let Some(t) = text {
            enc.add_text_chunk("studio:json".into(), t.into()).map_err(|e| e.to_string())?;
        }
        let mut wr = enc.write_header().map_err(|e| e.to_string())?;
        wr.write_image_data(rgb).map_err(|e| e.to_string())?;
        wr.finish().map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

#[derive(serde::Serialize)]
pub struct Page {
    pub snapshots: Vec<Value>,
    pub next: Option<String>,
    #[cfg(test)]
    #[serde(skip)]
    pub names_peak: usize,
}

/// Walk all entries, retaining only the newest limit + 1 matching names.
pub fn page(sh: &Shared, limit: usize, before: Option<&str>) -> Page {
    page_with(sh, limit, before, read_bounded)
}

fn page_with(sh: &Shared, limit: usize, before: Option<&str>, mut read: impl FnMut(&Path, u64) -> io::Result<Vec<u8>>) -> Page {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let limit = limit.clamp(1, 500);
    let dir = snap_dir(sh);
    let mut names = BinaryHeap::<Reverse<String>>::with_capacity(limit + 1);
    #[cfg(test)]
    let mut names_peak = 0;
    for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(id) = name.strip_suffix(".json").filter(|id| valid_id('s', id)) else { continue };
        if before.is_some_and(|before| id >= before) { continue; }
        if names.len() < limit + 1 { names.push(Reverse(name)); }
        else if names.peek().is_some_and(|oldest| name > oldest.0) {
            names.pop();
            names.push(Reverse(name));
        }
        #[cfg(test)]
        { names_peak = names_peak.max(names.len()); }
    }
    let mut names: Vec<_> = names.into_iter().map(|n| n.0).collect();
    names.sort_unstable_by(|a, b| b.cmp(a));
    let has_more = names.len() > limit;
    names.truncate(limit);
    let next = if has_more { names.last().map(|n| n.trim_end_matches(".json").to_string()) } else { None };
    let snapshots = names.into_iter().map(|name| item_with(&dir, name.trim_end_matches(".json"), &mut read)).collect();
    Page { snapshots, next, #[cfg(test)] names_peak }
}

fn item_with(dir: &Path, id: &str, read: &mut impl FnMut(&Path, u64) -> io::Result<Vec<u8>>) -> Value {
    let mut side = read(&dir.join(format!("{id}.json")), SIDECAR_MAX).ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok()).filter(Value::is_object)
        .unwrap_or_else(|| json!({ "id": id, "name": format!("{id}.json"), "file": format!("{id}.png"), "unreadable": true }));
    side["id"] = json!(id);
    side["png_bytes"] = json!(crate::files::open_regular(dir, &dir.join(format!("{id}.png"))).ok().and_then(|f| f.metadata().ok()).map(|m| m.len()));
    side
}

pub fn get(sh: &Shared, id: &str) -> Option<Value> {
    if !valid_id('s', id) { return None; }
    let dir = snap_dir(sh);
    std::fs::symlink_metadata(dir.join(format!("{id}.json"))).ok()?;
    Some(item_with(&dir, id, &mut read_bounded))
}

#[cfg(test)]
pub fn list(sh: &Shared) -> Vec<Value> { page(sh, 500, None).snapshots }

#[cfg(test)]
fn list_with(sh: &Shared, read: impl FnMut(&Path, u64) -> io::Result<Vec<u8>>) -> Vec<Value> {
    page_with(sh, 500, None, read).snapshots
}

pub fn delete(sh: &Shared, id: &str) -> bool {
    if !valid_id('s', id) {
        return false;
    }
    let d = snap_dir(sh);
    let a = std::fs::remove_file(d.join(format!("{id}.png"))).is_ok();
    let b = std::fs::remove_file(d.join(format!("{id}.json"))).is_ok();
    sh.lists_changed();
    a || b
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let root = crate::test_root();
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = root.join(format!("event-vision-sdk-snap-{}-{t}-{n}", std::process::id()));
            assert!(path.is_absolute() && path.parent() == Some(root.as_path()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn plane(w: u16, h: u16, mode: u8) -> Plane {
        Plane { w, h, mode, tile: 0, pool: 1, data: vec![0; w as usize * h as usize] }
    }

    fn frame(main: Plane) -> Frame {
        Frame {
            seq: 7, flags: 0, t_us: 123, t_arr_us: 0, cfg: Default::default(), main, main_z: None,
            events_in_window: 0, rate: [0; 3], paused: false, source: "live", tiles: vec![], tiles_z: vec![], tiles_info: None, gen: 0,
        }
    }

    fn test_id(n: u64) -> String {
        format!("s_20261020T120000Z_{n:016x}")
    }

    fn next_id() -> impl FnMut() -> (u64, String) {
        let mut n = 0;
        move || { n += 1; (n, test_id(n)) }
    }

    fn read_png(path: &Path) -> (u32, u32, Vec<u8>) {
        let mut reader = png::Decoder::new(std::io::BufReader::new(File::open(path).unwrap())).read_info().unwrap();
        let mut rgb = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut rgb).unwrap();
        rgb.truncate(info.buffer_size());
        (info.width, info.height, rgb)
    }

    #[test]
    fn frame_save_retries_both_collisions_without_replacing_or_orphaning_files() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        let dir = snap_dir(&sh);
        std::fs::create_dir(&dir).unwrap();
        let old_png = dir.join(format!("{}.png", test_id(1)));
        let old_side = dir.join(format!("{}.json", test_id(2)));
        std::fs::write(&old_png, b"previous picture").unwrap();
        std::fs::write(&old_side, b"previous metadata").unwrap();
        let side = save_frame_with(&sh, &frame(plane(4, 4, 0)), &Theme::from_json(None), 1, "manual", None, next_id()).unwrap();
        assert_eq!(side["id"], test_id(3));
        assert_eq!(side["n"], 3);
        assert_eq!(std::fs::read(old_png).unwrap(), b"previous picture");
        assert_eq!(std::fs::read(old_side).unwrap(), b"previous metadata");
        assert!(!dir.join(format!("{}.json", test_id(1))).exists());
        assert!(!dir.join(format!("{}.png", test_id(2))).exists());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 4);
        assert_eq!(read_png(&dir.join(side["file"].as_str().unwrap())).0, 4);
        let saved: Value = serde_json::from_slice(&std::fs::read(dir.join(format!("{}.json", test_id(3)))).unwrap()).unwrap();
        assert_eq!(saved, side);
    }

    #[test]
    fn upload_save_retries_collisions_and_keeps_its_reserved_identity() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        let dir = snap_dir(&sh);
        std::fs::create_dir(&dir).unwrap();
        let source = scratch.0.join("source.png");
        write_plane_png(&source, &plane(2, 2, 0), &Theme::from_json(None), 1, None).unwrap();
        let png = std::fs::read(source).unwrap();
        let old_side = dir.join(format!("{}.json", test_id(1)));
        let old_png = dir.join(format!("{}.png", test_id(2)));
        std::fs::write(&old_side, b"previous metadata").unwrap();
        std::fs::write(&old_png, b"previous picture").unwrap();
        let side = save_upload_with(&sh, &png, json!({"id": "other", "n": 0, "file": "other.png", "views": true}), next_id()).unwrap();
        assert_eq!(side["id"], test_id(3));
        assert_eq!(side["n"], 3);
        assert_eq!(side["file"], format!("{}.png", test_id(3)));
        assert_eq!(side["views"], true);
        assert_eq!(std::fs::read(old_png).unwrap(), b"previous picture");
        assert_eq!(std::fs::read(old_side).unwrap(), b"previous metadata");
        assert!(!dir.join(format!("{}.png", test_id(1))).exists());
        assert!(!dir.join(format!("{}.json", test_id(2))).exists());
        assert_eq!(std::fs::read(dir.join(side["file"].as_str().unwrap())).unwrap(), png);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 4);
    }

    #[test]
    fn concurrent_uploads_reserve_distinct_pairs_even_with_identical_candidates() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        let source = scratch.0.join("source.png");
        write_plane_png(&source, &plane(2, 2, 0), &Theme::from_json(None), 1, None).unwrap();
        let png = Arc::new(std::fs::read(source).unwrap());
        let workers: Vec<_> = (0..8).map(|_| {
            let sh = sh.clone();
            let png = png.clone();
            std::thread::spawn(move || save_upload_with(&sh, &png, json!({}), next_id()).unwrap())
        }).collect();
        let mut ids: Vec<_> = workers.into_iter().map(|worker| worker.join().unwrap()["id"].as_str().unwrap().to_string()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 8);
        assert_eq!(std::fs::read_dir(snap_dir(&sh)).unwrap().count(), 16);
        for id in ids {
            let side: Value = serde_json::from_slice(&std::fs::read(snap_dir(&sh).join(format!("{id}.json"))).unwrap()).unwrap();
            assert_eq!(side["id"], id);
            assert_eq!(std::fs::read(snap_dir(&sh).join(side["file"].as_str().unwrap())).unwrap(), *png);
        }
    }

    #[test]
    fn failed_png_save_removes_only_the_pair_it_created() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        std::fs::create_dir(snap_dir(&sh)).unwrap();
        let previous = snap_dir(&sh).join("previous.png");
        std::fs::write(&previous, b"previous picture").unwrap();
        assert!(save_frame(&sh, &frame(plane(0, 0, 0)), &Theme::from_json(None), 1, "manual", None).is_err());
        assert_eq!(std::fs::read_dir(snap_dir(&sh)).unwrap().count(), 1);
        assert_eq!(std::fs::read(previous).unwrap(), b"previous picture");
        let path = scratch.0.join("invalid.png");
        assert!(write_plane_png(&path, &plane(0, 0, 0), &Theme::from_json(None), 1, None).is_err());
        assert!(!path.exists());
    }

    #[test]
    fn failed_sidecar_write_cleans_the_already_written_png() {
        let scratch = Scratch::new();
        let mut files = reserve_snapshot(&scratch.0, next_id()).unwrap();
        write_png(&mut files.png, 1, 1, &[10, 11, 12], None).unwrap();
        // Replace the writable handle with a read-only handle to inject a real sidecar write failure.
        files.side.file = Some(File::open(&files.side.path).unwrap());
        assert!(write_side(&mut files.side, "{}").is_err());
        drop(files);
        assert_eq!(std::fs::read_dir(&scratch.0).unwrap().count(), 0);
    }

    #[test]
    fn existing_thumbnail_is_preserved() {
        let scratch = Scratch::new();
        let path = scratch.0.join("thumb.png");
        std::fs::write(&path, b"previous thumbnail").unwrap();
        assert!(write_plane_png(&path, &plane(2, 2, 0), &Theme::from_json(None), 1, None).is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"previous thumbnail");
    }

    #[test]
    fn voxel_sidecar_and_png_use_the_same_layout_dimensions() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        let mut f = frame(plane(3, 12, 7));
        f.cfg.mode = crate::engine::Mode::Voxel;
        let side = save_frame(&sh, &f, &Theme::from_json(None), 3, "manual", None).unwrap();
        let (w, h, _) = read_png(&snap_dir(&sh).join(side["file"].as_str().unwrap()));
        assert_eq!((w, h), (30, 30)); // Four 3 x 3 bins, with a four-pixel gutter, at scale three.
        assert_eq!(side["size"], json!([w, h]));
        let saved: Value = serde_json::from_slice(&std::fs::read(snap_dir(&sh).join(format!("{}.json", side["id"].as_str().unwrap()))).unwrap()).unwrap();
        assert_eq!(saved["size"], json!([w, h]));
    }

    #[test]
    fn spacetime_guides_match_browser_rasterization() {
        let scratch = Scratch::new();
        // RGB FNV-1a fixtures from real.js's actual line/guides functions, with the default palette.
        for (n, expected) in [(13, 0xc6dc347280102be6u64), (100, 0xf6c51e3b0e25a1d6), (320, 0x792becce7ce023f4)] {
            let path = scratch.0.join(format!("guide-{n}.png"));
            write_plane_png(&path, &plane(n, n, 6), &Theme::from_json(None), 1, None).unwrap();
            let (_, _, rgb) = read_png(&path);
            let hash = rgb.iter().fold(0xcbf29ce484222325u64, |hash, &b| (hash ^ b as u64).wrapping_mul(0x100000001b3));
            assert_eq!(hash, expected, "browser guide raster at {n} pixels");
        }
    }

    #[test]
    fn spacetime_rear_and_connecting_guides_preserve_events_and_scale_with_them() {
        let scratch = Scratch::new();
        let th = Theme::from_json(None);
        let mut p = plane(100, 100, 6);
        for (x, y) in [(60, 7), (30, 26), (30, 41)] { p.data[y * 100 + x] = 255; }
        let path = scratch.0.join("events.png");
        write_plane_png(&path, &p, &th, 3, None).unwrap();
        let (w, h, rgb) = read_png(&path);
        assert_eq!((w, h), (300, 300));
        let at = |x: usize, y: usize| &rgb[(y * 300 + x) * 3..(y * 300 + x) * 3 + 3];
        for dy in 0..3 {
            for dx in 0..3 {
                assert_eq!(at(60 * 3 + dx, 7 * 3 + dy), th.on, "rear guide stays behind the event");
                assert_eq!(at(30 * 3 + dx, 26 * 3 + dy), th.on, "connecting edge stays behind the event");
                assert_eq!(at(30 * 3 + dx, 41 * 3 + dy), [64, 65, 65], "front guide covers the event");
            }
        }
    }

    #[test]
    fn snapshot_orientation_matches_the_page_map() {
        let n = 8usize;
        let mut p = Plane { w: n as u16, h: n as u16, mode: 0, tile: 0, pool: 1, data: vec![0; n * n] };
        p.data[1 * n + 2] = 99; // pixel (2, 1)
        for o in [Orient { fx: -1, fy: 1, rot: 0 }, Orient { fx: 1, fy: -1, rot: 1 }, Orient { fx: 1, fy: 1, rot: 3 }] {
            let q = oriented(&p, o);
            let (x, y) = crate::views::orient_xy(o, n as f32, 2.0, 1.0);
            assert_eq!(q.data[y.round() as usize * n + x.round() as usize], 99);
            assert_eq!(q.data.iter().filter(|&&b| b == 99).count(), 1);
        }
        assert_eq!(oriented(&p, Orient::plain()).data, p.data);
    }

    #[test]
    fn lut_ends() {
        let t = Theme::from_json(None);
        let l = t.lut(0);
        assert_eq!(l[0], t.bg);
        assert_eq!(l[255], t.on);
        assert_eq!(l[127], t.off);
        let c = t.lut(2);
        assert_eq!(c[127], *t.heat.last().unwrap());
        assert_eq!(c[1], t.heat[0]);
        let r = t.lut(5);
        assert_eq!(r[0], t.bg);
        assert_eq!(r[255], *t.heat.last().unwrap());
        assert_ne!(r[32], t.bg);
    }
    #[test]
    fn regression_r20_snapshot_limit_is_enforced() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        let dir = snap_dir(&sh);
        std::fs::create_dir(&dir).unwrap();
        for n in 1..=2000 { std::fs::write(dir.join(format!("{}.png", test_id(n))), b"png").unwrap(); }
        let result = save_upload(&sh, b"\x89PNG\r\n\x1a\n", json!({}));
        assert_eq!(result.unwrap_err(), "Snapshot limit reached (2,000). Delete snapshots to continue.");
    }

    #[test]
    fn regression_r20_array_sidecar_is_an_unreadable_item() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        let dir = snap_dir(&sh);
        std::fs::create_dir(&dir).unwrap();
        for n in 1..=2 {
            std::fs::write(dir.join(format!("{}.png", test_id(n))), b"png").unwrap();
            std::fs::write(dir.join(format!("{}.json", test_id(n))), if n==1 { "[]" } else { "{}" }).unwrap();
        }
        let items = list(&sh);
        assert_eq!(items.len(), 2);
        assert_eq!(items[1]["unreadable"], true);
        assert_eq!(items[1]["file"], format!("{}.png", test_id(1)));
    }

    #[test]
    fn regression_r20_floor_blocks_manual_and_upload_but_motion_is_not_counted() {
        let scratch=Scratch::new();
        let sh=Shared::new(scratch.0.clone(),false);
        *lock(&sh.snapshot_test_space)=Some((0,100<<30));
        assert!(save_upload(&sh,b"\x89PNG\r\n\x1a\n",json!({})).unwrap_err().contains("floor"));
        assert!(save_frame(&sh,&frame(plane(4,4,0)),&Theme::from_json(None),1,"manual",None).unwrap_err().contains("floor"));
        assert!(!snap_dir(&sh).exists());
        *lock(&sh.snapshot_test_space)=Some((100<<30,100<<30));
        let dir=snap_dir(&sh);
        std::fs::create_dir(&dir).unwrap();
        for n in 1..=2000 { std::fs::write(dir.join(format!("{}.png",test_id(n))),b"png").unwrap(); }
        let motion=save_frame(&sh,&frame(plane(4,4,0)),&Theme::from_json(None),1,"motion",Some("c_20261020T120000Z_0001")).unwrap();
        assert_eq!(motion["kind"],"motion");
        std::fs::remove_file(dir.join(format!("{}.png",test_id(2000)))).unwrap();
        assert!(save_upload(&sh,b"\x89PNG\r\n\x1a\n",json!({})).is_ok(),"motion peak counted against the manual cap");
        assert_eq!(save_frame(&sh,&frame(plane(4,4,0)),&Theme::from_json(None),1,"manual",None).unwrap_err(),"Snapshot limit reached (2,000). Delete snapshots to continue.");
    }

    #[test]
    fn regression_r20_list_selects_before_bounded_sidecar_reads() {
        let scratch=Scratch::new();
        let sh=Shared::new(scratch.0.clone(),false);
        let dir=snap_dir(&sh);
        std::fs::create_dir(&dir).unwrap();
        for n in 1..=502 {
            let path=dir.join(format!("{}.json",test_id(n)));
            if n==502 { File::create(path).unwrap().set_len(SIDECAR_MAX+1).unwrap(); }
            else if n==501 { std::fs::create_dir(path).unwrap(); }
            else { std::fs::write(path,b"{}").unwrap(); }
        }
        let mut reads=Vec::new();
        let items=list_with(&sh,|p,max| { reads.push(p.file_name().unwrap().to_string_lossy().into_owned()); assert_eq!(max,SIDECAR_MAX); read_bounded(p,max) });
        assert_eq!(items.len(),500);
        assert_eq!(reads.len(),500);
        assert!(!reads.contains(&format!("{}.json",test_id(1))));
        assert!(!reads.contains(&format!("{}.json",test_id(2))));
        assert_eq!(items[0]["unreadable"],true);
        assert_eq!(items[1]["unreadable"],true);
        let png=dir.join("too_big.png");
        File::create(&png).unwrap().set_len(PNG_MAX+1).unwrap();
        assert!(read_bounded(&png,PNG_MAX).is_err());
    }


    #[test]
    fn fix5_d15_all_snapshots_are_reachable() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        let dir = snap_dir(&sh);
        std::fs::create_dir(&dir).unwrap();
        for n in 0..600 { std::fs::write(dir.join(format!("{}.json", test_id(n))), b"{}").unwrap(); }
        let mut before = None;
        let mut found = Vec::new();
        loop {
            let page = page(&sh, 200, before.as_deref());
            assert!(page.names_peak <= 201);
            found.extend(page.snapshots.iter().map(|m| m["id"].as_str().unwrap().to_string()));
            before = page.next;
            if before.is_none() { break; }
        }
        let expected: Vec<_> = (0..600).rev().map(test_id).collect();
        assert_eq!(found, expected, "a duplicate, gap or order error across pages");
    }

    #[cfg(unix)]
    #[test]
    fn fix5_d16_snapshot_symlink_is_refused() {
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        std::fs::create_dir(snap_dir(&sh)).unwrap();
        let outside = scratch.0.join("outside");
        std::fs::write(&outside, b"outside secret").unwrap();
        let p = snap_dir(&sh).join(format!("{}.png", test_id(1)));
        std::os::unix::fs::symlink(outside, &p).unwrap();
        assert!(read_bounded(&p, PNG_MAX).is_err(), "followed an outside symlink");
    }

    #[cfg(unix)]
    #[test]
    fn fix5_d16_fifo_is_refused_without_blocking() {
        use std::os::unix::fs::OpenOptionsExt;
        let scratch = Scratch::new();
        let sh = Shared::new(scratch.0.clone(), false);
        std::fs::create_dir(snap_dir(&sh)).unwrap();
        let p = snap_dir(&sh).join(format!("{}.json", test_id(1)));
        assert!(std::process::Command::new("mkfifo").arg(&p).status().unwrap().success());
        // Seed a readable FIFO so even a regressed adapter returns; the verdict checks file type.
        let mut writer = OpenOptions::new().read(true).write(true).custom_flags(0o4000).open(&p).unwrap();
        writer.write_all(b"{}").unwrap();
        let result = read_bounded(&p, SIDECAR_MAX);
        drop(writer);
        assert_eq!(result.unwrap_err().to_string(), "Not a contained regular file.",
            "FIFO_MUST_BE_REFUSED_AS_NON_REGULAR");
    }

}
