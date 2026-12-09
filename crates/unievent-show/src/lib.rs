use serde_json::Value;

pub const SIZE: usize = 320;
pub const NEVER: i64 = i64::MIN / 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Theme {
    pub id: String,
    pub bg: [u8; 3],
    pub on: [u8; 3],
    pub off: [u8; 3],
    pub heat: Vec<[u8; 3]>,
}

pub fn hex(s: &str) -> Option<[u8; 3]> {
    let s = s.trim().trim_start_matches('#');
    let s: String = if s.len() == 3 { s.chars().flat_map(|c| [c, c]).collect() } else { s.into() };
    if s.len() != 6 {
        return None;
    }
    let v = u32::from_str_radix(&s, 16).ok()?;
    Some([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

pub const THEMES: [(&str, &str, &str, &str, &[&str]); 5] = [
    ("okabe", "#0A0B0C", "#56B4E9", "#E69F00", &["#440154", "#414487", "#2A788E", "#22A884", "#7AD151", "#FDE725"]),
    ("classic", "#000000", "#FFFFFF", "#3A6BFF", &["#1c0300", "#7a1200", "#d4480a", "#fba81c", "#ffe9a0", "#ffffff"]),
    ("paper", "#F4F4F1", "#0072B2", "#1C1C1C", &["#E8F0F8", "#B7D3EA", "#6AA5D4", "#2C6FB0", "#0B2E5C"]),
    ("icefire", "#05070B", "#7FDBFF", "#FF5A36", &["#0a1a33", "#0b4fa8", "#27b3c7", "#ffd166", "#ff5a36", "#ffffff"]),
    ("mono", "#000000", "#F2F2F2", "#6A6A6A", &["#151515", "#555555", "#aaaaaa", "#ffffff"]),
];

impl Theme {
    pub fn named(id: &str) -> Option<Theme> {
        let (id, bg, on, off, heat) = THEMES.iter().find(|t| t.0 == id)?;
        Some(Theme { id: (*id).into(), bg: hex(bg)?, on: hex(on)?, off: hex(off)?, heat: heat.iter().filter_map(|h| hex(h)).collect() })
    }

    pub fn from_json(v: Option<&Value>) -> Theme {
        let mut t = Theme::named("okabe").expect("okabe is a theme");
        let Some(v) = v else { return t };
        if let Some(s) = v.get("id").and_then(Value::as_str) {
            t.id = s.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').take(24).collect();
        }
        let col = |k: &str| v.get(k).and_then(Value::as_str).and_then(hex);
        if let Some(c) = col("bg") {
            t.bg = c;
        }
        if let Some(c) = col("on") {
            t.on = c;
        }
        if let Some(c) = col("off") {
            t.off = c;
        }
        if let Some(h) = v.get("heat").and_then(Value::as_array) {
            let h: Vec<[u8; 3]> = h.iter().filter_map(|x| x.as_str().and_then(hex)).collect();
            if h.len() >= 2 {
                t.heat = h;
            }
        }
        t
    }

    pub fn light(&self) -> bool {
        self.bg.iter().map(|&c| c as u32).sum::<u32>() > 3 * 160
    }

    pub fn lut(&self, mode: u8) -> [[u8; 3]; 256] {
        let mut out = [[0u8; 3]; 256];
        let mix = |a: [u8; 3], b: [u8; 3], f: u32, d: u32| -> [u8; 3] {
            let c = |x: u8, y: u8| ((x as u32 * (d - f) + y as u32 * f + d / 2) / d) as u8;
            [c(a[0], b[0]), c(a[1], b[1]), c(a[2], b[2])]
        };
        let heat = |m: u32| -> [u8; 3] {
            let n = (self.heat.len() - 1) as u32;
            let pos = (m - 1) * n * 127 / 126;
            let (i, f) = (pos / 127, pos % 127);
            if i >= n {
                self.heat[n as usize]
            } else {
                mix(self.heat[i as usize], self.heat[i as usize + 1], f, 127)
            }
        };
        let ink = if self.light() { [0x14, 0x14, 0x16] } else { [0xEC, 0xEC, 0xEC] };
        for (b, o) in out.iter_mut().enumerate() {
            let m = (b & 127) as u32;
            *o = if mode == 5 {
                match b {
                    0 => self.bg,
                    1..=32 => mix(self.bg, ink, 3 * (b as u32 - 1), 310),
                    129..=255 => heat(b as u32 - 128),
                    _ => self.bg,
                }
            } else if m == 0 {
                self.bg
            } else if mode == 2 {
                heat(m)
            } else {
                let fg = if b >> 7 == 1 { self.on } else { self.off };
                mix(self.bg, fg, m, 127)
            };
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub f: u16,
    pub ox: u16,
    pub oy: u16,
}

impl Fit {
    pub fn new(w: usize, h: usize) -> Fit {
        let f = w.max(h).div_ceil(SIZE).max(1);
        Fit { f: f as u16, ox: ((SIZE - w / f) / 2) as u16, oy: ((SIZE - h / f) / 2) as u16 }
    }
    #[inline(always)]
    pub fn map(&self, x: u16, y: u16) -> (u16, u16) {
        if self.f == 1 && self.ox == 0 && self.oy == 0 {
            (x, y)
        } else {
            (x / self.f + self.ox, y / self.f + self.oy)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pol {
    Both,
    On,
    Off,
}

pub struct Canvas {
    fit: Fit,
    last_on: Vec<i64>,
    last_off: Vec<i64>,
    pub out_of_range: u64,
}

impl Canvas {
    pub fn new(geometry: (u16, u16)) -> Canvas {
        Canvas { fit: Fit::new(geometry.0 as usize, geometry.1 as usize), last_on: vec![NEVER; SIZE * SIZE], last_off: vec![NEVER; SIZE * SIZE], out_of_range: 0 }
    }

    #[inline(always)]
    pub fn push(&mut self, x: u16, y: u16, p: u8, t: i64) {
        let (x, y) = self.fit.map(x, y);
        let (x, y) = (x as usize, y as usize);
        if x >= SIZE || y >= SIZE {
            self.out_of_range += 1;
            return;
        }
        let i = y * SIZE + x;
        if p & 1 == 1 {
            self.last_on[i] = t;
        } else {
            self.last_off[i] = t;
        }
    }

    pub fn polarity(&self, pol: Pol, t: i64, wnd: i64, glow: i64, out: &mut [u8]) {
        polarity_plane(&self.last_on, &self.last_off, pol, t, wnd, glow, out);
    }
}

pub fn polarity_plane(last_on: &[i64], last_off: &[i64], pol: Pol, t: i64, wnd: i64, glow: i64, out: &mut [u8]) {
    for (i, o) in out.iter_mut().enumerate() {
        let (lt, p) = match pol {
            Pol::Both if last_on[i] >= last_off[i] => (last_on[i], 1u8),
            Pol::Both => (last_off[i], 0),
            Pol::On => (last_on[i], 1),
            Pol::Off => (last_off[i], 0),
        };
        if lt <= NEVER {
            *o = 0;
            continue;
        }
        let age = t - lt;
        *o = if age < wnd {
            (p << 7) | 127
        } else if glow > 0 && age < wnd + glow {
            let f = 1.0 - (age - wnd) as f32 / glow as f32;
            (p << 7) | (8.0 + 92.0 * f).round() as u8
        } else {
            0
        };
    }
}

pub fn rgb(plane: &[u8], lut: &[[u8; 3]; 256]) -> Vec<u8> {
    plane.iter().flat_map(|&b| lut[b as usize]).collect()
}

pub struct Painter {
    canvas: Canvas,
    lut: [[u8; 3]; 256],
    pol: Pol,
    window: i64,
    period: i64,
    glow: i64,
    next: Option<i64>,
    last: i64,
    plane: Vec<u8>,
}

impl Painter {
    pub fn new(geometry: (u16, u16), theme: &Theme, pol: Pol, window_us: i64, period_us: i64, afterglow: bool) -> Result<Painter, String> {
        if window_us < 1 || period_us < 1 {
            return Err("the window and the frame period must be at least 1 us".into());
        }
        let glow = if afterglow && window_us < period_us { period_us - window_us } else { 0 };
        Ok(Painter { canvas: Canvas::new(geometry), lut: theme.lut(0), pol, window: window_us, period: period_us, glow, next: None, last: NEVER, plane: vec![0; SIZE * SIZE] })
    }

    pub fn out_of_range(&self) -> u64 {
        self.canvas.out_of_range
    }

    pub fn frame_at(&mut self, t: i64) -> Vec<u8> {
        self.canvas.polarity(self.pol, t, self.window, self.glow, &mut self.plane);
        rgb(&self.plane, &self.lut)
    }

    pub fn feed(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64], max_frames: usize, frames: &mut Vec<(i64, Vec<u8>)>) -> usize {
        let mut i = 0;
        while i < t.len() {
            let next = *self.next.get_or_insert(t[i] + self.period);
            if t[i] > next {
                if frames.len() >= max_frames {
                    return i;
                }
                let f = self.frame_at(next);
                frames.push((next, f));
                self.next = Some(next + self.period);
                continue;
            }
            self.canvas.push(x[i], y[i], p[i], t[i]);
            self.last = self.last.max(t[i]);
            i += 1;
        }
        i
    }

    pub fn finish(&mut self) -> Option<(i64, Vec<u8>)> {
        let next = self.next.take()?;
        let t = next.min(self.last);
        Some((t, self.frame_at(t)))
    }
}

pub fn png(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header().map_err(|e| e.to_string())?;
        wr.write_image_data(rgb).map_err(|e| e.to_string())?;
        wr.finish().map_err(|e| e.to_string())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_okabe_table_matches_the_browser_colours() {
        let lut = Theme::named("okabe").unwrap().lut(0);
        assert_eq!(lut[0], [0x0A, 0x0B, 0x0C]);
        assert_eq!(lut[127 | 128], [0x56, 0xB4, 0xE9]);
        assert_eq!(lut[127], [0xE6, 0x9F, 0x00]);
    }

    #[test]
    fn a_painter_lights_the_window_and_fades_the_rest_of_the_period() {
        let mut p = Painter::new((320, 320), &Theme::named("okabe").unwrap(), Pol::Both, 10_000, 40_000, true).unwrap();
        let mut frames = Vec::new();
        let used = p.feed(&[5, 4, 6, 7], &[5, 5, 5, 5], &[1, 1, 0, 1], &[0, 5_000, 39_000, 70_000], usize::MAX, &mut frames);
        assert_eq!(used, 4);
        assert_eq!(frames.len(), 1);
        let (t, f) = &frames[0];
        assert_eq!(*t, 40_000);
        let px = |x: usize| [f[(5 * SIZE + x) * 3], f[(5 * SIZE + x) * 3 + 1], f[(5 * SIZE + x) * 3 + 2]];
        assert_eq!(px(6), [0xE6, 0x9F, 0x00]);
        assert_eq!(px(5), [0x0A, 0x0B, 0x0C]);
        assert_ne!(px(4), [0x0A, 0x0B, 0x0C]);
        assert_ne!(px(4), [0x56, 0xB4, 0xE9]);
        assert_eq!(px(7), [0x0A, 0x0B, 0x0C]);
        assert_eq!(p.finish().unwrap().0, 70_000);
    }

    #[test]
    fn a_large_sensor_is_shrunk_and_centred_like_studio() {
        assert_eq!(Fit::new(1280, 720), Fit { f: 4, ox: 0, oy: 70 });
        assert_eq!(Fit::new(640, 480), Fit { f: 2, ox: 0, oy: 40 });
        assert_eq!(Fit::new(320, 320), Fit { f: 1, ox: 0, oy: 0 });
    }
}
