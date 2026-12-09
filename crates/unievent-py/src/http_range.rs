use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub struct ParsedUrl {
    pub host_port: String,
    pub host_hdr: String,
    pub path: String,
}

pub fn parse_http_url(url: &str) -> Result<ParsedUrl, String> {
    let rest = url.strip_prefix("http://").ok_or_else(|| format!("only http:// URLs supported, got {url}"))?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let host_port = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedUrl { host_port, host_hdr: authority.to_string(), path: path.to_string() })
}

struct Conn {
    reader: BufReader<TcpStream>,
}

pub struct HttpRangeClient {
    host_port: String,
    host_hdr: String,
    conn: Mutex<Option<Conn>>,
    pub requests: AtomicU64,
    pub index_bytes: AtomicU64,
    pub data_bytes: AtomicU64,
}

impl HttpRangeClient {
    pub fn new(host_port: String, host_hdr: String) -> Self {
        Self {
            host_port,
            host_hdr,
            conn: Mutex::new(None),
            requests: AtomicU64::new(0),
            index_bytes: AtomicU64::new(0),
            data_bytes: AtomicU64::new(0),
        }
    }

    pub fn host_port(&self) -> &str {
        &self.host_port
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.requests.load(Ordering::Relaxed),
            self.index_bytes.load(Ordering::Relaxed),
            self.data_bytes.load(Ordering::Relaxed),
        )
    }

    pub fn reset_stats(&self) {
        self.requests.store(0, Ordering::Relaxed);
        self.index_bytes.store(0, Ordering::Relaxed);
        self.data_bytes.store(0, Ordering::Relaxed);
    }

    fn connect(&self) -> Result<Conn, String> {
        let s = TcpStream::connect(&self.host_port).map_err(|e| format!("http connect {}: {e}", self.host_port))?;
        let _ = s.set_nodelay(true);
        Ok(Conn { reader: BufReader::with_capacity(64 << 10, s) })
    }

    fn do_get_into(&self, path: &str, range: Option<(u64, u64)>, dst: Option<&mut [u8]>) -> Result<Vec<u8>, String> {
        let mut guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut last_err = String::new();
        for attempt in 0..2 {
            if guard.is_none() {
                *guard = Some(self.connect()?);
            }
            let c = guard.as_mut().unwrap();
            let req = match range {
                Some((a, b)) => format!(
                    "GET {path} HTTP/1.1\r\nHost: {}\r\nRange: bytes={a}-{b}\r\nConnection: keep-alive\r\n\r\n",
                    self.host_hdr
                ),
                None => format!(
                    "GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: keep-alive\r\n\r\n",
                    self.host_hdr
                ),
            };
            if let Err(e) = c.reader.get_mut().write_all(req.as_bytes()).and_then(|_| c.reader.get_mut().flush()) {
                last_err = e.to_string();
                *guard = None;
                if attempt == 0 {
                    continue;
                }
                return Err(format!("http write {path}: {last_err}"));
            }
            let mut status_line = String::new();
            match c.reader.read_line(&mut status_line) {
                Ok(0) => {
                    *guard = None;
                    last_err = "eof on status".into();
                    if attempt == 0 {
                        continue;
                    }
                    return Err(format!("http {path}: {last_err}"));
                }
                Ok(_) => {}
                Err(e) => {
                    *guard = None;
                    last_err = e.to_string();
                    if attempt == 0 {
                        continue;
                    }
                    return Err(format!("http read {path}: {last_err}"));
                }
            }
            let code: u16 = status_line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            let mut content_len: Option<usize> = None;
            let mut close_conn = false;
            loop {
                let mut line = String::new();
                c.reader.read_line(&mut line).map_err(|e| format!("http header {path}: {e}"))?;
                let tr = line.trim();
                if tr.is_empty() {
                    break;
                }
                if let Some((k, v)) = tr.split_once(':') {
                    let kl = k.trim().to_ascii_lowercase();
                    let vl = v.trim();
                    if kl == "content-length" {
                        content_len = vl.parse::<usize>().ok();
                    } else if kl == "connection" && vl.eq_ignore_ascii_case("close") {
                        close_conn = true;
                    }
                }
            }
            if code != 200 && code != 206 {
                *guard = None;
                return Err(format!("http {path}: status {code} ({})", status_line.trim()));
            }
            let mut body = Vec::new();
            match (content_len, dst) {
                (Some(n), Some(slice)) if slice.len() == n => {
                    c.reader.read_exact(slice).map_err(|e| format!("http body {path}: {e}"))?;
                    if close_conn {
                        *guard = None;
                    }
                    return Ok(Vec::new());
                }
                (Some(n), Some(slice)) => {
                    let mut tmp = vec![0u8; n];
                    c.reader.read_exact(&mut tmp).map_err(|e| format!("http body {path}: {e}"))?;
                    if close_conn {
                        *guard = None;
                    }
                    if tmp.len() < slice.len() {
                        return Err(format!("http short range {path}: got {} want {}", tmp.len(), slice.len()));
                    }
                    slice.copy_from_slice(&tmp[..slice.len()]);
                    return Ok(Vec::new());
                }
                (Some(n), None) => {
                    body.resize(n, 0);
                    c.reader.read_exact(&mut body).map_err(|e| format!("http body {path}: {e}"))?;
                    if close_conn {
                        *guard = None;
                    }
                    return Ok(body);
                }
                (None, Some(slice)) => {
                    c.reader.read_to_end(&mut body).map_err(|e| format!("http body {path}: {e}"))?;
                    *guard = None;
                    if body.len() < slice.len() {
                        return Err(format!("http short body {path}: got {} want {}", body.len(), slice.len()));
                    }
                    slice.copy_from_slice(&body[..slice.len()]);
                    return Ok(Vec::new());
                }
                (None, None) => {
                    c.reader.read_to_end(&mut body).map_err(|e| format!("http body {path}: {e}"))?;
                    *guard = None;
                    return Ok(body);
                }
            }
        }
        Err(format!("http {path}: {last_err}"))
    }

    pub fn get_index(&self, path: &str, range: Option<(u64, u64)>) -> Result<Vec<u8>, String> {
        let out = self.do_get_into(path, range, None)?;
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.index_bytes.fetch_add(out.len() as u64, Ordering::Relaxed);
        Ok(out)
    }

    pub fn get_data_into(&self, path: &str, start: u64, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = start + dst.len() as u64 - 1;
        let _ = self.do_get_into(path, Some((start, end)), Some(dst))?;
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.data_bytes.fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    pub fn get_data(&self, path: &str, start: u64, len: usize) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; len];
        self.get_data_into(path, start, &mut out)?;
        Ok(out)
    }
}
