//! Who may talk to Studio. Every request, and every WebSocket upgrade, passes three checks before a route runs:
//! the `Host` it was sent to must be one Studio serves, a browser's `Origin` must be that same host, and, when an
//! access key file was given, the request must carry the key.
//!
//! The Origin check is what stops a web page open in the user's browser from driving Studio: a page on another
//! site always sends its own origin, so it never matches the address Studio was reached at. The Host check stops a
//! page that points its own name at Studio's address (DNS rebinding). The key keeps other machines out.

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::net::IpAddr;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// The cookie a page keeps the key in.
pub const COOKIE: &str = "studio_key";
/// The header an API client sends the key in (`Authorization: Bearer <key>` works too).
pub const HEADER: &str = "x-studio-key";
/// The shortest key accepted.
pub const KEY_MIN: usize = 16;
/// The pages that take `?key=` on a first visit.
const PAGES: [&str; 5] = ["/", "/index.html", "/classic", "/classic/", "/basic"];

pub struct Guard {
    bind: Option<IpAddr>,
    names: Vec<String>,
    key: Option<String>,
    denied_log: AtomicU64,
}

/// Checks a key read from a file: at least [`KEY_MIN`] characters from `A-Z a-z 0-9 . _ ~ -`, so it travels in a URL,
/// a header and a cookie unchanged.
pub fn clean_key(text: &str) -> Result<String, String> {
    let k = text.trim();
    if k.len() < KEY_MIN {
        return Err(format!("the access key must have at least {KEY_MIN} characters"));
    }
    if !k.bytes().all(|b| b.is_ascii_alphanumeric() || b".-_~".contains(&b)) {
        return Err("the access key may hold only letters, digits and . - _ ~".into());
    }
    Ok(k.to_string())
}

/// This machine's host name.
pub fn system_hostname() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let mut buf = [0u8; 256];
        // SAFETY: a valid writable buffer of the stated length
        let r = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
        if r == 0 {
            let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            return String::from_utf8(buf[..n].to_vec()).ok().filter(|s| !s.is_empty());
        }
    }
    std::env::var("HOSTNAME").or_else(|_| std::env::var("COMPUTERNAME")).ok().filter(|s| !s.is_empty())
}

/// Splits `host[:port]` or `[v6][:port]` into the host and whether it is an IP literal.
fn split_authority(a: &str) -> Option<(String, Option<IpAddr>)> {
    let a = a.trim();
    if a.is_empty() || a.contains(['/', '@', ' ', '\\']) {
        return None;
    }
    let host = if let Some(rest) = a.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        if !(after.is_empty() || after.strip_prefix(':').is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))) {
            return None;
        }
        inside
    } else {
        match a.rsplit_once(':') {
            Some((h, p)) if !h.contains(':') && !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => h,
            Some((_, _)) => return None,
            None => a,
        }
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    let ip = host.parse::<IpAddr>().ok();
    Some((host, ip))
}

impl Guard {
    /// `bind` is the `--bind` value, `extra` the `--allow-host` names, `key` a checked key.
    pub fn new(bind: &str, extra: &[String], key: Option<String>) -> Guard {
        let bind_ip = bind.parse::<IpAddr>().ok();
        let mut names: Vec<String> = vec!["localhost".into()];
        if bind_ip.is_none() {
            names.push(bind.trim_end_matches('.').to_ascii_lowercase());
        }
        if let Some(h) = system_hostname() {
            let h = h.to_ascii_lowercase();
            names.push(format!("{h}.local"));
            names.push(h);
        }
        names.extend(extra.iter().map(|n| n.trim_end_matches('.').to_ascii_lowercase()));
        Guard { bind: bind_ip, names, key, denied_log: AtomicU64::new(0) }
    }

    pub fn has_key(&self) -> bool {
        self.key.is_some()
    }

    /// Whether `host` (a `Host` header value) is an address or name Studio serves: loopback, its bind address (any
    /// address when it listens on all), its machine name, `localhost`, or a name given with `--allow-host`.
    pub fn host_ok(&self, host: &str) -> bool {
        let Some((name, ip)) = split_authority(host) else { return false };
        match ip {
            Some(ip) => ip.is_loopback() || self.bind == Some(ip) || self.bind.is_some_and(|b| b.is_unspecified()),
            None => self.names.iter().any(|n| *n == name),
        }
    }

    /// Whether a request that carries `origin` may go to `host`: the origin must be a web origin whose address is the
    /// host the request was sent to.
    pub fn origin_ok(origin: &str, host: &str) -> bool {
        let origin = origin.to_ascii_lowercase();
        let Some(rest) = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://")) else { return false };
        !rest.is_empty() && rest == host.trim().to_ascii_lowercase()
    }

    fn key_matches(&self, given: &str) -> bool {
        self.key.as_ref().is_some_and(|k| ct_eq(k.as_bytes(), given.as_bytes()))
    }

    /// Whether the headers carry the key (a cookie, `X-Studio-Key`, or a bearer token).
    fn key_in(&self, h: &HeaderMap) -> bool {
        let header_key = h.get(HEADER).and_then(|v| v.to_str().ok());
        let bearer = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
        let cookie = h.get_all(header::COOKIE).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(';')).find_map(|c| c.trim().strip_prefix("studio_key="));
        [header_key, bearer, cookie].into_iter().flatten().any(|g| self.key_matches(g))
    }

    fn deny(&self, status: StatusCode, why: &str, who: &str) -> Response {
        // one line to the journal per minute, so a scan cannot fill it
        let now = crate::engine::unix_ms();
        let last = self.denied_log.load(Relaxed);
        if now.saturating_sub(last) >= 60_000 && self.denied_log.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
            eprintln!("{} refused a request ({why}): {who}", crate::engine::now_utc());
        }
        (status, [(header::CONTENT_TYPE, "text/plain; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], format!("{why}\n")).into_response()
    }
}

/// Equal without stopping at the first difference.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// The middleware every route sits behind.
pub async fn check(State(g): State<Arc<Guard>>, req: Request, next: Next) -> Response {
    let host = req.headers().get(header::HOST).and_then(|v| v.to_str().ok()).map(str::to_string);
    let Some(host) = host.filter(|h| g.host_ok(h)) else {
        return g.deny(StatusCode::FORBIDDEN, "Studio does not serve this address.", "Host");
    };
    if let Some(origin) = req.headers().get(header::ORIGIN) {
        if !origin.to_str().is_ok_and(|o| Guard::origin_ok(o, &host)) {
            return g.deny(StatusCode::FORBIDDEN, "A page from another address may not use Studio.", "Origin");
        }
    }
    if g.has_key() && !g.key_in(req.headers()) {
        if req.method() == Method::GET && PAGES.contains(&req.uri().path()) {
            let query = req.uri().query().unwrap_or("");
            let given = query.split('&').find_map(|p| p.strip_prefix("key="));
            if given.is_some_and(|k| g.key_matches(k)) {
                let rest: Vec<&str> = query.split('&').filter(|p| !p.starts_with("key=") && !p.is_empty()).collect();
                let to = if rest.is_empty() { req.uri().path().to_string() } else { format!("{}?{}", req.uri().path(), rest.join("&")) };
                let cookie = format!("{COOKIE}={}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000", g.key.as_deref().unwrap_or(""));
                let mut r = (StatusCode::SEE_OTHER, [(header::LOCATION, to), (header::CACHE_CONTROL, "no-store".to_string())]).into_response();
                if let Ok(v) = HeaderValue::from_str(&cookie) {
                    r.headers_mut().insert(header::SET_COOKIE, v);
                }
                return r;
            }
        }
        return g.deny(StatusCode::UNAUTHORIZED, "Studio needs its access key. Open the page once as /?key=<the key in the key file>, or send the X-Studio-Key header.", "key");
    }
    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard(bind: &str) -> Guard {
        Guard::new(bind, &["studio.lab".to_string()], None)
    }

    #[test]
    fn a_page_from_another_address_is_not_let_in() {
        assert!(Guard::origin_ok("http://127.0.0.1:8070", "127.0.0.1:8070"), "the page's own address");
        assert!(Guard::origin_ok("HTTP://Pi.Local:8070", "pi.local:8070"), "case does not matter");
        assert!(!Guard::origin_ok("http://evil.example", "127.0.0.1:8070"), "another site");
        assert!(!Guard::origin_ok("http://127.0.0.1:9999", "127.0.0.1:8070"), "another port on the same machine");
        assert!(!Guard::origin_ok("null", "127.0.0.1:8070"), "a sandboxed page");
        assert!(!Guard::origin_ok("file://", "127.0.0.1:8070"), "a local file");
        assert!(!Guard::origin_ok("http://127.0.0.1:8070.evil.example", "127.0.0.1:8070"), "a name that only starts with the host");
        assert!(!Guard::origin_ok("http://evil.example/127.0.0.1:8070", "127.0.0.1:8070"), "a path is not an origin");
    }

    #[test]
    fn only_addresses_studio_serves_are_accepted_as_host() {
        let local = guard("127.0.0.1");
        assert!(local.host_ok("127.0.0.1:8070") && local.host_ok("localhost:8070") && local.host_ok("LOCALHOST") && local.host_ok("[::1]:8070"));
        assert!(!local.host_ok("192.168.0.5:8070"), "an address it does not listen on");
        assert!(!local.host_ok("evil.example:8070"), "a name that points at it (DNS rebinding)");
        assert!(!local.host_ok("") && !local.host_ok("a b") && !local.host_ok("host:port"), "malformed");
        assert!(local.host_ok("studio.lab:8070") && local.host_ok("studio.lab."), "a name given with --allow-host");
        let all = guard("0.0.0.0");
        assert!(all.host_ok("192.168.0.5:8070") && all.host_ok("[fd00::1]:8070"), "any address of the machine when it listens on all");
        assert!(!all.host_ok("evil.example"), "a name still has to be served");
        let one = guard("192.168.0.5");
        assert!(one.host_ok("192.168.0.5:8070") && !one.host_ok("192.168.0.6:8070"));
    }

    #[test]
    fn keys_are_checked_for_length_and_characters() {
        assert!(clean_key("0123456789abcdef\n").is_ok(), "a trailing newline is dropped");
        assert!(clean_key("short").is_err());
        assert!(clean_key("0123456789abcdef;x").is_err(), "a character a cookie cannot carry");
        assert!(clean_key("   ").is_err());
    }

    #[test]
    fn the_key_is_found_in_a_cookie_a_header_or_a_bearer_token_and_nowhere_else() {
        let g = Guard::new("127.0.0.1", &[], Some("0123456789abcdef".into()));
        let with = |name: header::HeaderName, v: &str| {
            let mut h = HeaderMap::new();
            h.insert(name, HeaderValue::from_str(v).unwrap());
            h
        };
        assert!(g.key_in(&with(header::COOKIE, "a=b; studio_key=0123456789abcdef; c=d")));
        assert!(g.key_in(&with(header::HeaderName::from_static(HEADER), "0123456789abcdef")));
        assert!(g.key_in(&with(header::AUTHORIZATION, "Bearer 0123456789abcdef")));
        assert!(!g.key_in(&with(header::HeaderName::from_static(HEADER), "0123456789abcdeg")), "one character off");
        assert!(!g.key_in(&with(header::HeaderName::from_static(HEADER), "0123456789abcde")), "a prefix");
        assert!(!g.key_in(&HeaderMap::new()), "no key");
    }

    // ---- the running server -------------------------------------------------------------------------------------

    use crate::{router, App};
    use std::path::PathBuf;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    struct Dir(PathBuf);
    impl Dir {
        fn new() -> Dir {
            static N: AtomicU64 = AtomicU64::new(0);
            let p = crate::test_root().join(format!("studio-guard-{}-{}", std::process::id(), N.fetch_add(1, Relaxed)));
            std::fs::create_dir_all(&p).unwrap();
            Dir(p)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn app(dir: &Dir) -> App {
        let sh = crate::state::Shared::new(dir.0.clone(), true);
        let clips = crate::clips::Clips::new(sh.clone());
        let (tx, rx) = std::sync::mpsc::sync_channel(64);
        std::mem::forget(rx);
        App {
            sh,
            clips,
            trig: Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default()))),
            player: Arc::new(Mutex::new(tx)),
            file: None,
            web: None,
        }
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap()
    }

    /// The real router for `app` on a loopback port.
    async fn serve(app: App, guard: Guard) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = router(app, Arc::new(guard));
        (addr, tokio::spawn(async move { axum::serve(listener, router).await.unwrap(); }))
    }

    struct Reply {
        status: u16,
        head: String,
        body: String,
    }

    /// One request with `Connection: close`. `host` is sent as the Host header, `extra` as more headers.
    async fn http(addr: std::net::SocketAddr, method: &str, path: &str, host: &str, extra: &[(&str, &str)], body: &str) -> Reply {
        let mut r = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
        for (k, v) in extra {
            r += &format!("{k}: {v}\r\n");
        }
        r += &format!("Content-Length: {}\r\n\r\n{body}", body.len());
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(r.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).await.expect("a reply");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
        let status = head.split(' ').nth(1).and_then(|c| c.parse().ok()).expect("a status line");
        Reply { status, head: head.to_ascii_lowercase(), body: body.to_string() }
    }

    /// The status of a WebSocket upgrade request.
    async fn upgrade(addr: std::net::SocketAddr, host: &str, extra: &[(&str, &str)]) -> u16 {
        let mut r = format!("GET /ws/v1 HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n");
        for (k, v) in extra {
            r += &format!("{k}: {v}\r\n");
        }
        r += "\r\n";
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(r.as_bytes()).await.unwrap();
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            match s.read_u8().await {
                Ok(b) => head.push(b),
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&head).split(' ').nth(1).and_then(|c| c.parse().ok()).expect("a status line")
    }

    fn count_max(sh: &crate::state::Shared) -> u32 {
        crate::engine::lock(&sh.cfg).count_max
    }

    /// A page open in the user's browser on another site sends its own origin; Studio must not act on it,
    /// whether it asks over HTTP, uploads a file, or opens the WebSocket.
    #[test]
    fn a_page_from_another_site_cannot_drive_studio() {
        let dir = Dir::new();
        let app = app(&dir);
        let sh = app.sh.clone();
        runtime().block_on(async move {
            let (addr, server) = serve(app, Guard::new("127.0.0.1", &[], None)).await;
            let own = format!("127.0.0.1:{}", addr.port());
            let own_origin = format!("http://{own}");
            let state = |origin: Option<&str>, host: &str| {
                let (origin, host) = (origin.map(str::to_string), host.to_string());
                async move {
                    let extra: Vec<(&str, &str)> = origin.iter().map(|o| ("Origin", o.as_str())).collect();
                    http(addr, "GET", "/api/v1/state", &host, &extra, "").await.status
                }
            };
            assert_eq!(state(None, &own).await, 200, "a client that sends no origin");
            assert_eq!(state(Some(&own_origin), &own).await, 200, "the page's own origin");
            assert_eq!(state(Some("http://untrusted.example"), &own).await, 403, "another site reads the state");
            assert_eq!(state(None, "evil.example").await, 403, "a name that points at Studio");
            let before = count_max(&sh);
            let post = http(addr, "POST", "/api/v1/cmd", &own, &[("Origin", "http://untrusted.example"), ("Content-Type", "application/json")], r#"{"op":"render.set","args":{"count_max":3}}"#).await;
            assert_eq!(post.status, 403, "another site changes a setting");
            assert_eq!(count_max(&sh), before, "the setting did not change");
            let upload = http(addr, "POST", "/api/v1/imports?name=csrf_probe.raw", &own, &[("Origin", "http://untrusted.example"), ("Content-Type", "text/plain")], "not a recording").await;
            assert_eq!(upload.status, 403, "another site writes a file");
            assert!(!dir.0.join("imports/csrf_probe.raw").exists());
            assert_eq!(upgrade(addr, &own, &[]).await, 101, "the WebSocket without an origin");
            assert_eq!(upgrade(addr, &own, &[("Origin", &own_origin)]).await, 101, "the page's own WebSocket");
            assert_eq!(upgrade(addr, "evil.example", &[("Origin", "http://evil.example")]).await, 403, "a page that points its own name at Studio");
            assert_eq!(upgrade(addr, &own, &[("Origin", "http://evil.example")]).await, 403, "another site opens the WebSocket");
            server.abort();
        });
    }

    /// With an access key file, every request and the WebSocket need the key.
    #[test]
    fn the_access_key_is_needed_by_every_request_and_the_websocket() {
        let dir = Dir::new();
        let app = app(&dir);
        runtime().block_on(async move {
            let key = "0123456789abcdef0123";
            let (addr, server) = serve(app, Guard::new("127.0.0.1", &[], Some(key.into()))).await;
            let own = format!("127.0.0.1:{}", addr.port());
            let get = |path: &str, extra: Vec<(&'static str, String)>| {
                let (own, path) = (own.clone(), path.to_string());
                async move {
                    let extra: Vec<(&str, &str)> = extra.iter().map(|(k, v)| (*k, v.as_str())).collect();
                    http(addr, "GET", &path, &own, &extra, "").await
                }
            };
            assert_eq!(get("/healthz", vec![]).await.status, 401, "no key");
            assert_eq!(get("/api/v1/state", vec![]).await.status, 401, "no key on the API");
            assert_eq!(get("/api/v1/state?key=0123456789abcdef0123", vec![]).await.status, 401, "the key in the query counts only for the pages");
            assert_eq!(get("/api/v1/state", vec![("X-Studio-Key", "0123456789abcdef0124".into())]).await.status, 401, "a wrong key");
            assert_eq!(get("/api/v1/state", vec![("X-Studio-Key", key.into())]).await.status, 200, "the key in a header");
            assert_eq!(get("/api/v1/state", vec![("Authorization", format!("Bearer {key}"))]).await.status, 200, "the key as a bearer token");
            assert_eq!(get("/api/v1/state", vec![("Cookie", format!("studio_key={key}"))]).await.status, 200, "the key in the cookie");
            let bad = get("/?key=0123456789abcdef0124", vec![]).await;
            assert_eq!(bad.status, 401, "a wrong key in the page address");
            assert!(!bad.head.contains("set-cookie"));
            let first = get("/?key=0123456789abcdef0123", vec![]).await;
            assert_eq!(first.status, 303, "the first visit");
            assert!(first.head.contains("location: /\r\n"), "{}", first.head);
            assert!(first.head.contains("studio_key=0123456789abcdef0123") && first.head.contains("httponly") && first.head.contains("samesite=strict"), "{}", first.head);
            assert!(!first.body.contains(key));
            assert!(get("/classic?x=1&key=0123456789abcdef0123", vec![]).await.head.contains("location: /classic?x=1\r\n"), "other query parts stay");
            assert_eq!(upgrade(addr, &own, &[]).await, 401, "the WebSocket without the key");
            assert_eq!(upgrade(addr, &own, &[("Cookie", &format!("studio_key={key}"))]).await, 101, "the WebSocket with the cookie");
            assert_eq!(upgrade(addr, &own, &[("Cookie", &format!("studio_key={key}")), ("Origin", "http://evil.example")]).await, 403, "the key does not let another site in");
            server.abort();
        });
    }

    /// Without a key file nothing changes for a client that sends no foreign origin.
    #[test]
    fn without_a_key_file_requests_need_no_key() {
        let dir = Dir::new();
        let app = app(&dir);
        runtime().block_on(async move {
            let (addr, server) = serve(app, Guard::new("127.0.0.1", &[], None)).await;
            let own = format!("127.0.0.1:{}", addr.port());
            assert_eq!(http(addr, "GET", "/healthz", &own, &[], "").await.status, 200);
            assert_eq!(http(addr, "GET", "/?key=anything", &own, &[], "").await.status, 200, "a key in the address is ignored");
            server.abort();
        });
    }
}
