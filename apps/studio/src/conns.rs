//! A cap on the connections Studio keeps open. Every TCP connection holds one slot from accept to close, a WebSocket
//! session and a slow download included, so idle clients cannot run the process out of file descriptors (which would
//! stop the recorder and the camera from reopening their files). A client that arrives with all slots taken is told
//! "busy" and closed at once.

use axum::serve::Listener;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// What a refused client reads before the connection closes.
const BUSY: &[u8] = b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Type: text/plain\r\nRetry-After: 5\r\nContent-Length: 40\r\n\r\nStudio has too many connections open.\r\n\r\n";

pub struct Capped {
    inner: TcpListener,
    slots: Arc<Semaphore>,
    max: usize,
    last_log: AtomicU64,
}

impl Capped {
    pub fn new(inner: TcpListener, max: usize) -> Capped {
        Capped { inner, slots: Arc::new(Semaphore::new(max)), max, last_log: AtomicU64::new(0) }
    }
}

/// An accepted connection and the slot it holds until it is dropped.
pub struct Held<I = TcpStream> {
    io: I,
    _slot: OwnedSemaphorePermit,
}

impl<I: AsyncRead + Unpin> AsyncRead for Held<I> {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_read(cx, buf)
    }
}

impl<I: AsyncWrite + Unpin> AsyncWrite for Held<I> {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.io).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &[io::IoSlice<'_>]) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.io).poll_write_vectored(cx, bufs)
    }
    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }
}

impl Listener for Capped {
    type Io = Held;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Held, SocketAddr) {
        loop {
            let (io, addr) = Listener::accept(&mut self.inner).await;
            match self.slots.clone().try_acquire_owned() {
                Ok(slot) => return (Held { io, _slot: slot }, addr),
                Err(_) => {
                    let _ = io.try_write(BUSY);
                    let now = crate::engine::unix_ms();
                    let last = self.last_log.load(Relaxed);
                    if now.saturating_sub(last) >= 60_000 && self.last_log.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
                        eprintln!("{} refused a connection from {addr}: {} connections are open", crate::engine::now_utc(), self.max);
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn reply(s: &mut TcpStream) -> String {
        s.write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await.unwrap();
        let mut raw = Vec::new();
        let _ = s.read_to_end(&mut raw).await;
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// M3: 64 idle clients must not be able to take every descriptor. With a cap of 3, the fourth client is refused
    /// at once, and a slot comes back when a client closes.
    #[test]
    fn connections_past_the_cap_are_refused_and_a_slot_returns_when_one_closes() {
        tokio::runtime::Builder::new_current_thread().enable_all().start_paused(true).build().unwrap().block_on(async {
            // Real TCP may wait while all other tasks are idle. Keep one task ready so Tokio cannot
            // auto-advance the paused header deadline while these keep-alive clients hold their slots.
            let clock_guard = tokio::spawn(async { loop { tokio::task::yield_now().await; } });
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let router = axum::Router::new().route("/healthz", axum::routing::get(|| async { "ok" }));
            let capped = Capped::new(listener, 3);
            let slots = capped.slots.clone();
            let server = tokio::spawn(async move { serve(capped, router).await.unwrap(); });
            // three idle clients take the three slots (each is known to be served once it answers a request)
            let mut idle = Vec::new();
            for _ in 0..3 {
                let mut s = TcpStream::connect(addr).await.unwrap();
                s.write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n").await.unwrap();
                let mut got = [0u8; 12];
                s.read_exact(&mut got).await.unwrap();
                assert!(got.starts_with(b"HTTP/1.1 200"), "{:?}", String::from_utf8_lossy(&got));
                idle.push(s);
            }
            let mut fourth = TcpStream::connect(addr).await.unwrap();
            let mut raw = Vec::new();
            let _ = fourth.read_to_end(&mut raw).await;
            let refused = String::from_utf8_lossy(&raw).into_owned();
            assert!(refused.starts_with("HTTP/1.1 503"), "the fourth client was served: {refused:?}");
            // closing one idle client frees its slot; the server notices the close and a new client is served
            drop(idle.pop());
            // Acquiring a permit observes that the server dropped the closed connection.
            let returned = slots.acquire().await.unwrap();
            drop(returned);
            let mut s = TcpStream::connect(addr).await.unwrap();
            let served = reply(&mut s).await;
            assert!(served.starts_with("HTTP/1.1 200"), "no slot came back: {served:?}");
            server.abort();
            clock_guard.abort();
        });
    }
}


/// Bound the time a plain HTTP client can occupy a slot without finishing its headers.
/// Hyper applies this deadline to every request, including requests on a keep-alive connection.
const HEADER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

async fn connection<I>(io: I, router: axum::Router) -> Result<(), hyper::Error>
where I: AsyncRead + AsyncWrite + Unpin + Send + 'static {
    let mut http = hyper::server::conn::http1::Builder::new();
    http.timer(hyper_util::rt::TokioTimer::new());
    http.header_read_timeout(HEADER_TIMEOUT);
    http.serve_connection(hyper_util::rt::TokioIo::new(io), hyper_util::service::TowerToHyperService::new(router))
        .with_upgrades().await
}

pub async fn serve(mut listener: Capped, router: axum::Router) -> io::Result<()> {
    loop {
        let (io, _) = listener.accept().await;
        let router = router.clone();
        tokio::spawn(async move { let _ = connection(io, router).await; });
    }
}

#[cfg(test)]
mod header_tests {
    use super::*;
    macro_rules! poll {
        ($future:expr) => {
            std::future::poll_fn(|cx| Poll::Ready(std::future::Future::poll(Pin::new($future), cx))).await
        };
    }
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test(start_paused = true)]
    async fn today_idle_http_header_timeout_releases_the_connection_slot() {
        for prefix in [&b""[..], &b"GET / HTTP/1.1\r\nHost:"[..]] {
            let slots = Arc::new(Semaphore::new(1));
            let slot = slots.clone().acquire_owned().await.unwrap();
            let (mut client, io) = tokio::io::duplex(4096);
            client.write_all(prefix).await.unwrap();
            let mut task = Box::pin(connection(Held { io, _slot: slot }, axum::Router::new()));
            assert!(poll!(&mut task).is_pending());
            tokio::time::advance(HEADER_TIMEOUT).await;
            let ended = poll!(&mut task);
            assert!(matches!(ended, Poll::Ready(Err(_))), "IDLE_HTTP_HEADERS_MUST_RELEASE_SLOT: {ended:?}");
            drop(task);
            assert_eq!(slots.available_permits(), 1);
            let mut byte = [0];
            assert_eq!(client.read(&mut byte).await.unwrap(), 0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn today_keepalive_http_header_timeout_releases_the_connection_slot() {
        let slots = Arc::new(Semaphore::new(1));
        let slot = slots.clone().acquire_owned().await.unwrap();
        let (mut client, io) = tokio::io::duplex(4096);
        let router = axum::Router::new().route("/", axum::routing::get(|| async { "ok" }));
        client.write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n").await.unwrap();
        let mut task = Box::pin(connection(Held { io, _slot: slot }, router));
        assert!(poll!(&mut task).is_pending());
        let mut response = [0; 512];
        let n = client.read(&mut response).await.unwrap();
        assert!(response[..n].starts_with(b"HTTP/1.1 200"));
        tokio::time::advance(HEADER_TIMEOUT).await;
        let ended = poll!(&mut task);
        assert!(matches!(ended, Poll::Ready(Err(_))), "KEEPALIVE_HTTP_HEADERS_MUST_RELEASE_SLOT: {ended:?}");
        drop(task);
        assert_eq!(slots.available_permits(), 1);
    }
}
