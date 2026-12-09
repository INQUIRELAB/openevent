//! Checked book examples supply observations while ordinary examples keep real clocks and storage.
#![allow(dead_code)]
use std::{fs::File, io, sync::{Arc, Mutex}, time::{Duration, Instant}};
#[derive(Clone)]
pub struct Clock(Arc<Mutex<Instant>>);
impl Default for Clock { fn default() -> Self { Self(Arc::new(Mutex::new(Instant::now()))) } }
impl Clock {
    pub fn now(&self) -> Instant { *self.0.lock().unwrap() }
    pub fn advance(&self, by: Duration) { *self.0.lock().unwrap() += by; }
    pub fn reader(&self) -> Arc<dyn Fn() -> Instant + Send + Sync> { let c=self.clone(); Arc::new(move || c.now()) }
    pub fn install(&self, builder: &mut unievent_session::Builder) {
        #[cfg(feature = "test-seams")]
        builder.clock(self.reader());
        #[cfg(not(feature = "test-seams"))]
        let _ = builder;
    }
}
pub fn freeze(builder: &mut unievent_session::Builder) { Clock::default().install(builder); }
#[cfg(feature = "test-seams")]
pub fn runtime() -> unievent_record::seam::RuntimeGuard { unievent_record::seam::deterministic() }
#[cfg(not(feature = "test-seams"))]
pub fn runtime() {}
pub fn elapsed(start: Instant) -> Duration {
    #[cfg(feature = "test-seams")]
    { let _=start; Duration::ZERO }
    #[cfg(not(feature = "test-seams"))]
    start.elapsed()
}
pub struct Probe<P> { inner: P, bytes: u64 }
pub fn probe<P: unievent_record::Probe>(inner:P) -> Probe<P> { Probe { inner, bytes:0 } }
impl<P: unievent_record::Probe> unievent_record::Probe for Probe<P> {
    fn write_all(&mut self,b:&[u8])->io::Result<()> { self.inner.write_all(b)?; self.bytes+=b.len() as u64; Ok(()) }
    fn sync_data(&mut self)->io::Result<()> { self.inner.sync_data() }
    fn elapsed(&self,start:Instant)->Duration {
        #[cfg(feature="test-seams")]
        { let _=start; Duration::from_secs_f64(self.bytes as f64/(512u64<<20) as f64) }
        #[cfg(not(feature="test-seams"))]
        self.inner.elapsed(start)
    }
}
pub struct Storage<S>(S);
impl<S> Storage<S> { pub fn into_inner(self)->S { self.0 } }
pub fn storage<S: unievent_record::Storage>(inner:S)->Storage<S> { Storage(inner) }
impl<S: unievent_record::Storage> unievent_record::Storage for Storage<S> {
    fn write_all(&mut self,b:&[u8])->io::Result<()> { self.0.write_all(b) }
    fn sync_data(&mut self)->io::Result<()> { self.0.sync_data() }
    fn create_index_spool(&self)->io::Result<File> { self.0.create_index_spool() }
    fn write_elapsed(&self,start:Instant)->Duration {
        #[cfg(feature="test-seams")] { let _=start; Duration::ZERO }
        #[cfg(not(feature="test-seams"))] self.0.write_elapsed(start)
    }
    fn sync_elapsed(&self,start:Instant)->Duration {
        #[cfg(feature="test-seams")] { let _=start; Duration::ZERO }
        #[cfg(not(feature="test-seams"))] self.0.sync_elapsed(start)
    }
}
#[cfg(feature="test-seams")]
pub struct Completed<B>(B, Option<std::sync::mpsc::Sender<()>>);
#[cfg(feature="test-seams")]
pub fn completed<B: unievent_backend::Backend<'static>>(backend:B)->(Completed<B>,std::sync::mpsc::Receiver<()>) {
    let(tx,rx)=std::sync::mpsc::channel(); (Completed(backend,Some(tx)),rx)
}
#[cfg(feature="test-seams")]
impl<B: unievent_backend::Backend<'static>> unievent_backend::Backend<'static> for Completed<B> {
    fn contract(&self)->unievent_contract::BackendContract<'static> { self.0.contract() }
    fn control(&self)->Arc<dyn unievent_backend::Control> { self.0.control() }
    fn stop(&mut self) { self.0.stop(); }
    fn restart(&mut self)->io::Result<()> { self.0.restart() }
    fn poll(&mut self,deadline:Instant)->io::Result<unievent_backend::Poll<'_>> { self.0.poll(deadline) }
}
#[cfg(feature="test-seams")]
impl<B> Drop for Completed<B> { fn drop(&mut self) { if let Some(done)=self.1.take() { let _=done.send(()); } } }

#[cfg(feature="test-seams")]
pub struct Acknowledged<B> { inner:B, next:std::sync::mpsc::Receiver<()>, waiting:bool }
#[cfg(feature="test-seams")]
pub fn acknowledged<B: unievent_backend::Backend<'static>>(inner:B)->(Acknowledged<B>,std::sync::mpsc::SyncSender<()>) {
    let(next,ready)=std::sync::mpsc::sync_channel(1);
    (Acknowledged { inner,next:ready,waiting:false },next)
}
#[cfg(feature="test-seams")]
impl<B: unievent_backend::Backend<'static>> unievent_backend::Backend<'static> for Acknowledged<B> {
    fn contract(&self)->unievent_contract::BackendContract<'static> { self.inner.contract() }
    fn control(&self)->Arc<dyn unievent_backend::Control> { self.inner.control() }
    fn stop(&mut self) { self.inner.stop(); }
    fn restart(&mut self)->io::Result<()> { self.inner.restart() }
    fn poll(&mut self,deadline:Instant)->io::Result<unievent_backend::Poll<'_>> {
        if self.waiting {
            self.next.recv().map_err(|_|io::Error::new(io::ErrorKind::BrokenPipe,"consumer acknowledgement ended"))?;
            self.waiting=false;
        }
        let item=self.inner.poll(deadline)?;
        // The session deliberately consumes bare heartbeats internally, so they have no view acknowledgement.
        self.waiting=match &item {
            unievent_backend::Poll::Packet(p)=>!(matches!(p.record,unievent_contract::Record::Progress(unievent_contract::Progress::Heartbeat)) && p.evidence.is_empty() && p.extensions.is_empty()),
            _=>false,
        };
        Ok(item)
    }
}
