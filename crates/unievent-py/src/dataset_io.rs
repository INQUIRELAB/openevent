//! Registration of dataset event lists in the existing Python Recording/Events/stream path.
use crate::reader::{Info,Kind,Opening,Recording};
use crate::buf::{Buf,ChunkData,Cols,Layout};
use crate::sinks::{OutSink,Trig};
use crate::source::ChunkSource;
use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use std::sync::{Arc,Mutex};
use unievent_datasets::Options;
use unievent_evidence::LossLedger;
use unievent_core::Sink;

pub(crate) fn opener_error(e:unievent_open::OpenError,path:&str)->String {
    match e {unievent_open::OpenError::Io(e)=>crate::io_message(e,path),unievent_open::OpenError::Message(m)=>m}
}

fn handles(path:&str,format:Option<&str>)->Result<bool,String> {
    if format.is_some_and(|f|!unievent_open::known_format(f)) {return Ok(false);}
    Ok(unievent_open::detect(path,format).map_err(|e|opener_error(e,path))?.takes_dataset_options())
}

/// Open any supported recording. Headerless ATIS requires an explicit format; plain Nx4 arrays require columns.
/// Geometry is required when the file has no sensor size. Dataset times retain their stored origin.
/// `convention` (AEDAT2 DVS128 only) is `"jaer"` (default: x = 127 - stored x, p = 1 - stored bit) or `"raw"` (the stored bits).
/// `timestamp_unit="ns"` keeps ROS nanoseconds exactly, and MVSEC HDF5 float seconds as the integer nanosecond that
/// reproduces each stored value; the default microseconds refuse times they cannot hold exactly.
/// An event outside the geometry is dropped and counted on the ledger (Decode, OutOfGeometry); `strict_geometry=True` refuses the file.
#[pyfunction]
#[pyo3(name="open", signature=(path, *, format=None, stream=None, time_base="first", chunk_bytes=262_144, archive_mode="point_in_time", geometry=None, columns=None, chip=None, convention=None, time_unit=None, timestamp_unit=None, drop_columns=None, archive_cache_bytes=crate::archive::CACHE_BYTES, strict_geometry=false))]
#[allow(clippy::too_many_arguments)]
pub fn open_recording(py:Python<'_>,path:&str,format:Option<&str>,stream:Option<&str>,time_base:&str,chunk_bytes:usize,archive_mode:&str,geometry:Option<(u16,u16)>,columns:Option<&str>,chip:Option<&str>,convention:Option<&str>,time_unit:Option<&str>,timestamp_unit:Option<&str>,drop_columns:Option<Vec<String>>,archive_cache_bytes:u64,strict_geometry:bool)->PyResult<Recording> {
    let detected=match format {None=>Some(py.detach(||crate::signals::run(||unievent_open::detect(path,None)))?.map_err(|e|crate::read_error(opener_error(e,path)))?),Some(_)=>None};
    let dataset=match detected {Some(k)=>k.takes_dataset_options(),None=>py.detach(||handles(path,format)).map_err(crate::read_error)?};
    if !dataset {
        let raw=match detected {Some(k)=>k==unievent_open::Kind::Raw,None=>format.and_then(unievent_open::parse_format)==Some(unievent_open::Kind::Raw)};
        if (geometry.is_some() && !raw) || columns.is_some() || chip.is_some() || convention.is_some() || time_unit.is_some() || timestamp_unit.is_some() || drop_columns.is_some() || strict_geometry {
            return Err(PyValueError::new_err(crate::io_error::with_hint("geometry, columns, chip, convention, time_unit, timestamp_unit, drop_columns and strict_geometry apply to dataset readers (geometry also to a RAW file whose header lacks it)".into())));
        }
        let assume=unievent_raw::Assume::named(format,geometry);
        if let Some(k)=detected {return crate::reader::open_known(py,path,crate::reader::kind_of(k),stream,time_base,chunk_bytes,archive_mode,archive_cache_bytes,assume);}
        return crate::reader::open_assuming(py,path,format,stream,time_base,chunk_bytes,archive_mode,archive_cache_bytes,assume);
    }
    crate::archive::check_mode(archive_mode)?;
    let tb=crate::reader::parse_time_base(time_base)?;
    if chunk_bytes<64 {return Err(PyValueError::new_err("chunk_bytes must be at least 64"));}
    let format=format.map(str::to_ascii_lowercase).filter(|s|!matches!(s.as_str(),"aedat"|"h5"|"hdf5"));
    let options=Options {format,geometry,columns:columns.map(str::to_string),chip:chip.map(str::to_string),convention:convention.map(str::to_string),stream:stream.map(str::to_string),time_unit:time_unit.map(str::to_string),timestamp_unit:timestamp_unit.map(str::to_string),max_events:None,drop_columns,strict_geometry};
    let mode=serde_json::to_string(&options).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let (info,decoded)=py.detach(||probe(path,&mode)).map_err(crate::read_error)?;
    let geometry=info.geometry.ok_or_else(||crate::read_error("dataset geometry missing"))?;
    let decoded=decoded.map(|rd|Arc::new(Mutex::new(Some(rd))));
    let ns=options.timestamp_unit.as_deref()==Some("ns");
    Ok(Recording {open:Opening {path:path.into(),kind:Kind::Dataset,stream:stream.map(str::to_string),tb,chunk_bytes,geometry,mode,count_slice:None,decoded,ns,aedat:None,archive:None,assume:Default::default()},info,last:Arc::new(Mutex::new(None))})
}

/// HDF5 is probed without decoding events. Other dataset containers decode once here; that decode is returned for the first read.
pub(crate) fn probe(path:&str,mode:&str)->Result<(Info,Option<unievent_datasets::Recording>),String> {
    let options:Options=serde_json::from_str(mode).map_err(|e|e.to_string())?;
    let (mut rd,complete)=unievent_open::dataset_probe(path,options).map_err(|e|opener_error(e,path))?;
    let info=Info {kind:Kind::Dataset,format:rd.format.clone(),geometry:Some((rd.events.geometry.width,rd.events.geometry.height)),header:std::mem::take(&mut rd.header),file_size:rd.file_size,streams:Vec::new(),stream:None,aedat:None,archive:None};
    Ok((info,complete.then_some(rd)))
}

pub(crate) enum Live { Aedat2(unievent_datasets::Aedat2Stream), Hdf5(unievent_datasets::Hdf5Stream) }
impl Live {
    fn geometry(&self)->Option<unievent_core::Geometry> {match self {Live::Aedat2(l)=>l.geometry(),Live::Hdf5(l)=>l.geometry()}}
    fn ledger(&self)->LossLedger {match self {Live::Aedat2(l)=>l.ledger(),Live::Hdf5(l)=>l.ledger()}}
    fn file_size(&self)->u64 {match self {Live::Aedat2(l)=>l.file_size(),Live::Hdf5(l)=>l.file_size()}}
    fn records_left(&self)->u64 {match self {Live::Aedat2(l)=>l.records_left(),Live::Hdf5(l)=>l.records_left()}}
    fn next(&mut self,n:usize)->Result<Option<(Vec<u16>,Vec<u16>,Vec<u8>,Vec<i64>)>,String> {match self {Live::Aedat2(l)=>l.next(n),Live::Hdf5(l)=>l.next(n)}}
    fn finish(self)->Result<unievent_datasets::Recording,String> {match self {Live::Aedat2(l)=>l.finish(),Live::Hdf5(l)=>l.finish()}}
}

pub(crate) struct DatasetSrc<O:OutSink> { rd:unievent_datasets::Recording, pos:usize, out:O, live:Option<Live>, path:String, options:Options }
impl<O:OutSink> DatasetSrc<O> {
    pub(crate) fn open(path:&str,mode:&str,decoded:Option<&Mutex<Option<unievent_datasets::Recording>>>)->Result<Self,String> {
        let cached=decoded.and_then(|d|d.lock().unwrap_or_else(|e|e.into_inner()).take());
        let options=serde_json::from_str::<Options>(mode).map_err(|e|e.to_string())?;
        if cached.is_none() && !unievent_open::registered(path,options.format.as_deref()).map_err(|e|opener_error(e,path))? {
            let live=match unievent_datasets::aedat2_stream(path,options.clone())? {Some(l)=>Some(Live::Aedat2(l)),None=>unievent_datasets::hdf5_stream(path,options.clone())?.map(Live::Hdf5)};
            if let Some(live)=live {
                let g=live.geometry().ok_or("missing geometry")?;
                let rd=unievent_datasets::Recording {events:unievent_stream::EventBatch::new(g),ledger:live.ledger(),format:String::new(),header:Vec::new(),file_size:live.file_size(),time_unit:"us",time_regressions:0};
                return Ok(Self{rd,pos:0,out:O::create((g.width,g.height),65536),live:Some(live),path:path.into(),options});
            }
        }
        let rd=match cached {Some(rd)=>rd,None=>unievent_open::dataset_open(path,options.clone()).map_err(|e|opener_error(e,path))?};
        let g=(rd.events.geometry.width,rd.events.geometry.height);
        Ok(Self{rd,pos:0,out:O::create(g,65536),live:None,path:path.into(),options})
    }

    fn live_next(&mut self,n:usize)->Result<Option<(Vec<u16>,Vec<u16>,Vec<u8>,Vec<i64>)>,String> {
        let Some(live)=self.live.as_mut() else {return Ok(None)};
        if let Some(c)=live.next(n)? {
            if self.pos==0 && !c.3.is_empty() {self.out.clock_epoch(EPOCH,c.3[0]);}
            self.pos+=c.3.len();
            return Ok(Some(c));
        }
        self.rd=self.live.take().expect("live AEDAT2 read").finish()?;
        self.pos=0;
        Ok(None)
    }
}

const EPOCH:unievent_core::ClockEpoch=unievent_core::ClockEpoch {id:unievent_core::ClockEpochId(1),tick_hz:1_000_000,opening:unievent_core::Opening::Start};

impl<O:OutSink> ChunkSource for DatasetSrc<O> {
    fn next(&mut self)->Result<Option<ChunkData>,String> {
        if self.live.is_some() {
            if let (true,Some(Live::Hdf5(l)))=(self.pos>0,self.live.as_mut()) {
                if l.records_left()>0 {
                    let got=match self.out.cd_spare(l.span(65536)) {Some(mut spare)=>l.next_into(65536,&mut spare)?,None=>None};
                    if let Some(k)=got {self.pos+=k;self.out.flush();return Ok(Some(self.out.take(65536)));}
                }
            }
            return Ok(match self.live_next(65536)? {
                Some((x,y,p,t)) => {self.out.cd_columns(&x,&y,&p,&t); self.out.flush(); Some(self.out.take(65536))}
                None => None,
            });
        }
        if self.pos==self.rd.events.len() {return Ok(None);}
        if self.pos==0 {if let Some(epoch)=self.rd.events.epoch_at(0) {self.out.clock_epoch(epoch,self.rd.events.t()[0]);}}
        let end=(self.pos+65536).min(self.rd.events.len()); let r=self.pos..end;
        self.out.cd_columns(&self.rd.events.x()[r.clone()],&self.rd.events.y()[r.clone()],&self.rd.events.p()[r.clone()],&self.rd.events.t()[r]);
        self.out.flush(); self.pos=end; Ok(Some(self.out.take(65536)))
    }
    /// The whole recording in one owner: columns move without a copy; structured records are written once.
    fn read_all(&mut self,layout:Layout,geometry:(u16,u16))->Result<ChunkData,String> {
        if self.pos==0 && matches!(self.live,Some(Live::Hdf5(_))) {
            self.live=None;
            self.rd=unievent_open::dataset_open(&self.path,self.options.clone()).map_err(|e|opener_error(e,&self.path))?;
        }
        if let Some(live)=&self.live {
            let n=live.records_left() as usize;
            let mut out=O::create_whole(geometry,0);
            out.reserve_whole_hint(n);
            let (mut x,mut y,mut p,mut t)=(Vec::new(),Vec::new(),Vec::new(),Vec::new());
            if layout==Layout::Soa {x.reserve_exact(n);y.reserve_exact(n);p.reserve_exact(n);t.reserve_exact(n);}
            let mut started=self.pos!=0;
            while let Some((cx,cy,cp,ct))=self.live_next(1<<20)? {
                if layout==Layout::Soa {x.extend_from_slice(&cx);y.extend_from_slice(&cy);p.extend_from_slice(&cp);t.extend_from_slice(&ct);continue;}
                if !started && !ct.is_empty() {out.clock_epoch(EPOCH,ct[0]);started=true;}
                out.cd_columns(&cx,&cy,&cp,&ct);
            }
            let mono=self.rd.time_regressions==0;
            if layout==Layout::Soa {
                return Ok(ChunkData {cols:Cols::Soa {x:Buf::owned(x),y:Buf::owned(y),p:Buf::owned(p),t:Buf::owned(t)},mono,geometry});
            }
            out.flush();
            return Ok(out.take(0));
        }
        let g=self.rd.events.geometry;
        let events=std::mem::replace(&mut self.rd.events,unievent_stream::EventBatch::new(g));
        self.pos=0;
        let mono=self.rd.time_regressions==0;
        if layout==Layout::Soa {
            let (x,y,t,p)=events.into_columns();
            use crate::buf::{u16_pool,u8_pool,i64_pool};
            return Ok(ChunkData {cols:Cols::Soa {x:Buf::pooled(x,u16_pool()),y:Buf::pooled(y,u16_pool()),p:Buf::pooled(p,u8_pool()),t:Buf::pooled(t,i64_pool())},mono,geometry});
        }
        let mut out=O::create_whole(geometry,0);
        out.reserve_whole_hint(events.len());
        if let (Some(epoch),Some(&t))=(events.epoch_at(0),events.t().first()) {out.clock_epoch(epoch,t);}
        out.cd_columns(events.x(),events.y(),events.p(),events.t());
        out.flush();
        let (x,y,t,p)=events.into_columns();
        crate::buf::u16_pool().give(x);crate::buf::u16_pool().give(y);crate::buf::u8_pool().give(p);crate::buf::i64_pool().give(t);
        Ok(out.take(0))
    }
    fn ledger(&self)->Option<LossLedger> {Some(self.live.as_ref().map_or_else(||self.rd.ledger.clone(),|l|l.ledger()))}
    fn bytes_read(&self)->u64 {self.rd.file_size}
    fn take_triggers(&mut self)->Vec<Trig> {Vec::new()}
    fn cancel(&mut self)->Option<LossLedger> {
        let mut l=self.live.as_ref().map_or_else(||self.rd.ledger.clone(),|l|l.ledger());
        let left=self.live.take().map_or(self.rd.events.len()-self.pos,|l|l.records_left() as usize);
        if left>0 {l.record(unievent_evidence::Stage::Decode,unievent_evidence::Cause::IntentionalFilter,0,0,unievent_core::count::Count::exact(unievent_core::count::Unit::Events,left as u64),None);}
        self.pos=self.rd.events.len();Some(l)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_cut_prophesee_hdf5_file_stays_on_the_ecf_reader() {
        let tiny=std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"),"/../unievent-hdf5/fixtures/tiny_1.hdf5")).unwrap();
        for keep in [48,200,1000] {
            let path=std::env::temp_dir().join(format!("event-vision-sdk-cut-ecf-{}-{keep}.hdf5",std::process::id()));
            std::fs::write(&path,&tiny[..keep]).unwrap();
            let routed=super::handles(path.to_str().unwrap(),None);
            std::fs::remove_file(&path).unwrap();
            assert_eq!(routed,Ok(false),"keep {keep}: a cut Prophesee HDF5 file must report its damage, not go to the libhdf5 dataset reader");
        }
    }
}
