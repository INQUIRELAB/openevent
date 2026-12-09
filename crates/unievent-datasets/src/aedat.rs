use crate::{Builder,Options,Result,le32,take};
use unievent_core::count::{Count,Unit};
use unievent_evidence::{Cause,Stage};

const DAVIS_SENSORS:[(&str,(u16,u16));4]=[("davis240",(240,180)),("davis346",(346,260)),("davis640",(640,480)),("davis128",(128,128))];

fn control(line:&[u8])->bool {line.iter().any(|&c|c.is_ascii_control() && !matches!(c,b'\t'|b'\r'|b'\n'))}
/// AEDAT 3.1 ends its header with `#!END-HEADER`; jAER's AEDAT 2.0 writer ends it with `#End Of ASCII Header`.
fn terminator(line:&[u8], end:bool)->bool {
    let l=line.strip_suffix(b"\n").unwrap_or(line);let l=l.strip_suffix(b"\r").unwrap_or(l);
    l==b"#!END-HEADER" || (!end && l==b"#End Of ASCII Header")
}
/// Whether the run of text `#` lines at the start of `data` reaches a declared end. Every line before one is header text,
/// so the binary-boundary guard is needed only for headers that declare no end.
fn declared_end(mut data:&[u8], end:bool)->bool {
    let mut seen=0usize;
    while data.first()==Some(&b'#') && seen<1<<20 {
        let Some(n)=data.iter().position(|&c|c==b'\n') else {return false};
        let line=&data[..=n];
        if control(line) {return false;}
        if terminator(line,end) {return true;}
        seen+=n+1;data=&data[n+1..];
    }
    false
}

fn header<'a>(bytes:&'a [u8], version:&[u8], end:bool, o:&Options)->Result<(&'a [u8],String)> {
    if !bytes.starts_with(version) || !bytes.get(version.len()..).is_some_and(|tail|tail.starts_with(b"\r\n") || tail.starts_with(b"\n")) { return Err("AEDAT version header mismatch".into()); }
    let n=bytes.iter().position(|&c|c==b'\n').ok_or("truncated AEDAT header")?+1;
    let mut data=&bytes[n..];
    let mut text=bytes[..n].to_vec();
    let declared=declared_end(data,end);
    while data.first()==Some(&b'#') {
        let n=data.iter().position(|&c| c==b'\n').ok_or("truncated AEDAT header")?+1;
        if n>65536 || text.len()+n>1<<20 { return Err("AEDAT header too large".into()); }
        let ambiguous=!end && !declared && (control(&data[..n]) ||
            (!o.chip.as_deref().is_some_and(|chip|chip.eq_ignore_ascii_case("dvs128")) && o.geometry.is_some_and(|(w,h)|data.len()<8 || data.get(..8).is_some_and(|raw| {
                let a=u32::from_be_bytes(raw[..4].try_into().unwrap());
                a&0x80000400==0 && ((a>>12)&1023)<w as u32 && ((a>>22)&511)<h as u32
            }))));
        if ambiguous {
            return Err("AEDAT2 ambiguous binary/header boundary".into());
        }
        let line=take(&mut data,n)?;
        text.extend_from_slice(line);
        if terminator(line,end) { return Ok((data,String::from_utf8(text).map_err(|_|"non-UTF8 header")?)); }
    }
    if end { return Err("AEDAT3.1 missing END-HEADER".into()); }
    Ok((data,String::from_utf8(text).map_err(|_|"non-UTF8 header")?))
}

pub(crate) fn read2(bytes:&[u8],o:&Options,b:&mut Builder)->Result<()> {
    let (at,mut d)=Aedat2::head(bytes,bytes.len() as u64,o,b)?;
    let data=&bytes[at..];
    d.records(&data[..data.len()-data.len()%8],b)?;
    d.end(b);
    Ok(())
}

pub(crate) struct Aedat2 { dvs128:bool, raw:bool, dvs_only:bool, dropped:u64, latest:Option<i64>, offset:i64, wraps:u64 }

impl Aedat2 {
    pub(crate) fn head(bytes:&[u8],len:u64,o:&Options,b:&mut Builder)->Result<(usize,Aedat2)> {
    let (data,h)=header(bytes,b"#!AER-DAT2.0",false,o)?;
    let at=bytes.len()-data.len();
    let cut=(len-at as u64)%8;
    let aechip=h.lines().map(|l|l.trim_start_matches('#').trim().to_ascii_lowercase()).find(|l|l.starts_with("aechip:"));
    let chip=o.chip.as_deref().map(str::to_ascii_lowercase).or_else(|| {
        let l=aechip.as_deref()?;
        if l.contains("dvs128") {Some("dvs128".into())} else if l.contains("davis") {Some("davis".into())} else {None}
    }).ok_or("AEDAT2 address encoding not declared; pass chip='dvs128' or chip='davis'")?;
    let convention=match (chip.as_str(),o.convention.as_deref().map(str::to_ascii_lowercase).as_deref()) {
        ("dvs128",None|Some("jaer")) => Some("jaer"),
        ("dvs128",Some("raw")) => Some("raw"),
        ("dvs128",Some(c)) => return Err(format!("unsupported AEDAT2 convention {c:?}; choose jaer or raw")),
        ("davis",Some("dvs")) => Some("dvs"),
        (_,None) => None,
        (_,Some(_)) => return Err("convention applies to AEDAT2 DVS128 files (jaer or raw) and DAVIS files (dvs)".into()),
    };
    let stored=written_header(&h,b)?;
    let named=aechip.as_deref().and_then(|l|DAVIS_SENSORS.iter().find(|(name,_)|l.contains(name)));
    match chip.as_str() {
        "dvs128" => b.geometry((128,128),"DVS128 address encoding")?,
        "davis" => if let Some(g)=stored {b.geometry(g,"event_vision_sdk.geometry header")?} else if let Some((name,g))=named {b.geometry(*g,&format!("AEChip {}",name.to_ascii_uppercase()))?} else {b.require_geometry()?},
        _ => return Err(format!("unsupported AEDAT2 chip {chip:?}")),
    }
    if cut>0 {
        b.ledger.record(Stage::Io,Cause::TruncatedStream,0,cut,Count::at_least(Unit::Events,0),Some(len-cut));
    }
    b.format="AEDAT2".into(); b.header.push(("aedat.header".into(),h));
    match convention {
        Some("jaer") => {
            b.note(format!("aedat2.chip:{chip};convention:jaer;x=127-stored x, p=1-stored polarity, y as stored (jAER DVS128.java L595-598, libcaer dvs128.c L694-701)"));
            b.header.push(("aedat2.convention".into(),"jaer".into()));
        }
        Some(c) => {
            b.note(format!("aedat2.chip:{chip};convention:{c};stored coordinates and polarity"));
            b.header.push(("aedat2.convention".into(),c.into()));
        }
        None => b.note(format!("aedat2.chip:{chip};stored coordinates and polarity")),
    }
    Ok((at,Aedat2 {dvs128:chip=="dvs128",raw:convention==Some("raw"),dvs_only:convention==Some("dvs"),dropped:0,latest:None,offset:0,wraps:0}))
    }

    pub(crate) fn records(&mut self,data:&[u8],b:&mut Builder)->Result<()> {
    // jAER's int32 microsecond clock wraps after 2^31 us (35.8 min). Each stamp takes the 2^32 period nearest the
    // latest unwrapped time, so an event a little late across a wrap stays a small regression, never a second wrap.
    let (mut latest,mut offset,mut wraps)=(self.latest,self.offset,self.wraps);
    for e in data.chunks_exact(8) {
        let a=u32::from_be_bytes(e[..4].try_into().unwrap());
        let raw=i32::from_be_bytes(e[4..].try_into().unwrap()) as i64;
        let mut t=raw+offset;
        if latest.is_some_and(|m|m-t>1<<31) {offset+=1<<32;wraps+=1;t+=1<<32;}
        else if latest.is_some_and(|m|t-m>1<<31) {t-=1<<32;}
        latest=Some(latest.map_or(t,|m|m.max(t)));
        (self.latest,self.offset,self.wraps)=(latest,offset,wraps);
        let (x,y,p)=if self.dvs128 {
            if a & !0x7fff != 0 { return Err(format!("non-polarity/unknown DVS128 address {a:#x}; refusing to discard it")); }
            let (x,y,p)=(((a>>1)&127),((a>>8)&127),a&1);
            if self.raw {(x,y,p)} else {(127-x,y,1-p)}
        } else {
            if a & 0x80000400 != 0 {
                if self.dvs_only { self.dropped+=1; continue; }
                return Err(format!("non-polarity DAVIS address {a:#x}; refusing to discard it; convention='dvs' keeps only the polarity events and counts the rest"));
            }
            (((a>>12)&1023),((a>>22)&511),(a>>11)&1)
        };
        b.event(x as i64,y as i64,p as i64,t)?;
    }
    Ok(())
    }

    pub(crate) fn end(&self,b:&mut Builder) {
    b.ledger.anomaly(unievent_evidence::Stage::Decode,"aedat2_timestamp_wraps",self.wraps);
    b.note(format!("aedat2.timestamp_wraps:{};unwrapped_by_2^32_us",self.wraps));
    if self.dvs_only {
        b.ledger.anomaly(unievent_evidence::Stage::Decode,"aedat2_davis_non_polarity_records_dropped",self.dropped);
        b.note(format!("aedat2.convention:dvs;non_polarity_records_dropped:{}",self.dropped));
    }
    }
}

pub(crate) fn read3(bytes:&[u8],o:&Options,b:&mut Builder)->Result<()> {
    let (mut data,h)=header(bytes,b"#!AER-DAT3.1",true,o)?;
    if !h.lines().any(|s|s.trim()=="#Format: RAW") { return Err("AEDAT3.1 requires Format: RAW".into()); }
    let sources:Vec<_>=h.lines().filter_map(|s|s.strip_prefix("#Source ")).collect();
    if sources.is_empty() { return Err("AEDAT3.1 missing Source header".into()); }
    let source=if let Some(s)=&o.stream { s.parse::<u16>().map_err(|_|"AEDAT3 stream must be a numeric source ID")? }
        else if sources.len()==1 { sources[0].split(':').next().unwrap().parse::<u16>().map_err(|_|"bad Source ID")? }
        else { return Err(format!("multiple AEDAT3 sources {sources:?}; select stream")); };
    let desc=sources.iter().find_map(|s|s.split_once(':').filter(|(id,_)|id.parse::<u16>()==Ok(source)).map(|(_,d)|d));
    if desc.is_none() {return Err(format!("AEDAT3 source {source} not declared"));}
    let stored=written_header(&h,b)?;
    if desc.unwrap().trim()=="DVS128" { b.geometry((128,128),"AEDAT3 Source DVS128")?; }
    else if let Some(g)=stored { b.geometry(g,"event_vision_sdk.geometry header")?; }
    else { b.require_geometry()?; }
    b.format="AEDAT3.1".into(); b.header.push(("aedat.header".into(),h));
    while !data.is_empty() {
        let hd=take(&mut data,28)?;
        let ty=u16::from_le_bytes(hd[..2].try_into().unwrap());
        let src=u16::from_le_bytes(hd[2..4].try_into().unwrap());
        let (size,off,over,capacity,num,valid)=(le32(&hd[4..]),le32(&hd[8..]),le32(&hd[12..]),le32(&hd[16..]),le32(&hd[20..]),le32(&hd[24..]));
        if size<8 || off>size-4 || capacity!=num || valid>num || over>i32::MAX as u32 {
            return Err("invalid AEDAT3 packet header (size, timestamp offset, capacity/count/valid or overflow)".into());
        }
        let n=(size as usize).checked_mul(capacity as usize).ok_or("AEDAT3 packet size overflow")?;
        let packet=take(&mut data,n)?;
        if src!=source {return Err(format!("AEDAT3 source {src} encountered; multiple-source projection would discard events"));}
        if ty!=1 || size!=8 || off!=4 { return Err(format!("AEDAT3 event type {ty}, size {size}, timestamp offset {off} unsupported; refusing to discard records")); }
        let mut seen=0;
        for e in packet.chunks_exact(size as usize) {
            let a=le32(e); let t=le32(&e[off as usize..]);
            if t>i32::MAX as u32 { return Err("negative AEDAT3 timestamp".into()); }
            if a&1==0 { return Err("invalidated AEDAT3 event; lossless opener refuses filtered packets".into()); }
            seen+=1;
            b.event(((a>>17)&0x7fff) as i64,((a>>2)&0x7fff) as i64,((a>>1)&1) as i64,((over as i64)<<31)|t as i64)?;
        }
        if seen!=valid { return Err("AEDAT3 valid count does not match validity bits".into()); }
    }
    Ok(())
}

fn written_header(h:&str,b:&mut Builder)->Result<Option<(u16,u16)>> {
    let mut geometry=None;
    for line in h.lines() {
        let Some((k,v))=line.trim_end_matches('\r').trim_start_matches('#').split_once(':') else {continue};
        let (k,v)=(k.trim(),v.trim());
        if k=="event_vision_sdk.geometry" {
            let g=v.split_once('x').and_then(|(w,h)|Some((w.parse::<u16>().ok()?,h.parse::<u16>().ok()?))).ok_or_else(||format!("event_vision_sdk.geometry needs WIDTHxHEIGHT, got {v:?}"))?;
            geometry=Some(g);
        } else if k=="converted_from" || k=="input_loss_ledger" {
            b.header.push((k.to_string(),v.to_string()));
        }
    }
    Ok(geometry)
}
