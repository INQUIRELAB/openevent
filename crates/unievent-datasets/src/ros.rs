//! ROS EventArray wire decoding. ROS1 bags are traversed physically, never timestamp-sorted.
use crate::{Builder,Options,Result,take,le32,micros};
use std::collections::BTreeMap;
use std::io::Read;

pub(crate) fn is_events(ty:&str)->bool {matches!(ty,"dvs_msgs/EventArray"|"dvs_msgs/msg/EventArray")}
/// A message on a topic already known to carry no events is counted, never copied (images and IMU dominate real bags).
pub(crate) fn payload(topics:&BTreeMap<u32,Topic>,id:u32,data:&[u8])->Vec<u8> {
    if topics.get(&id).is_some_and(|t|!is_events(&t.ty)) {Vec::new()} else {data.to_vec()}
}
#[derive(Clone,Debug,PartialEq)]
pub(crate) struct Topic {pub name:String,pub ty:String,pub encoding:String}
pub(crate) fn select(topics:&BTreeMap<u32,Topic>,o:&Options)->Result<String> {
    let names:std::collections::BTreeSet<_>=topics.values().filter(|t|is_events(&t.ty)).map(|t|t.name.clone()).collect();
    if let Some(s)=&o.stream {if names.contains(s){return Ok(s.clone());}}
    else if names.len()==1 {return Ok(names.into_iter().next().unwrap());}
    Err(format!("event topic absent or ambiguous; select stream; found topics {topics:?}"))
}

struct Wire<'a>{data:&'a [u8],pos:usize,cdr:bool,big:bool,ns:bool}
impl<'a> Wire<'a> {
    fn new(data:&'a [u8],cdr:bool,ns:bool)->Result<Self> {
        let mut w=Self{data,pos:0,cdr,big:false,ns};
        if cdr {let h=take(&mut w.data,4)?;if h[0]!=0 || !matches!(h[1],0|1) || h[2..]!=[0,0]{return Err("unsupported ROS2 CDR encapsulation".into());}w.big=h[1]==0;}
        Ok(w)
    }
    fn bytes(&mut self,n:usize,align:usize)->Result<&'a [u8]> {
        let pad=if self.cdr {(align-self.pos%align)%align}else{0};
        take(&mut self.data,pad)?;self.pos+=pad;
        let b=take(&mut self.data,n)?;self.pos+=n;Ok(b)
    }
    fn u32(&mut self)->Result<u32>{let big=self.big;let a=self.bytes(4,4)?.try_into().unwrap();Ok(if big{u32::from_be_bytes(a)}else{u32::from_le_bytes(a)})}
    fn u16(&mut self)->Result<u16>{let big=self.big;let a=self.bytes(2,2)?.try_into().unwrap();Ok(if big{u16::from_be_bytes(a)}else{u16::from_le_bytes(a)})}
    fn string(&mut self)->Result<()> {let n=self.u32()? as usize;let cdr=self.cdr;let s=self.bytes(n,1)?;if cdr && s.last()!=Some(&0){return Err("CDR string lacks NUL terminator".into());}Ok(())}
    fn time(&mut self)->Result<i64>{let sec=self.u32()?;let nsec=self.u32()?;if nsec>=1_000_000_000{return Err("ROS nanoseconds outside [0,1e9)".into());}let sec=if self.cdr{sec as i32 as i64}else{sec as i64};let t=sec.checked_mul(1_000_000_000).and_then(|s|s.checked_add(nsec as i64)).ok_or("ROS time overflow")?;if self.ns{Ok(t)}else{micros(t,"ns").map_err(|e|format!("{e}; open with timestamp_unit=\"ns\" to keep ROS nanoseconds exactly"))}}
}

/// The schema is fixed by dvs_msgs. Timestamp precision cannot be silently reduced.
pub(crate) fn message(data:&[u8],cdr:bool,b:&mut Builder,emit:bool)->Result<u64> {
    let ns=b.ns;
    walk(data,cdr,ns,&mut |item| match item {
        Item::Geometry(g) if emit => b.geometry(g,"ROS EventArray width/height"),
        Item::Event(x,y,p,t) if emit => b.event(x as i64,y as i64,p as i64,t),
        _ => Ok(()),
    })
}

enum Item {Geometry((u16,u16)),Event(u16,u16,u8,i64)}

fn walk(data:&[u8],cdr:bool,ns:bool,each:&mut dyn FnMut(Item)->Result<()>)->Result<u64> {
    let mut w=Wire::new(data,cdr,ns)?;
    if !cdr {w.u32()?;} // ROS1 Header.seq
    // Header time is not an event time and need not be microsecond aligned.
    w.u32()?;let nsec=w.u32()?;if nsec>=1_000_000_000{return Err("bad Header timestamp".into());}
    w.string()?;
    let h=w.u32()?;let width=w.u32()?;
    let g=(u16::try_from(width).map_err(|_|"ROS width exceeds u16")?,u16::try_from(h).map_err(|_|"ROS height exceeds u16")?);
    each(Item::Geometry(g))?;
    let n=w.u32()? as usize;
    if n>w.data.len()/13 {return Err("truncated ROS EventArray sequence".into());}
    for _ in 0..n {
        let (x,y)=(w.u16()?,w.u16()?);let t=w.time()?;let p=w.bytes(1,1)?[0];
        if p>1 || x>=g.0 || y>=g.1 {return Err("invalid ROS event coordinate or boolean".into());}
        each(Item::Event(x,y,p,t))?;
    }
    if !w.data.is_empty(){return Err(format!("ROS EventArray has {} trailing bytes",w.data.len()));}
    Ok(n as u64)
}

/// One ROS 2 `dvs_msgs/msg/EventArray` message (CDR, as a subscriber receives it) through the bag readers' decoder:
/// each event `(x, y, polarity, nanoseconds)`. Returns the message's width and height.
pub fn ros2_event_array(data:&[u8],each:&mut dyn FnMut(u16,u16,u8,i64))->Result<(u16,u16)> {
    let mut g=(0,0);
    walk(data,true,true,&mut |item| {match item {Item::Geometry(x)=>g=x,Item::Event(x,y,p,t)=>each(x,y,p,t)};Ok(())})?;
    Ok(g)
}

pub(crate) fn deliver(messages:Vec<(u32,Vec<u8>)>,topics:BTreeMap<u32,Topic>,o:&Options,b:&mut Builder)->Result<()> {
    let selected=select(&topics,o)?;
    let mut skipped=0u64;let mut other=0u64;
    for (id,data) in messages {
        let topic=topics.get(&id).ok_or_else(||format!("message references unknown connection/channel {id}"))?;
        if !is_events(&topic.ty){other+=1;continue;}
        let cdr=match topic.encoding.as_str(){"cdr"=>true,"ros1"=>false,_=>return Err(format!("unsupported EventArray encoding {:?}",topic.encoding))};
        let n=message(&data,cdr,b,topic.name==selected)?;
        if topic.name!=selected {skipped=skipped.checked_add(n).ok_or("ROS event count overflow")?;}
    }
    if skipped>0 {b.ledger.record(unievent_evidence::Stage::Decode,unievent_evidence::Cause::IntentionalFilter,0,0,unievent_core::count::Count::exact(unievent_core::count::Unit::Events,skipped),None);}
    b.note(format!("ros.topic:{selected};other_topic_events:{skipped};non_event_messages:{other}"));
    if b.geometry.is_none() {b.require_geometry()?;}
    Ok(())
}

fn string<'a>(data:&mut &'a [u8])->Result<&'a str>{let n=le32(take(data,4)?) as usize;std::str::from_utf8(take(data,n)?).map_err(|_|"non-UTF8 MCAP string".into())}
fn blob<'a>(data:&mut &'a [u8])->Result<&'a [u8]>{let n=le32(take(data,4)?) as usize;take(data,n)}
fn u64le(b:&[u8])->u64{u64::from_le_bytes(b[..8].try_into().unwrap())}
pub(crate) fn crc(expected:u32,data:&[u8])->Result<()> {if expected!=0 && crc32fast::hash(data)!=expected {Err("MCAP CRC mismatch".into())}else{Ok(())}}

pub(crate) fn mcap(bytes:&[u8],o:&Options,b:&mut Builder)->Result<()> {
    const MAGIC:&[u8]=b"\x89MCAP0\r\n";
    if !bytes.starts_with(MAGIC) || !bytes.ends_with(MAGIC) || bytes.len()<16 {return Err("truncated/missing MCAP magic".into());}
    validate_mcap_crcs(bytes)?;
    let mut schemas=BTreeMap::<u16,(String,String)>::new();let mut topics=BTreeMap::new();let mut messages=Vec::new();
    let mut footer=false;let mut ended=false;let mut header=false;
    parse_mcap(&bytes[8..bytes.len()-8],false,&mut schemas,&mut topics,&mut messages,&mut footer,&mut ended,&mut header)?;
    if !footer || !ended || !header {return Err("MCAP requires Header, DataEnd and Footer records".into());}
    b.header.extend(mcap_written_header(&bytes[8..bytes.len()-8])?);
    b.format="ROS/MCAP".into();deliver(messages,topics,o,b)
}
fn validate_mcap_crcs(bytes:&[u8])->Result<()> {
    let mut pos=8usize;let end=bytes.len()-8;let mut data_end=false;
    while pos<end {
        let hd=bytes.get(pos..pos+9).ok_or("truncated MCAP record header")?;
        let len=usize::try_from(u64le(&hd[1..])).map_err(|_|"MCAP length exceeds address space")?;
        let next=pos.checked_add(9).and_then(|p|p.checked_add(len)).filter(|&p|p<=end).ok_or("truncated MCAP record body")?;
        let body=&bytes[pos+9..next];
        if hd[0]==15 {
            if data_end || body.len()!=4 {return Err("duplicate or invalid MCAP DataEnd".into());}
            crc(le32(body),&bytes[..pos])?;data_end=true;
        }
        if hd[0]==2 {
            if body.len()!=20 || next!=end {return Err("invalid MCAP Footer extent".into());}
            let start=usize::try_from(u64le(body)).map_err(|_|"MCAP summary offset exceeds address space")?;
            let offsets=usize::try_from(u64le(&body[8..])).map_err(|_|"MCAP summary-offset index exceeds address space")?;
            if (start!=0 && !(8..=pos).contains(&start)) || (offsets!=0 && (start==0 || offsets<start || offsets>pos)) {return Err("MCAP summary offsets outside file".into());}
            let checksum=le32(&body[16..]);
            if checksum!=0 {crc(checksum,&bytes[if start==0{pos}else{start}..pos+25])?;}
        }
        pos=next;
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn parse_mcap(mut data:&[u8],nested:bool,schemas:&mut BTreeMap<u16,(String,String)>,topics:&mut BTreeMap<u32,Topic>,messages:&mut Vec<(u32,Vec<u8>)>,footer:&mut bool,ended:&mut bool,header:&mut bool)->Result<()> {
    while !data.is_empty() {
        let op=take(&mut data,1)?[0];let n=usize::try_from(u64le(take(&mut data,8)?)).map_err(|_|"MCAP record length overflow")?;
        if !nested && !*header && op!=1 {return Err("MCAP first record must be Header".into());}
        let mut rec=take(&mut data,n)?;
        match op {
            1 if !nested=>{if *header{return Err("duplicate MCAP Header".into());}string(&mut rec)?;string(&mut rec)?;*header=true;}
            2 if !nested=>{if rec.len()!=20{return Err("invalid MCAP Footer length".into());}*footer=true;rec=&[];if !data.is_empty(){return Err("MCAP Footer is not the last record".into());}}
            3=>{let id=u16::from_le_bytes(take(&mut rec,2)?.try_into().unwrap());let name=string(&mut rec)?.to_string();let encoding=string(&mut rec)?.to_string();let definition=blob(&mut rec)?;
                if is_events(&name) && (!matches!(encoding.as_str(),"ros2msg"|"ros1msg") || definition.is_empty()){return Err("EventArray MCAP schema must include a ros1msg/ros2msg definition".into());}
                let item=(name,encoding);if schemas.get(&id).is_some_and(|old|old!=&item){return Err("MCAP schema redefined".into());}schemas.insert(id,item);}
            4=>{let id=u16::from_le_bytes(take(&mut rec,2)?.try_into().unwrap()) as u32;let sid=u16::from_le_bytes(take(&mut rec,2)?.try_into().unwrap());let name=string(&mut rec)?.to_string();let encoding=string(&mut rec)?.to_string();let _metadata=blob(&mut rec)?;
                let ty=schemas.get(&sid).map_or(String::new(),|s|s.0.clone());let topic=Topic{name,encoding,ty};if topics.get(&id).is_some_and(|old|old!=&topic){return Err("MCAP channel redefined".into());}topics.insert(id,topic);}
            5=>{if *ended && !nested{return Err("message after MCAP DataEnd".into());}let id=u16::from_le_bytes(take(&mut rec,2)?.try_into().unwrap()) as u32;take(&mut rec,20)?;messages.push((id,payload(topics,id,rec)));rec=&[];}
            6 if !nested=>{
                take(&mut rec,16)?;let size=usize::try_from(u64le(take(&mut rec,8)?)).map_err(|_|"MCAP uncompressed length overflow")?;
                if size>1<<34{return Err("MCAP chunk exceeds 16 GiB limit".into());}let checksum=le32(take(&mut rec,4)?);let compression=string(&mut rec)?;
                let len=usize::try_from(u64le(take(&mut rec,8)?)).map_err(|_|"MCAP compressed length overflow")?;let raw=take(&mut rec,len)?;
                let decoded=decompress(raw,compression,size)?;crc(checksum,&decoded)?;
                parse_mcap(&decoded,true,schemas,topics,messages,footer,ended,header)?;
            }
            15 if !nested=>{if rec.len()!=4{return Err("invalid MCAP DataEnd".into());}*ended=true;rec=&[];}
            7..=14 | 0x80..=0xff=>{rec=&[];} // indices, metadata, attachments and private records, not event messages
            _=>return Err(format!("unsupported/misplaced MCAP record opcode {op}")),
        }
        if !rec.is_empty(){return Err(format!("MCAP record {op} has trailing bytes"));}
    }
    Ok(())
}

fn fields(mut bytes:&[u8])->Result<BTreeMap<String,Vec<u8>>> {
    let mut map=BTreeMap::new();
    while !bytes.is_empty(){let f=blob(&mut bytes)?;let pos=f.iter().position(|&b|b==b'=').ok_or("ROS bag field lacks '='")?;
        let k=std::str::from_utf8(&f[..pos]).map_err(|_|"non-UTF8 ROS header key")?.to_string();if map.insert(k,f[pos+1..].to_vec()).is_some(){return Err("duplicate ROS bag header field".into());}}
    Ok(map)
}
fn number(h:&BTreeMap<String,Vec<u8>>,name:&str)->Result<u32>{let v=h.get(name).ok_or_else(||format!("missing ROS bag {name}"))?;if v.len()!=4{return Err(format!("ROS bag {name} must be u32"));}Ok(le32(v))}
fn text(h:&BTreeMap<String,Vec<u8>>,name:&str)->Result<String>{String::from_utf8(h.get(name).ok_or_else(||format!("missing ROS bag {name}"))?.clone()).map_err(|_|"non-UTF8 ROS bag field".into())}
pub(crate) fn bag(bytes:&[u8],o:&Options,b:&mut Builder)->Result<()> {
    let mut data=bytes;
    if take(&mut data,13)?!=b"#ROSBAG V2.0\n" {return Err("ROS bag v2 magic mismatch".into());}
    let mut topics=BTreeMap::new();let mut messages=Vec::new();let mut bag_header=false;
    parse_bag(data,false,&mut topics,&mut messages,&mut bag_header)?;
    if !bag_header{return Err("ROS bag missing bag header".into());}
    b.header.extend(bag_written_header(data)?);
    b.format="ROS1/bag-v2".into();deliver(messages,topics,o,b)
}
pub(crate) fn parse_bag(mut data:&[u8],nested:bool,topics:&mut BTreeMap<u32,Topic>,messages:&mut Vec<(u32,Vec<u8>)>,bag_header:&mut bool)->Result<()> {
    while !data.is_empty(){let h=fields(blob(&mut data)?)?;let body=blob(&mut data)?;
        let op=h.get("op").filter(|v|v.len()==1).ok_or("missing/invalid ROS bag opcode")?[0];
        match op {
            3 if !nested=>{if *bag_header{return Err("duplicate ROS bag header".into());}*bag_header=true;}
            7=>{let id=number(&h,"conn")?;let d=fields(body)?;let name=text(&h,"topic")?;let ty=text(&d,"type")?;
                let topic=Topic{name,ty,encoding:"ros1".into()};if topics.get(&id).is_some_and(|old|old!=&topic){return Err("ROS bag connection redefined".into());}topics.insert(id,topic);}
            2=>{let id=number(&h,"conn")?;messages.push((id,payload(topics,id,body)));}
            5 if !nested=>{let n=number(&h,"size")? as usize;let compression=text(&h,"compression")?;let d=decompress(body,&compression,n)?;parse_bag(&d,true,topics,messages,bag_header)?;}
            4|6 if !nested=>{}
            _=>return Err(format!("unsupported/misplaced ROS bag opcode {op}")),
        }
    }
    Ok(())
}
fn decompress(bytes:&[u8],compression:&str,size:usize)->Result<Vec<u8>> {
    if size>1<<34{return Err("container chunk exceeds 16 GiB limit".into());}
    let mut out=Vec::new();
    match compression {
        ""|"none"=>out.extend_from_slice(bytes),
        "lz4"=>{lz4_flex::frame::FrameDecoder::new(bytes).take(size as u64+1).read_to_end(&mut out).map_err(|e|format!("LZ4 chunk: {e}"))?;}
        "zstd"=>{zstd::stream::read::Decoder::new(bytes).map_err(|e|e.to_string())?.take(size as u64+1).read_to_end(&mut out).map_err(|e|e.to_string())?;}
        "bz2"=>out=bzip2(bytes,size)?,
        _=>return Err(format!("unsupported container compression {compression:?}")),
    }
    if out.len()!=size{return Err(format!("chunk decompressed to {} bytes, expected {size}",out.len()));}Ok(out)
}

fn bzip2(bytes:&[u8],size:usize)->Result<Vec<u8>> {
    use std::ffi::c_void;
    #[repr(C)]
    struct Stream {next_in:*const u8,avail_in:u32,total_in_lo32:u32,total_in_hi32:u32,next_out:*mut u8,avail_out:u32,total_out_lo32:u32,total_out_hi32:u32,state:*mut c_void,bzalloc:*mut c_void,bzfree:*mut c_void,opaque:*mut c_void}
    let n=u32::try_from(bytes.len()).map_err(|_|"bz2 compressed chunk exceeds u32")?;
    let cap=u32::try_from(size.checked_add(1).ok_or("bz2 chunk length overflow")?).map_err(|_|"bz2 output exceeds u32")?;
    let names=["libbz2.so.1.0","libbz2.dylib","libbz2.dll","bzip2.dll"];
    let lib=names.iter().find_map(|n|unsafe{libloading::Library::new(n)}.ok()).ok_or("ROS1 bz2 chunks need libbz2")?;
    let mut out=vec![0u8;cap as usize];
    // bz_stream is the public libbzip2 ABI. Its default allocator is selected by the null callback fields.
    unsafe {
        let init=lib.get::<unsafe extern "C" fn(*mut Stream,i32,i32)->i32>(b"BZ2_bzDecompressInit\0").map_err(|e|e.to_string())?;
        let decode=lib.get::<unsafe extern "C" fn(*mut Stream)->i32>(b"BZ2_bzDecompress\0").map_err(|e|e.to_string())?;
        let end=lib.get::<unsafe extern "C" fn(*mut Stream)->i32>(b"BZ2_bzDecompressEnd\0").map_err(|e|e.to_string())?;
        let mut s=Stream{next_in:bytes.as_ptr(),avail_in:n,total_in_lo32:0,total_in_hi32:0,next_out:out.as_mut_ptr(),avail_out:cap,total_out_lo32:0,total_out_hi32:0,state:std::ptr::null_mut(),bzalloc:std::ptr::null_mut(),bzfree:std::ptr::null_mut(),opaque:std::ptr::null_mut()};
        if init(&mut s,0,0)!=0{return Err("bz2 initialization failed".into());}
        let status=decode(&mut s);end(&mut s);
        if status!=4 || s.avail_in!=0 || s.total_out_hi32!=0 || s.total_out_lo32 as usize!=size {return Err("corrupt, truncated or trailing bz2 chunk".into());}
    }
    out.truncate(size);Ok(out)
}

fn pairs(json:&[u8],what:&str)->Result<Vec<(String,String)>> {serde_json::from_slice(json).map_err(|e|format!("{what}: {e}"))}
fn mcap_written_header(mut data:&[u8])->Result<Vec<(String,String)>> {
    let mut out=Vec::new();
    while !data.is_empty() {
        let op=take(&mut data,1)?[0];let n=usize::try_from(u64le(take(&mut data,8)?)).map_err(|_|"MCAP record length overflow")?;
        let mut rec=take(&mut data,n)?;
        if op==12 && string(&mut rec)?=="event-vision-sdk" {
            let mut map=blob(&mut rec)?;
            while !map.is_empty() {let k=string(&mut map)?.to_string();let v=string(&mut map)?.to_string();out.push((k,v));}
        }
    }
    Ok(out)
}
fn bag_written_header(mut data:&[u8])->Result<Vec<(String,String)>> {
    while !data.is_empty() {
        let h=fields(blob(&mut data)?)?;let body=blob(&mut data)?;
        if h.get("op").map(Vec::as_slice)==Some(&[7][..]) {
            if let Some(json)=fields(body)?.get("event_vision_sdk_header") {return pairs(json,"ROS bag event_vision_sdk_header");}
        }
    }
    Ok(Vec::new())
}
