use crate::{Builder,Options,Result};
use unievent_evidence::{Cause,Count,Stage,Unit};

const MAGIC:&[u8]=b"Event Stream";

pub(crate) fn read(bytes:&[u8], _o:&Options, b:&mut Builder)->Result<()> {
    if bytes.len()<16 || !bytes.starts_with(MAGIC) { return Err("Event Stream header is 16 bytes starting with \"Event Stream\"".into()); }
    if bytes[12]!=2 { return Err(format!("Event Stream version {}.{}.{} unsupported; this reader decodes major version 2",bytes[12],bytes[13],bytes[14])); }
    let kind=bytes[15];
    match kind {
        1|2 => {}
        0 => return Err("Event Stream generic files hold no pixel events".into()),
        3 => return Err("Event Stream display files hold no polarity events".into()),
        4 => return Err("Event Stream color files hold RGB events with no polarity".into()),
        o => return Err(format!("unknown Event Stream type {o}")),
    }
    if bytes.len()<20 { return Err("Event Stream DVS and ATIS headers carry width and height in bytes 16 to 19".into()); }
    let w=u16::from_le_bytes([bytes[16],bytes[17]]);
    let h=u16::from_le_bytes([bytes[18],bytes[19]]);
    b.geometry((w,h),"Event Stream header")?;
    b.format=if kind==1 {"EventStream-DVS"} else {"EventStream-ATIS"}.into();
    b.header.push(("es.version".into(),format!("{}.{}.{}",bytes[12],bytes[13],bytes[14])));
    b.header.push(("es.y_origin".into(),"bottom_left, stored coordinates".into()));
    let data=&bytes[20..];
    let (mut i,mut t,mut exposures)=(0usize,0i64,0u64);
    while i<data.len() {
        let c=data[i];
        if kind==1 {
            if c==0xfe { b.controls+=1; i+=1; continue; }
            if c==0xff { t+=127; b.controls+=1; i+=1; continue; }
        } else if c>=0xfc {
            t+=63*(c&3) as i64;
            b.controls+=1;
            i+=1;
            continue;
        }
        if data.len()-i<5 { break; }
        let x=u16::from_le_bytes([data[i+1],data[i+2]]) as i64;
        let y=u16::from_le_bytes([data[i+3],data[i+4]]) as i64;
        i+=5;
        if kind==1 {
            t+=(c>>1) as i64;
            b.event(x,y,(c&1) as i64,t)?;
        } else {
            t+=(c>>2) as i64;
            if c&1==1 { exposures+=1; continue; }
            b.event(x,y,((c>>1)&1) as i64,t)?;
        }
    }
    if i<data.len() {
        let at=(20+i) as u64;
        b.ledger.record(Stage::Io,Cause::TruncatedStream,at,bytes.len() as u64-at,Count::at_least(Unit::Events,0),Some(at));
    }
    if kind==2 { b.header.push(("es.atis_threshold_crossings_not_events".into(),exposures.to_string())); }
    Ok(())
}
