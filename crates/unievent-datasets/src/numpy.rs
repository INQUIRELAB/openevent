use crate::{Builder,Options,Result,take,le32,micros};
use serde_json::Value;
use std::io::{Cursor,Read};

#[derive(Clone,Debug)]
pub(crate) struct Scalar { pub kind:u8, pub size:usize, pub big:bool }
impl Scalar {
    pub(crate) fn parse(s:&str)->Result<Self> {
        let v=s.as_bytes();
        if v.len()<3 || !s.is_ascii() { return Err(format!("invalid dtype {s:?}")); }
        let size=s[2..].parse::<usize>().map_err(|_|format!("invalid dtype {s:?}"))?;
        let big=match v[0] { b'>' => true, b'<' => false, b'|' if size==1 || v[1]==b'V' => false, b'=' => cfg!(target_endian="big"), _=>return Err(format!("unsupported dtype {s:?}")) };
        if !matches!((v[1],size),(b'u'|b'i',1|2|4|8)|(b'f',4|8)|(b'b'|b'?',1)|(b'V',_)) {
            return Err(format!("unsupported numeric dtype {s:?}; objects, strings, nested and subarray fields are refused"));
        }
        Ok(Self{kind:v[1],size,big})
    }
    /// The stored bits, in native order.
    pub(crate) fn integer_bits(&self, bytes:&[u8])->Option<u64> {
        let bytes=bytes.get(..self.size)?;
        let mut a=[0u8;8];
        if self.big { for (d,s) in a.iter_mut().zip(bytes.iter().rev()) { *d=*s; } } else { a[..self.size].copy_from_slice(bytes); }
        Some(u64::from_le_bytes(a))
    }
    pub(crate) fn integer(&self, bytes:&[u8], unit:&str)->Result<i64> {
        let bytes=bytes.get(..self.size).ok_or("truncated scalar")?;
        let mut a=[0u8;8];
        if self.big { for (d,s) in a.iter_mut().zip(bytes.iter().rev()) { *d=*s; } }
        else { a[..self.size].copy_from_slice(bytes); }
        let n=u64::from_le_bytes(a);
        match self.kind {
            b'u'|b'b'|b'?' => micros(i64::try_from(n).map_err(|_|"unsigned scalar exceeds i64")?,unit),
            b'i' => {
                let shift=64-self.size*8;
                micros(((n<<shift) as i64)>>shift,unit)
            }
            b'f' => {
                let f=if self.size==4 { f32::from_bits(n as u32) as f64 } else { f64::from_bits(n) };
                if unit=="ms" {
                    let us=f*1000.0; let r=us.round();
                    if !us.is_finite() || r < i64::MIN as f64 || r >= -(i64::MIN as f64) || (us-r).abs()>1e-6 {
                        return Err(format!("numeric value {f} {unit} cannot be represented losslessly as an integer"));
                    }
                    return Ok(r as i64);
                }
                let scale=match unit {"us"=>1.0,"s"=>1e6,"ns"=>0.001,_=>return Err("time_unit must be us, ns, ms or s".into())};
                let us=f*scale;
                if !us.is_finite() || us < i64::MIN as f64 || us >= -(i64::MIN as f64) || us.fract()!=0.0 || us/scale!=f {
                    return Err(format!("numeric value {f} {unit} cannot be represented losslessly as an integer"));
                }
                Ok(us as i64)
            }
            _=>Err("padding is not an event field".into()),
        }
    }
}

fn at_index(e:String,i:usize)->String { if e.ends_with("losslessly as an integer") {format!("{e} (first bad event index {i})")} else {e} }

// NPY stores a Python literal, not JSON. Accept only the format's literal subset; never execute it.
fn literal(header:&str)->Result<Value> {
    let mut s=String::new(); let mut quote=None; let mut escaped=false;
    for c in header.trim().chars() {
        if let Some(q)=quote {
            if escaped { s.push('\\');s.push(c);escaped=false; }
            else if c=='\\' {escaped=true;}
            else if c==q {s.push('"');quote=None;}
            else {if c=='"' {s.push('\\');} s.push(c);}
        } else {
            match c { '\''|'"'=>{quote=Some(c);s.push('"');}, '('=>s.push('['),')'=>s.push(']'),_=>s.push(c) }
        }
    }
    if quote.is_some() || escaped { return Err("unterminated NPY header string".into()); }
    s=s.replace("True","true").replace("False","false");
    let v:Vec<char>=s.chars().collect(); let mut out=String::new(); let mut quoted=false; let mut esc=false;
    for (i,&c) in v.iter().enumerate() {
        if c=='"' && !esc { quoted=!quoted; }
        if !quoted && c==',' && v[i+1..].iter().find(|c|!c.is_whitespace()).is_some_and(|c|matches!(c,']'|'}')) {continue;}
        out.push(c); esc=quoted && c=='\\' && !esc;
    }
    serde_json::from_str(&out).map_err(|e|format!("unsupported NPY header literal: {e}"))
}

pub(crate) fn read(bytes:&[u8],o:&Options,b:&mut Builder)->Result<()> {
    let mut data=bytes;
    if take(&mut data,6)?!=b"\x93NUMPY" {return Err("NPY magic mismatch".into());}
    let version=take(&mut data,2)?;
    let len=match version {
        [1,0]=>u16::from_le_bytes(take(&mut data,2)?.try_into().unwrap()) as usize,
        [2|3,0]=>le32(take(&mut data,4)?) as usize,
        _=>return Err(format!("unsupported NPY version {version:?}")),
    };
    if len>1<<20 {return Err("NPY header exceeds 1 MiB".into());}
    let h=std::str::from_utf8(take(&mut data,len)?).map_err(|_|"non-UTF8 NPY header")?;
    let v=literal(h)?;
    if v.as_object().is_none_or(|m|m.len()!=3 || !["descr","shape","fortran_order"].iter().all(|k|m.contains_key(*k))) {return Err("NPY header must contain exactly descr, shape and fortran_order".into());}
    let fortran=v.get("fortran_order").and_then(Value::as_bool).ok_or("missing fortran_order")?;
    let shape=v.get("shape").and_then(Value::as_array).ok_or("missing NPY shape")?.iter().map(|n|n.as_u64().and_then(|n|usize::try_from(n).ok()).ok_or("invalid NPY shape")).collect::<std::result::Result<Vec<_>,_>>()?;
    let desc=v.get("descr").ok_or("missing NPY descr")?;
    if b.geometry.is_none() {return Err("a NumPy array carries no geometry; pass geometry=(width,height), or write .npz, which keeps it".into());}
    b.require_geometry()?; b.format="NumPy".into();
    let unit=o.time_unit.as_deref().unwrap_or("us");
    b.note(format!("numpy.time_unit:{unit}"));
    if let Some(fields)=desc.as_array() {
        if shape.len()!=1 {return Err(format!("structured event array must be one-dimensional, found {shape:?}"));}
        let mut offset=0usize; let mut found=Vec::new();
        for field in fields {
            let f=field.as_array().ok_or("invalid structured dtype field")?;
            if f.len()!=2 {return Err("subarray/nested dtype is not a scalar event field".into());}
            let name=f[0].as_str().ok_or("dtype field name must be a string")?;
            let scalar=Scalar::parse(f[1].as_str().ok_or("nested dtype refused")?)?;
            if !name.is_empty() {
                if !["x","y","t","p"].contains(&name) {return Err(format!("unknown structured field {name:?}; refusing to discard it"));}
                if found.iter().any(|(n,_,_)|*n==name) {return Err("duplicate structured field".into());}
                found.push((name,offset,scalar.clone()));
            }
            offset=offset.checked_add(scalar.size).ok_or("dtype size overflow")?;
        }
        if found.len()!=4 {return Err("structured dtype requires exactly x,y,t,p fields".into());}
        let expect=shape[0].checked_mul(offset).ok_or("NPY shape size overflow")?;
        if data.len()!=expect {return Err(format!("NPY payload length {}, expected {expect}: truncation or trailing data",data.len()));}
        if offset==0 {return Err("zero dtype size".into());}
        for (i,row) in data.chunks_exact(offset).enumerate() {
            let get=|name:&str|->Result<i64> {let (_,off,s)=found.iter().find(|(n,_,_)|*n==name).ok_or("missing field")?;s.integer(&row[*off..],if name=="t"{unit}else{"us"})};
            b.event(get("x")?,get("y")?,get("p")?,get("t").map_err(|e|at_index(e,i))?)?;
        }
    } else {
        if shape.len()!=2 || shape[1]!=4 {return Err(format!("plain event array must be Nx4, found {shape:?}"));}
        let order=o.columns.as_deref().ok_or("ambiguous Nx4 array: pass columns='xytp' (or another permutation)")?;
        let mut chars:Vec<_>=order.chars().collect();chars.sort_unstable();
        if chars!=['p','t','x','y'] {return Err("columns must be a permutation of xytp".into());}
        let s=Scalar::parse(desc.as_str().ok_or("invalid numeric descr")?)?;
        let expect=shape[0].checked_mul(4).and_then(|n|n.checked_mul(s.size)).ok_or("NPY shape size overflow")?;
        if data.len()!=expect {return Err(format!("NPY payload length {}, expected {expect}: truncation or trailing data",data.len()));}
        b.note(format!("numpy.columns:{order}"));
        for i in 0..shape[0] {
            let get=|name:char|->Result<i64>{let col=order.find(name).ok_or("missing column")?;let idx=if fortran {i+col*shape[0]}else{i*4+col};s.integer(&data[idx*s.size..],if name=='t'{unit}else{"us"})};
            b.event(get('x')?,get('y')?,get('p')?,get('t').map_err(|e|at_index(e,i))?)?;
        }
    }
    Ok(())
}

pub(crate) fn npz(bytes:&[u8],o:&Options,b:&mut Builder)->Result<()> {
    let mut zip=zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e|format!("NPZ: {e}"))?;
    let names:Vec<_>=(0..zip.len()).map(|i|zip.by_index(i).map(|f|f.name().to_string()).map_err(|e|e.to_string())).collect::<Result<_>>()?;
    let ours=o.stream.is_none() && names.iter().any(|n|n=="events.npy") && names.iter().all(|n|EVENT_VISION_SDK_NPZ.contains(&n.as_str()));
    let name=if let Some(name)=&o.stream {if name.ends_with(".npy"){name.clone()}else{format!("{name}.npy")}}
        else if ours {"events.npy".to_string()}
        else if names.len()==1 && names[0].ends_with(".npy") {names[0].clone()}
        else {return Err(format!("NPZ contains {names:?}; select stream='array_name'"));};
    if names.iter().filter(|n|**n==name).count()!=1 {return Err(format!("NPZ array {name:?} absent or duplicated; found {names:?}"));}
    let mut f=zip.by_name(&name).map_err(|e|e.to_string())?;
    if f.size()>1<<34 {return Err("NPZ event array exceeds 16 GiB limit".into());}
    let mut data=Vec::new(); f.read_to_end(&mut data).map_err(|e|format!("NPZ array {name}: {e}"))?;
    drop(f);
    if ours {
        if names.iter().any(|n|n=="geometry.npy") {
            let g=small(&mut zip,"geometry.npy","<u2",2)?;
            b.geometry((u16::from_le_bytes([g[0],g[1]]),u16::from_le_bytes([g[2],g[3]])),"npz geometry.npy")?;
        }
        if names.iter().any(|n|n=="event_vision_sdk_header.npy") {
            let raw=small(&mut zip,"event_vision_sdk_header.npy","|u1",usize::MAX)?;
            let pairs:Vec<(String,String)>=serde_json::from_slice(&raw).map_err(|e|format!("NPZ event_vision_sdk_header.npy: {e}"))?;
            b.header.extend(pairs);
        }
    }
    b.note(format!("npz.array:{name};available:{names:?}"));
    read(&data,o,b)
}

const EVENT_VISION_SDK_NPZ:[&str;3]=["events.npy","geometry.npy","event_vision_sdk_header.npy"];

fn small(zip:&mut zip::ZipArchive<Cursor<&[u8]>>,name:&str,descr:&str,n:usize)->Result<Vec<u8>> {
    let mut f=zip.by_name(name).map_err(|e|e.to_string())?;
    if f.size()>1<<24 {return Err(format!("NPZ {name} exceeds 16 MiB"));}
    let mut data=Vec::new(); f.read_to_end(&mut data).map_err(|e|format!("NPZ array {name}: {e}"))?;
    let mut rest=data.as_slice();
    if take(&mut rest,6)?!=b"\x93NUMPY" {return Err(format!("NPZ {name}: NPY magic mismatch"));}
    let len=match take(&mut rest,2)? {[1,0]=>u16::from_le_bytes(take(&mut rest,2)?.try_into().unwrap()) as usize,[2|3,0]=>le32(take(&mut rest,4)?) as usize,v=>return Err(format!("NPZ {name}: NPY version {v:?}"))};
    let v=literal(std::str::from_utf8(take(&mut rest,len)?).map_err(|_|"non-UTF8 NPY header")?)?;
    let shape=v.get("shape").and_then(Value::as_array).filter(|s|s.len()==1).and_then(|s|s[0].as_u64()).ok_or_else(||format!("NPZ {name} must be one-dimensional"))? as usize;
    if v.get("descr").and_then(Value::as_str)!=Some(descr) || (n!=usize::MAX && shape!=n) || v.get("fortran_order").and_then(Value::as_bool)!=Some(false) {return Err(format!("NPZ {name} must be {n} values of {descr}"));}
    let width=if descr=="<u2" {2} else {1};
    if rest.len()!=shape*width {return Err(format!("NPZ {name}: payload length {}, expected {}",rest.len(),shape*width));}
    Ok(rest.to_vec())
}
