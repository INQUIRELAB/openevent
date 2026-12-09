//! Shared runnable book examples, each opens small specification-built bytes in the OS temp directory.
mod h5_cases;
use unievent_datasets::{open,Options};
fn u32s(b:&mut Vec<u8>,v:&[u32]){for n in v{b.extend_from_slice(&n.to_le_bytes());}}
fn str32(b:&mut Vec<u8>,s:&[u8]){u32s(b,&[s.len() as u32]);b.extend_from_slice(s);}
fn rosmsg(cdr:bool)->Vec<u8>{let mut b=if cdr{let mut b=vec![0,1,0,0];u32s(&mut b,&[0,0,1]);b.extend_from_slice(&[0;4]);b}else{vec![0;16]};u32s(&mut b,&[8,8,1]);b.extend_from_slice(&2u16.to_le_bytes());b.extend_from_slice(&3u16.to_le_bytes());u32s(&mut b,&[1,7000]);b.push(1);b}
fn fields(fields:&[(&str,Vec<u8>)])->Vec<u8>{let mut b=Vec::new();for (k,v) in fields{let mut f=k.as_bytes().to_vec();f.push(b'=');f.extend_from_slice(v);str32(&mut b,&f);}b}
fn bagrec(h:Vec<u8>,d:Vec<u8>)->Vec<u8>{let mut b=Vec::new();str32(&mut b,&h);str32(&mut b,&d);b}
fn mrec(op:u8,d:Vec<u8>)->Vec<u8>{let mut b=vec![op];b.extend_from_slice(&(d.len() as u64).to_le_bytes());b.extend_from_slice(&d);b}
pub fn example(format:&str)->Result<(),Box<dyn std::error::Error>> {
    let mut o=Options::default();let bytes=match format {
        "aedat2"=>{let mut b=b"#!AER-DAT2.0\r\n# AEChip: DVS128\r\n".to_vec();b.extend_from_slice(&0x0305u32.to_be_bytes());b.extend_from_slice(&7u32.to_be_bytes());b},
        "aedat3"=>{let mut b=b"#!AER-DAT3.1\r\n#Format: RAW\r\n#Source 1: DVS128\r\n#!END-HEADER\r\n".to_vec();b.extend_from_slice(&[1,0,1,0]);u32s(&mut b,&[8,4,0,1,1,1,(2<<17)|(3<<2)|3,7]);b},
        "atis"=>{o.format=Some("nmnist".into());vec![2,3,128,0,7]},
        "npy"|"npz"=>{
            o.geometry=Some((8,8));
            let h="{'descr': [('x','<u2'),('y','<u2'),('t','<i8'),('p','|u1')], 'fortran_order': False, 'shape': (1,),}\n";
            let mut b=b"\x93NUMPY\x01\x00".to_vec();b.extend_from_slice(&(h.len() as u16).to_le_bytes());b.extend_from_slice(h.as_bytes());b.extend_from_slice(&[2,0,3,0]);b.extend_from_slice(&7i64.to_le_bytes());b.push(1);
            if format=="npz"{use std::io::Write;let mut z=zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));z.start_file("events.npy",zip::write::SimpleFileOptions::default())?;z.write_all(&b)?;z.finish()?.into_inner()}else{b}
        },
        "dsec"|"mvsec"|"m3ed"|"rvt"|"db3"=>h5_cases::h5_case(format),
        "rosbag"=>{
            let mut b=b"#ROSBAG V2.0\n".to_vec();b.extend(bagrec(fields(&[("op",vec![3])]),Vec::new()));
            b.extend(bagrec(fields(&[("op",vec![7]),("conn",1u32.to_le_bytes().to_vec()),("topic",b"/events".to_vec())]),fields(&[("type",b"dvs_msgs/EventArray".to_vec())])));
            b.extend(bagrec(fields(&[("op",vec![2]),("conn",1u32.to_le_bytes().to_vec()),("time",vec![0;8])]),rosmsg(false)));b
        },
        "mcap"=>{
            let magic=b"\x89MCAP0\r\n";let mut b=magic.to_vec();let mut h=Vec::new();str32(&mut h,b"ros2");str32(&mut h,b"spec-built");b.extend(mrec(1,h));
            let mut schema=vec![1,0];str32(&mut schema,b"dvs_msgs/msg/EventArray");str32(&mut schema,b"ros2msg");str32(&mut schema,b"std_msgs/Header header\nuint32 height\nuint32 width\nEvent[] events");b.extend(mrec(3,schema));
            let mut ch=vec![1,0,1,0];str32(&mut ch,b"/events");str32(&mut ch,b"cdr");u32s(&mut ch,&[0]);b.extend(mrec(4,ch));let mut m=vec![1,0];m.extend_from_slice(&[0;20]);m.extend(rosmsg(true));b.extend(mrec(5,m));b.extend(mrec(15,vec![0;4]));b.extend(mrec(2,vec![0;20]));b.extend_from_slice(magic);b
        },
        _=>return Err("unknown book dataset example".into()),
    };
    let path=std::env::temp_dir().join(format!("event-vision-sdk-dataset-book-{}-{format}",std::process::id()));
    std::fs::write(&path,bytes)?;let result=open(&path,o);std::fs::remove_file(&path)?;let r=result?;
    println!("{format}: {} events; columns x/y/p/t; loss ledger retained",r.events.len());Ok(())
}
fn main()->Result<(),Box<dyn std::error::Error>>{example(&std::env::args().nth(1).ok_or("format required")?)}
