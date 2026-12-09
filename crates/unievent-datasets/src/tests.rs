use super::*;
fn opts(f:&str)->Options{Options{format:Some(f.into()),geometry:Some((128,128)),..Options::default()}}
fn run(bytes:&[u8],o:Options)->Result<Recording>{decode(Path::new("spec-built"),bytes,&o,AcquisitionId::mint(),true)}
fn a2()->Vec<u8>{let mut b=b"#!AER-DAT2.0\r\n# AEChip: DVS128\r\n".to_vec();b.extend_from_slice(&0x0303u32.to_be_bytes());b.extend_from_slice(&7u32.to_be_bytes());b}
fn a3()->Vec<u8>{let mut b=b"#!AER-DAT3.1\r\n#Format: RAW\r\n#Source 1: DVS128\r\n#!END-HEADER\r\n".to_vec();b.extend_from_slice(&1u16.to_le_bytes());b.extend_from_slice(&1u16.to_le_bytes());for x in [8u32,4,2,1,1,1,(2<<17)|(3<<2)|3,7]{b.extend_from_slice(&x.to_le_bytes());}b}
fn npy(header:&str,data:&[u8])->Vec<u8>{let mut b=b"\x93NUMPY\x01\x00".to_vec();b.extend_from_slice(&(header.len() as u16).to_le_bytes());b.extend_from_slice(header.as_bytes());b.extend_from_slice(data);b}
#[test]
fn today_dataset_aedat2_header(){let mut b=a2();b[10]=b'9';assert!(run(&b,opts("aedat2")).is_err(),"AEDAT2_HEADER");let mut b=a2();b.insert(b"#!AER-DAT2.0".len(),b'1');assert!(run(&b,opts("aedat2")).is_err(),"AEDAT_VERSION_BOUNDARY");}
#[test]
fn today_dataset_aedat2_binary_header_refused(){
    for (geometry,first) in [((346,260),[0x23,0,0,0,0,0,0,10]),((1024,512),*b"#######\n"),((346,260),*b"#@     \n"),((346,260),*b"#\n      ")] {
        let mut b=b"#!AER-DAT2.0\n# DAVIS\n".to_vec();b.extend_from_slice(&first);b.extend_from_slice(&0u32.to_be_bytes());b.extend_from_slice(&20i32.to_be_bytes());
        let result=run(&b,Options{format:Some("aedat2".into()),chip:Some("davis".into()),geometry:Some(geometry),..Options::default()});
        assert!(matches!(result,Err(ref e) if e.contains("ambiguous binary/header boundary")),"AEDAT2_BINARY_HEADER_REFUSED: {first:?}: {result:?}");
    }
}
#[test]
fn today_dataset_aedat2_short_binary_header_refused(){
    let b=b"#!AER-DAT2.0\n# DAVIS\n#@   \n";
    let result=run(b,Options{format:Some("aedat2".into()),chip:Some("davis".into()),geometry:Some((346,260)),..Options::default()});
    assert!(matches!(result,Err(ref e) if e.contains("ambiguous binary/header boundary")),"AEDAT2_SHORT_BINARY_HEADER_REFUSED: {result:?}");
}
// jAER's DAVIS640 header lines such as "# created ..." also parse as in-geometry DAVIS addresses (x 518, y 140).
// Its declared end, "#End Of ASCII Header", makes every line before it header text.
#[test]
fn today_dataset_aedat2_declared_header_end(){
    let mut b=b"#!AER-DAT2.0\r\n# created Mon Jul 10 14:36:38 MDT 2017\r\n# AEChip: eu.seebetter.ini.chips.davis.Davis640\r\n#End Of ASCII Header\r\n".to_vec();
    b.extend_from_slice(&((400u32<<22)|(600<<12)|(1<<11)).to_be_bytes());b.extend_from_slice(&5i32.to_be_bytes());
    let r=run(&b,Options{format:Some("aedat2".into()),chip:Some("davis".into()),geometry:Some((640,480)),..Options::default()});
    assert!(r.is_ok(),"AEDAT2_WIDE_HEADER_OPENS: {r:?}");let r=r.unwrap();
    assert_eq!((r.events.x(),r.events.y(),r.events.p(),r.events.t()),([600].as_slice(),[400].as_slice(),[1].as_slice(),[5].as_slice()));
}
// The int32 microsecond clock wraps after 2^31 us; the wrap is unwrapped and counted, never a silent regression.
#[test]
fn today_dataset_aedat2_timestamp_wrap(){
    let mut b=a2();b.truncate(b.len()-8);
    for (a,t) in [(0x0303u32,2_147_483_000i32),(0x0204,-2_147_483_000),(0x0205,-2_147_482_999)] {b.extend_from_slice(&a.to_be_bytes());b.extend_from_slice(&t.to_be_bytes());}
    let r=run(&b,opts("aedat2")).unwrap();
    assert_eq!(r.events.t(),[2_147_483_000,2_147_484_296,2_147_484_297],"AEDAT2_WRAP_UNWRAPPED");
    let count=|name:&str|r.ledger.anomalies().iter().find(|(_,n,_)|*n==name).map(|x|x.2);
    assert_eq!((count("aedat2_timestamp_wraps"),r.time_regressions),(Some(1),0),"AEDAT2_WRAP_COUNTED");
}
// An event a few microseconds late across the wrap belongs before it: one wrap, one regression, no 71.6 min jump.
#[test]
fn today_dataset_aedat2_late_event_across_wrap(){
    let mut b=a2();b.truncate(b.len()-8);
    for t in [2_147_483_640i32,-2_147_483_645,2_147_483_642,-2_147_483_640] {b.extend_from_slice(&0x0303u32.to_be_bytes());b.extend_from_slice(&t.to_be_bytes());}
    let r=run(&b,opts("aedat2")).unwrap();
    assert_eq!(r.events.t(),[2_147_483_640,2_147_483_651,2_147_483_642,2_147_483_656],"AEDAT2_LATE_EVENT_STAYS_BEFORE_WRAP");
    let wraps=r.ledger.anomalies().iter().find(|(_,n,_)|*n=="aedat2_timestamp_wraps").map(|x|x.2);
    assert_eq!((wraps,r.time_regressions),(Some(1),1),"AEDAT2_LATE_EVENT_ONE_WRAP");
}
#[test]
fn today_dataset_aedat2_truncated(){let mut b=a2();b.pop();let r=run(&b,opts("aedat2")).unwrap();assert!(r.events.t().is_empty() && r.ledger.records().iter().any(|x|x.cause==Cause::TruncatedStream && x.bytes==7),"AEDAT2_TRUNCATED");}
#[test]
fn today_dataset_aedat2_order(){let mut b=a2();b.extend_from_slice(&0x0102u32.to_be_bytes());b.extend_from_slice(&6u32.to_be_bytes());let r=run(&b,opts("aedat2")).unwrap();assert_eq!(r.ledger.anomalies().iter().find(|(_,n,_)|*n=="time_regressions").map(|x|x.2),Some(1),"DATASET_ORDER");assert_eq!(r.events.t(),[7,6]);}
#[test]
fn today_dataset_aedat3_header(){let mut b=a3();let n=b.iter().position(|&v|v==1).unwrap();b[n+8]=5;assert!(run(&b,opts("aedat3")).is_err(),"AEDAT3_PACKET_HEADER");}
#[test]
fn today_dataset_aedat3_truncated(){let mut b=a3();b.pop();assert!(run(&b,opts("aedat3")).is_err(),"AEDAT3_TRUNCATED");}
#[test]
fn aedat3_overflow(){let r=run(&a3(),opts("aedat3")).unwrap();assert_eq!(r.events.t(),[(2<<31)+7]);assert_eq!(r.events.x(),[2]);}
#[test]
fn today_dataset_atis_truncated(){assert!(run(&[1,2,3,4],opts("atis")).is_err(),"ATIS_TRUNCATED");}
#[test]
fn today_dataset_atis_explicit(){assert!(run(&[1,2,0,0,3],Options{geometry:Some((128,128)),..Options::default()}).is_err(),"ATIS_EXPLICIT");}
#[test]
fn today_dataset_atis_wrap(){let r=run(&[1,2,128,0,7,0,240,0,0,0,2,3,0,0,1],opts("atis")).unwrap();assert_eq!(r.events.t(),[7,8193],"ATIS_WRAP");assert_eq!(r.events.len(),2);}
#[test]
fn today_dataset_numpy_order(){let b=npy("{'descr': '<i8', 'fortran_order': False, 'shape': (1,4),}",&[0;32]);assert!(run(&b,opts("npy")).is_err(),"NUMPY_ORDER_REQUIRED");}
#[test]
fn today_dataset_numpy_truncated(){let b=npy("{'descr': [('x','<u2'),('y','<u2'),('t','<i8'),('p','|u1')], 'fortran_order': False, 'shape': (1,),}",&[0;12]);assert!(run(&b,opts("npy")).is_err(),"NUMPY_TRUNCATED");}
#[test]
fn numpy_structured(){let mut b=vec![2,0,3,0];b.extend_from_slice(&7i64.to_le_bytes());b.push(1);let b=npy("{'descr': [('x','<u2'),('y','<u2'),('t','<i8'),('p','|u1')], 'fortran_order': False, 'shape': (1,),}",&b);let r=run(&b,opts("npy")).unwrap();assert_eq!(r.events.x(),[2]);assert_eq!(r.events.t(),[7]);}
fn f8(v:&[f64])->Vec<u8>{v.iter().flat_map(|x|x.to_le_bytes()).collect()}
#[test]
fn numpy_float_ms_converts_to_exact_microseconds_or_refuses(){
    let plain=|vals:&[f64]|npy(&format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({},4),}}",vals.len()/4),&f8(vals));
    let o=Options{columns:Some("xypt".into()),time_unit:Some("ms".into()),..opts("npy")};
    let r=run(&plain(&[1.0,2.0,1.0,1.023, 3.0,4.0,0.0,2.5]),o.clone()).unwrap();
    assert_eq!((r.events.t(),r.events.x(),r.events.y()),(&[1023i64,2500][..],&[1u16,3][..],&[2u16,4][..]),"NUMPY_MS_EXACT");
    let e=run(&plain(&[1.0,2.0,1.0,1.023, 3.0,4.0,0.0,1.0234]),o.clone()).unwrap_err();
    assert!(e.contains("cannot be represented losslessly") && e.contains("1.0234 ms") && e.contains("first bad event index 1"),"NUMPY_MS_REFUSED: {e}");
    let e=run(&plain(&[1.0,2.0,1.0,1.0234]),Options{time_unit:Some("us".into()),..o.clone()}).unwrap_err();
    assert!(e.contains("cannot be represented losslessly"),"NUMPY_US_STILL_EXACT: {e}");
    let mut rows=Vec::new();
    for (x,y,t,p) in [(2u16,3u16,1.023f64,1u8),(4,5,2.5,0)]{rows.extend_from_slice(&x.to_le_bytes());rows.extend_from_slice(&y.to_le_bytes());rows.extend_from_slice(&t.to_le_bytes());rows.push(p);}
    let st=npy("{'descr': [('x','<u2'),('y','<u2'),('t','<f8'),('p','|u1')], 'fortran_order': False, 'shape': (2,),}",&rows);
    let r=run(&st,Options{time_unit:Some("ms".into()),..opts("npy")}).unwrap();
    assert_eq!(r.events.t(),&[1023i64,2500][..],"NUMPY_MS_STRUCTURED");
}
#[test]
fn precision_and_narrowing(){assert!(micros(1001,"ns").is_err());let s=numpy::Scalar::parse("<u8").unwrap();assert!(s.integer(&u64::MAX.to_le_bytes(),"us").is_err());}

fn rosmsg()->Vec<u8>{let mut b=vec![0;16];for n in [8u32,8,2]{b.extend_from_slice(&n.to_le_bytes());}for (x,y,sec,nsec,p) in [(2u16,3u16,1u32,7000u32,1u8),(4,5,1,6000,0)]{b.extend_from_slice(&x.to_le_bytes());b.extend_from_slice(&y.to_le_bytes());b.extend_from_slice(&sec.to_le_bytes());b.extend_from_slice(&nsec.to_le_bytes());b.push(p);}b}
fn bag_record(fields:&[(&str,&[u8])],data:&[u8])->Vec<u8>{
    let h=bag_fields(fields);
    let mut r=(h.len() as u32).to_le_bytes().to_vec();r.extend(h);r.extend_from_slice(&(data.len() as u32).to_le_bytes());r.extend_from_slice(data);r
}
fn bag_fields(fields:&[(&str,&[u8])])->Vec<u8>{
    let mut h=Vec::new();for (k,v) in fields{h.extend_from_slice(&((k.len()+1+v.len()) as u32).to_le_bytes());h.extend_from_slice(k.as_bytes());h.push(b'=');h.extend_from_slice(v);}h
}
// A bag whose second topic is not events: its message is counted and skipped without a copy.
#[test]
fn today_dataset_ros_skips_other_topics(){
    let conn=|id:u32,topic:&str,ty:&str|bag_record(&[("op",&[7]),("conn",&id.to_le_bytes()),("topic",topic.as_bytes())],&bag_fields(&[("type",ty.as_bytes())]));
    let msg=|id:u32,data:&[u8]|bag_record(&[("op",&[2]),("conn",&id.to_le_bytes()),("time",&[0;8])],data);
    let mut body=bag_record(&[("op",&[3])],&[]);
    body.extend(conn(1,"/events","dvs_msgs/EventArray"));body.extend(conn(2,"/imu","sensor_msgs/Imu"));
    body.extend(msg(2,&[7;1000]));body.extend(msg(1,&rosmsg()));
    let (mut topics,mut messages,mut header)=(std::collections::BTreeMap::new(),Vec::new(),false);
    ros::parse_bag(&body,false,&mut topics,&mut messages,&mut header).unwrap();
    assert_eq!(messages.iter().map(|(id,d)|(*id,d.len())).collect::<Vec<_>>(),[(2,0),(1,rosmsg().len())],"ROS_OTHER_TOPIC_NOT_COPIED");
    let mut bag=b"#ROSBAG V2.0\n".to_vec();bag.extend(body);
    let r=run(&bag,Options{format:Some("rosbag".into()),..Options::default()}).unwrap();
    assert_eq!(r.events.t(),[1000007,1000006]);
    assert!(r.header.iter().any(|(_,v)|v.ends_with("non_event_messages:1")),"ROS_OTHER_TOPIC_COUNTED");
}
#[test]
fn today_dataset_ros_truncated(){let mut v=rosmsg();v.pop();let mut b=Builder::new(&Options::default(),AcquisitionId::mint()).unwrap();assert!(ros::message(&v,false,&mut b,true).is_err(),"ROS_TRUNCATED");}
#[test]
fn today_dataset_ros_time_precision(){let mut v=rosmsg();v[36..40].copy_from_slice(&7001u32.to_le_bytes());let mut b=Builder::new(&Options::default(),AcquisitionId::mint()).unwrap();assert!(ros::message(&v,false,&mut b,true).is_err(),"ROS_PRECISION");}
#[test]
fn today_dataset_ros_order(){let mut b=Builder::new(&Options::default(),AcquisitionId::mint()).unwrap();ros::message(&rosmsg(),false,&mut b,true).unwrap();assert_eq!(b.regressions,1,"ROS_ORDER");assert_eq!(b.t,[1000007,1000006]);}
// ROS2 EventArray messages serialized by rosbags 0.11.9 `serialize_cdr` (x,y,sec,nsec,p as below). CDR aligns each field to its
// own size: after the 1-byte polarity, the next event's u16 x starts at the next 2-byte boundary.
const CDR_7000_6000:&str="00010000000000000000000001000000000000000800000008000000020000000200030001000000581b00000100040005000000010000007017000000";
const CDR_7057_999999058:&str="00010000000000000000000001000000000000000800000008000000020000000200030001000000911b000001000400050000000100000052c69a3b00";
fn hex(s:&str)->Vec<u8>{(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
#[test]
fn today_dataset_ros2_cdr_alignment(){
    let mut b=Builder::new(&Options::default(),AcquisitionId::mint()).unwrap();
    let n=ros::message(&hex(CDR_7000_6000),true,&mut b,true);
    assert_eq!((n,b.x.as_slice(),b.y.as_slice()),(Ok(2),[2,4].as_slice(),[3,5].as_slice()),"ROS2_CDR_FIELD_ALIGNMENT");
    assert_eq!((b.t.as_slice(),b.p.as_slice()),([1000007,1000006].as_slice(),[1,0].as_slice()));
}
// Shaped like UZH slider_close.bag and MVSEC indoor_flying: every event time has a 57/58 ns remainder.
fn rosmsg_ns(cdr:bool)->Vec<u8>{
    if cdr {return hex(CDR_7057_999999058);}
    let mut b=vec![0;16];
    for n in [8u32,8,2]{b.extend_from_slice(&n.to_le_bytes());}
    for (x,y,sec,nsec,p) in [(2u16,3u16,1u32,7057u32,1u8),(4,5,1,999_999_058,0)]{b.extend_from_slice(&x.to_le_bytes());b.extend_from_slice(&y.to_le_bytes());b.extend_from_slice(&sec.to_le_bytes());b.extend_from_slice(&nsec.to_le_bytes());b.push(p);}
    b
}
fn ns_opts()->Options{Options{timestamp_unit:Some("ns".into()),..Options::default()}}
#[test]
fn ros_default_refusal_of_sub_microsecond_times_names_the_ns_option(){
    for cdr in [false,true] {
        let mut b=Builder::new(&Options::default(),AcquisitionId::mint()).unwrap();
        let e=ros::message(&rosmsg_ns(cdr),cdr,&mut b,true).unwrap_err();
        assert!(e.contains("timestamp_unit=\"ns\""),"the refusal must name the option that keeps nanoseconds: {e}");
    }
}
#[test]
fn today_dataset_ros_ns_exact(){
    for cdr in [false,true] {
        let mut b=Builder::new(&Options::default(),AcquisitionId::mint()).unwrap();
        assert!(ros::message(&rosmsg_ns(cdr),cdr,&mut b,true).is_err_and(|e|e.contains("sub-microsecond")),"ROS_NS_DEFAULT_REFUSES");
        let mut b=Builder::new(&ns_opts(),AcquisitionId::mint()).unwrap();
        let n=ros::message(&rosmsg_ns(cdr),cdr,&mut b,true);
        assert_eq!((n,b.t.as_slice()),(Ok(2),[1_000_007_057,1_999_999_058].as_slice()),"ROS_NS_EXACT");
        assert_eq!((b.x.as_slice(),b.y.as_slice(),b.p.as_slice()),([2,4].as_slice(),[3,5].as_slice(),[1,0].as_slice()));
    }
}
#[test]
fn today_dataset_ros_ns_unit_recorded(){
    let mut b=Builder::new(&ns_opts(),AcquisitionId::mint()).unwrap();
    ros::message(&rosmsg_ns(false),false,&mut b,true).unwrap();
    let r=b.finish(0).unwrap();
    assert_eq!(r.time_unit,"ns","ROS_NS_UNIT_FIELD");
    assert_eq!(r.events.epoch_at(0).map(|e|e.tick_hz),Some(1_000_000_000),"ROS_NS_EPOCH");
    assert!(r.header.contains(&("dataset.time_unit".into(),"ns".into())),"ROS_NS_HEADER");
    let r=run(&[1,2,0,0,3],opts("atis")).unwrap();
    assert_eq!((r.time_unit,r.header.iter().find(|h|h.0=="dataset.time_unit").map(|h|h.1.as_str())),("us",Some("us")),"DATASET_US_UNIT");
}
#[test]
fn today_dataset_ns_ros_only(){
    let mut o=opts("atis");o.timestamp_unit=Some("ns".into());
    assert!(run(&[1,2,0,0,3],o).is_err_and(|e|e.contains("only to ROS")),"NS_ROS_ONLY");
    let mut o=opts("rosbag");o.timestamp_unit=Some("ms".into());
    assert!(run(b"#ROSBAG V2.0
",o).is_err_and(|e|e.contains("unsupported timestamp_unit")),"TIMESTAMP_UNIT_CHECKED");
}
#[test]
fn today_dataset_rosbag_header(){assert!(run(b"#ROSBAG V1.2\n",opts("rosbag")).is_err(),"ROSBAG_HEADER");}
#[test]
fn today_dataset_mcap_header(){assert!(run(b"\x89MCAP0\r\n\x89MCAP0\r\n",opts("ros2")).is_err(),"MCAP_REQUIRED_RECORDS");}
#[test]
fn today_dataset_numpy_header(){let b=npy("{'descr': '|O8', 'fortran_order': False, 'shape': (1,),}",&[0;8]);assert!(run(&b,opts("npy")).is_err(),"NUMPY_OBJECT_REFUSED");}

#[path="../examples/h5_cases.rs"]
mod h5_cases;
fn h5(layout:&str)->Recording {
    let p=std::env::temp_dir().join(format!("event-vision-sdk-spec-h5-{}-{layout}",std::process::id()));
    std::fs::write(&p,h5_cases::h5_case(layout)).unwrap();
    let result=open(&p,Options::default());std::fs::remove_file(p).unwrap();result.unwrap()
}
#[test]
fn today_dataset_hdf5_offset(){let r=h5("dsec");assert_eq!(r.events.t(),[101,102],"DSEC_OFFSET");assert_eq!(r.events.len(),2);}
#[test]
fn megapixel_name_rule(){
    for n in ["moorea_2019-06-21_001_427500000_487500000_td.h5","moorea_2019-01-30_000_td_671500000_731500000_td.h5"] {assert!(hdf5::megapixel_name(Path::new(n)),"{n}");}
    for n in ["moorea_2019-06-21_001_427500000_487500000_td.dat.h5","17-03-30_12-53-58_1037500000_1097500000_td.dat.h5","moorea_2019-06-21_001_427500000_td_bbox.h5","a_1_2_td.h5"] {assert!(!hdf5::megapixel_name(Path::new(n)),"{n}");}
    assert_eq!(crate::registry::read_options("1mpx").0,Some((1280,720)));
}
#[test]
fn tumvie_name_and_m3ed_stereo_select_rules(){
    for n in ["mocap-6dof-events_right.h5","loop-floor0-events_left.h5"] {assert!(hdf5::tumvie_name(Path::new(n)),"{n}");}
    for n in ["-events_right.h5","events_right.h5","events.h5","mocap_td.h5"] {assert!(!hdf5::tumvie_name(Path::new(n)),"{n}");}
    assert_eq!(crate::registry::read_options("tum-vie").0,Some((1280,720)));
    let c=vec!["prophesee/left".into(),"prophesee/right".into()];
    assert_eq!(hdf5::select(&c,&c,None).unwrap(),"prophesee/left");
    assert_eq!(hdf5::select(&c,&c,Some("prophesee/right")).unwrap(),"prophesee/right");
}
#[test]
fn today_dataset_hdf5_layout(){let r=h5("m3ed");assert_eq!(r.events.geometry,Geometry::new(1280,720),"M3ED_GEOMETRY");assert_eq!(r.events.x(),[2,4]);}
#[test]
fn today_dataset_hdf5_units(){let r=h5("mvsec");assert_eq!(r.events.t(),[1000000,2000000],"MVSEC_TIME_UNIT");}
#[test]
fn today_dataset_hdf5_rvt(){let r=h5("rvt");assert_eq!(r.events.geometry,Geometry::new(304,240),"RVT_GEOMETRY");assert_eq!(r.events.t(),[1,2]);}
// Columns stored in 3-event chunks, read chunk by chunk: regressions across chunk edges count, and an error names its record.
#[test]
fn today_dataset_hdf5_chunked_columns(){
    let r=h5("chunked");
    assert_eq!(r.events.x(),[1,2,3,4,5,6,7,8],"HDF5_CHUNKED_X");assert_eq!(r.events.y(),[9,8,7,6,5,4,3,2]);
    assert_eq!(r.events.p(),[1,0,1,1,0,0,1,0],"HDF5_CHUNKED_SIGNED");assert_eq!(r.events.t(),[1,2,5,4,6,6,3,9]);
    assert_eq!(r.time_regressions,2,"HDF5_CHUNK_EDGE_REGRESSIONS");
    let p=std::env::temp_dir().join(format!("event-vision-sdk-spec-h5-{}-chunked-bad",std::process::id()));
    std::fs::write(&p,h5_cases::h5_case("chunked_bad")).unwrap();
    let e=open(&p,Options{strict_geometry:true,..Options::default()});std::fs::remove_file(p).unwrap();
    assert!(e.as_ref().is_err_and(|e|e.ends_with("record 7: coordinate (400,10) outside 304x240")),"HDF5_CHUNKED_RECORD_ERROR: {e:?}");
}
// A planted event outside the geometry: whole reads and streams drop it onto the ledger; strict_geometry refuses the file.
#[test]
fn today_dataset_hdf5_out_of_frame_event_is_a_declared_drop(){
    let p=std::env::temp_dir().join(format!("event-vision-sdk-spec-h5-{}-out-of-frame",std::process::id()));
    std::fs::write(&p,h5_cases::h5_case("chunked_bad")).unwrap();
    let whole=open(&p,Options::default());
    let strict=open(&p,Options{strict_geometry:true,..Options::default()});
    let mut s=hdf5_stream(&p,Options::default()).unwrap().expect("HDF5_OUT_OF_FRAME_STREAMS");
    let mut x=Vec::new();
    while let Some((bx,..))=s.next(3).unwrap() {x.extend(bx);}
    let streamed=s.finish();
    std::fs::remove_file(p).unwrap();
    let lost=|r:&Recording|r.ledger.events_lost_by_cause().into_iter().find(|(c,_)|*c==Cause::OutOfGeometry).map(|(_,n)|n);
    let whole=whole.unwrap();
    assert_eq!(whole.events.x(),[1,2,3,4,5,6,7],"HDF5_OUT_OF_FRAME_DROPPED");
    assert_eq!(lost(&whole),Some(Count::exact(Unit::Events,1)),"HDF5_OUT_OF_FRAME_ON_LEDGER");
    assert!(whole.ledger.records().iter().any(|r|r.stage==Stage::Decode&&r.cause==Cause::OutOfGeometry),"HDF5_OUT_OF_FRAME_DECODE_STAGE");
    assert!(whole.header.iter().any(|(k,v)|k=="dataset.note"&&v=="out_of_geometry:1:dropped:304x240"),"HDF5_OUT_OF_FRAME_REASON");
    assert_eq!(x,[1,2,3,4,5,6,7],"HDF5_OUT_OF_FRAME_STREAM_DROPPED");
    let streamed=streamed.unwrap();
    assert_eq!(lost(&streamed),Some(Count::exact(Unit::Events,1)),"HDF5_OUT_OF_FRAME_STREAM_LEDGER");
    assert!(strict.as_ref().is_err_and(|e|e.ends_with("record 7: coordinate (400,10) outside 304x240")),"HDF5_STRICT_GEOMETRY_REFUSES: {strict:?}");
}
#[test]
fn today_dataset_hdf5_lzf_columns(){
    for layout in ["lzf","lzf_shuffle"] {
        let r=h5(layout);
        let x:Vec<u16>=(0..48).map(|i|1+i/8).collect();let y:Vec<u16>=(0..48).map(|i|9-i/16).collect();
        let p:Vec<u8>=(0..48).map(|i|if i%2==0{1}else{0}).collect();let t:Vec<i64>=(0..48).map(|i|1+i*2).collect();
        assert_eq!(r.events.x(),x,"HDF5_LZF_X {layout}");assert_eq!(r.events.y(),y,"HDF5_LZF_Y {layout}");
        assert_eq!(r.events.p(),p,"HDF5_LZF_P {layout}");assert_eq!(r.events.t(),t,"HDF5_LZF_T {layout}");
        assert_eq!(r.events.geometry,Geometry::new(304,240),"HDF5_LZF_GEOMETRY {layout}");
    }
}
// Opening for metadata reads no event column: a bad event is reported by the read, not by the probe.
#[test]
fn today_dataset_hdf5_probe_metadata_only(){
    let p=std::env::temp_dir().join(format!("event-vision-sdk-spec-h5-{}-probe",std::process::id()));
    std::fs::write(&p,h5_cases::h5_case("chunked_bad")).unwrap();
    let strict=Options{strict_geometry:true,..Options::default()};
    let probed=probe(&p,strict.clone());
    let full=open(&p,strict);std::fs::remove_file(p).unwrap();
    assert!(probed.as_ref().is_ok_and(|(r,complete)|!complete && r.events.is_empty() && r.events.geometry==Geometry::new(304,240)),"HDF5_PROBE_NO_DECODE: {probed:?}");
    assert!(full.is_err());
}
// MVSEC-shaped values: six DAVIS events from the first /davis/left/events message of indoor_flying1_data.bag, stored as
// MVSEC's HDF5 does (float64 x,y, seconds since the ROS epoch, polarity -1/+1). Expected nanoseconds are the exact
// rounding of each stored double, computed with Python's Fraction.
fn mvsec_real(o:Options)->Result<Recording>{
    let p=std::env::temp_dir().join(format!("event-vision-sdk-spec-h5-{}-mvsec-real-{}",std::process::id(),o.timestamp_unit.is_some()));
    std::fs::write(&p,h5_cases::h5_case("mvsec_real")).unwrap();
    let r=open(&p,o);std::fs::remove_file(p).unwrap();r
}
#[test]
fn today_dataset_hdf5_mvsec_real_values(){
    let us=mvsec_real(Options::default());
    assert!(us.as_ref().is_err_and(|e|e.contains("timestamp_unit='ns'")),"MVSEC_US_REFUSES_CLEARLY: {us:?}");
    let r=mvsec_real(Options{timestamp_unit:Some("ns".into()),..Options::default()});
    assert!(r.is_ok(),"MVSEC_NS_OPENS: {r:?}");let r=r.unwrap();
    assert_eq!(r.events.t(),[1504645177422858238,1504645177422967196,1504645177423180342,1504645177423341274,1504645177423368216,1504645177423442125],"MVSEC_NS_EXACT");
    assert_eq!(r.events.p(),[1,0,1,0,1,0],"MVSEC_SIGNED_POLARITY");
    assert_eq!(r.events.x(),[274,136,83,65,164,72]);assert_eq!(r.events.y(),[213,89,166,233,157,70]);
    assert_eq!(r.time_unit,"ns");
    assert_eq!(hdf5::exact_ns(1.0+f64::EPSILON),None,"SUB_NANOSECOND_DOUBLE_REFUSED");
}
#[test]
fn today_dataset_hdf5_unknown(){let names=vec!["event_representations_v2/data".into()];assert!(hdf5::select(&[],&names,None).is_err_and(|e|e.contains("event_representations_v2/data")),"HDF5_UNKNOWN_LAYOUT");}
#[test]
fn today_dataset_hdf5_truncated(){let p=std::env::temp_dir().join(format!("event-vision-sdk-spec-h5-cut-{}",std::process::id()));let bytes=h5_cases::h5_case("dsec");std::fs::write(&p,&bytes[..128]).unwrap();let r=open(&p,Options{geometry:Some((128,128)),..Options::default()});std::fs::remove_file(p).unwrap();assert!(r.is_err(),"HDF5_TRUNCATED");}
#[test]
fn today_dataset_mcap_crc(){assert!(ros::crc(1,b"damaged payload").is_err(),"MCAP_CRC");}
#[test]
fn today_dataset_epoch(){let r=run(&[1,2,0,0,3],opts("atis")).unwrap();assert_eq!(r.events.epoch_at(0).map(|e|e.tick_hz),Some(1_000_000),"DATASET_MICROSECOND_EPOCH");}

#[cfg(target_os="linux")]
#[test]
fn today_dataset_hdf5_library_lifetime() {
    const CHILD:&str="EVENT_VISION_SDK_HDF5_LIFETIME_CHILD";
    if std::env::var_os("EVENT_VISION_SDK_HDF5_LIFETIME_CHILD").is_none() {
        let out=std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact","tests::today_dataset_hdf5_library_lifetime","--nocapture"])
            .env(CHILD,"1").output().unwrap();
        assert!(out.status.success(),"HDF5_LIBRARY_LIFETIME: child {:?}\n{}\n{}",out.status,String::from_utf8_lossy(&out.stdout),String::from_utf8_lossy(&out.stderr));
        return;
    }
    std::thread::spawn(|| {
        let r=h5("dsec");assert_eq!(r.events.t(),[101,102],"HDF5 reader lifetime");
        eprintln!("HDF5 reader lifetime: public reader returned two exact events");
    }).join().unwrap();
    let names=std::env::var_os("EVENT_VISION_SDK_HDF5_LIBRARY").map(|p|vec![p])
        .unwrap_or_else(||vec!["libhdf5_serial.so".into(),"libhdf5.so".into(),"libhdf5.dylib".into(),"hdf5.dll".into()]);
    // Linux RTLD_NOLOAD (4) queries an existing mapping without loading the library anew.
    let lib=names.iter().find_map(|p|unsafe {
        libloading::os::unix::Library::open(Some(p),libloading::os::unix::RTLD_NOW|4).ok()
    }).unwrap_or_else(|| {
        eprintln!("HDF5 reader lifetime: reader unloaded the HDF5 library before thread cleanup");
        std::process::exit(17);
    });
    // A caller's existing file handle must survive another SDK read on the same library.
    let path=std::env::temp_dir().join(format!("event-vision-sdk-h5-foreign-{}",std::process::id()));
    let cpath=std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    unsafe {
        let create=lib.get::<unsafe extern "C" fn(*const std::ffi::c_char,u32,i64,i64)->i64>(b"H5Fcreate\0").unwrap();
        let valid=lib.get::<unsafe extern "C" fn(i64)->i32>(b"H5Iis_valid\0").unwrap();
        let close=lib.get::<unsafe extern "C" fn(i64)->i32>(b"H5Fclose\0").unwrap();
        let file=create(cpath.as_ptr(),2,0,0);assert!(file>=0,"HDF5 reader lifetime");
        assert_eq!(h5("dsec").events.t(),[101,102],"HDF5 reader lifetime");
        assert!(valid(file)>0,"HDF5 reader lifetime: reader closed a caller-owned file");
        assert_eq!(close(file),0,"HDF5 reader lifetime");
    }
    std::fs::remove_file(path).unwrap();
}



#[path="signed_fixtures.rs"]
mod signed_fixtures;
fn signed_h5(kind:&str)->Result<Recording>{
    let path=std::env::temp_dir().join(format!("event-vision-sdk-realshape-signed-{}-{kind}.h5",std::process::id()));
    std::fs::write(&path,signed_fixtures::signed_fixture(kind)).unwrap();
    let result=open(&path,Options::default());std::fs::remove_file(path).unwrap();result
}
#[test]
fn today_dataset_hdf5_signed_polarity(){
    let result=signed_h5("signed");
    assert!(result.is_ok(),"HDF5_SIGNED_POLARITY: {result:?}");
    let r=result.unwrap();
    assert_eq!(r.events.p(),[0,1,0,1],"HDF5_SIGNED_VALUES");
    assert_eq!(r.events.x(),[12,13,14,15]);assert_eq!(r.events.y(),[22,23,24,25]);
    assert_eq!(r.events.t(),[8,7,10,11]);
    assert!(r.ledger.to_json().contains("hdf5.polarity:signed_minus1_plus1_to_0_1"),"HDF5_SIGNED_ANNOTATION");
}
#[test]
fn today_dataset_hdf5_mixed_polarity(){
    let result=signed_h5("mixed");
    assert!(matches!(result,Err(ref e) if e.contains("mixed signed/binary HDF5 polarity")),"HDF5_MIXED_POLARITY: {result:?}");
}
#[test]
fn today_dataset_hdf5_invalid_polarity(){
    assert!(signed_h5("invalid").is_err(),"HDF5_INVALID_POLARITY");
    for kind in ["binary","positive"] {
        let r=signed_h5(kind).unwrap();
        assert_eq!(r.events.p(),if kind=="binary" {vec![0,1,0,1]} else {vec![1,1,1,1]});
        assert!(r.ledger.to_json().contains("hdf5.polarity:binary_0_1"),"HDF5_BINARY_ANNOTATION");
    }
}

#[test]
fn today_dataset_hdf5_signed_scope(){
    let result=signed_h5("root");assert!(result.is_ok(),"HDF5_SIGNED_ROOT: {result:?}");let r=result.unwrap();assert_eq!(r.events.p(),[0,1],"HDF5_SIGNED_ROOT");
    for kind in ["dsec","m3ed","compound"] {
        assert!(signed_h5(kind).is_err(),"HDF5_SIGNED_SCOPE: {kind}");
    }
}

#[test]
fn today_dataset_reader_refuses_a_file_past_the_event_limit_before_keeping_it() {
    let mut b=a2();
    for t in [8u32,9] {b.extend_from_slice(&0x0303u32.to_be_bytes());b.extend_from_slice(&t.to_be_bytes());}
    let e=run(&b,Options{max_events:Some(2),..opts("aedat2")}).err().unwrap_or_default();
    assert!(e.contains("more than 2 events"),"DATASET_EVENT_LIMIT_MUST_REFUSE: {e:?}");
    assert_eq!(run(&b,Options{max_events:Some(3),..opts("aedat2")}).unwrap().events.len(),3);
}
fn davis(x:u32,y:u32,p:u32,t:u32)->[u8;8]{let mut e=[0u8;8];e[..4].copy_from_slice(&((y<<22)|(x<<12)|(p<<11)).to_be_bytes());e[4..].copy_from_slice(&t.to_be_bytes());e}
#[test]
fn today_dataset_aedat2_davis240c_takes_its_geometry_from_the_chip_line(){
    let mut b=b"#!AER-DAT2.0\r\n# AEChip: eu.seebetter.ini.chips.davis.DAVIS240C\r\n".to_vec();
    b.extend_from_slice(&davis(200,100,1,7));b.extend_from_slice(&davis(239,179,0,9));
    let r=run(&b,Options{format:Some("aedat2".into()),..Options::default()});
    let r=r.unwrap_or_else(|e|panic!("AEDAT2_DAVIS240C_GEOMETRY_FROM_AECHIP: {e}"));
    assert_eq!((r.events.as_slice().geometry,r.events.x().to_vec(),r.events.y().to_vec()),(Geometry::new(240,180),vec![200,239],vec![100,179]),"AEDAT2_DAVIS240C_GEOMETRY_FROM_AECHIP");
    let refused=run(&b,Options{format:Some("aedat2".into()),geometry:Some((346,260)),..Options::default()});
    assert!(refused.is_err(),"a caller geometry that disagrees with the chip line is refused");
}
#[test]
fn today_dataset_aedat2_cut_last_record_keeps_the_whole_records_and_declares_the_cut(){
    let mut b=a2();b.extend_from_slice(&0x0102u32.to_be_bytes());b.extend_from_slice(&[0,0,0]);
    let r=run(&b,opts("aedat2")).unwrap_or_else(|e|panic!("AEDAT2_CUT_LAST_RECORD_MUST_BE_SALVAGED: {e}"));
    assert_eq!(r.events.t(),[7],"AEDAT2_CUT_LAST_RECORD_KEEPS_THE_WHOLE_ONES");
    let cut=r.ledger.records().iter().find(|x|x.cause==Cause::TruncatedStream).map(|x|(x.bytes,x.first_offset));
    assert_eq!(cut,Some((7,Some(b.len() as u64-7))),"AEDAT2_CUT_MUST_BE_DECLARED");
}
#[test]
fn today_dataset_aedat2_dvs128_convention(){
    let jaer=run(&a2(),opts("aedat2")).unwrap();
    assert_eq!((jaer.events.x(),jaer.events.y(),jaer.events.p(),jaer.events.t()),([126].as_slice(),[3].as_slice(),[0].as_slice(),[7].as_slice()),"DVS128_DEFAULT_MUST_BE_THE_JAER_RULE");
    assert!(jaer.header.iter().any(|(k,v)|k=="aedat2.convention"&&v=="jaer"),"DVS128_RECORDING_MUST_NAME_THE_CONVENTION");
    let named=run(&a2(),Options{convention:Some("jaer".into()),..opts("aedat2")}).unwrap();
    assert_eq!((named.events.x(),named.events.p()),(jaer.events.x(),jaer.events.p()));
    let raw=run(&a2(),Options{convention:Some("raw".into()),..opts("aedat2")}).unwrap();
    assert_eq!((raw.events.x(),raw.events.y(),raw.events.p(),raw.events.t()),([1].as_slice(),[3].as_slice(),[1].as_slice(),[7].as_slice()),"DVS128_RAW_MUST_KEEP_THE_STORED_BITS");
    assert!(raw.header.iter().any(|(k,v)|k=="aedat2.convention"&&v=="raw"));
}
#[test]
fn today_dataset_aedat2_convention_refusals(){
    let e=run(&a2(),Options{convention:Some("tonic".into()),..opts("aedat2")}).err().unwrap_or_default();
    assert!(e.contains("convention")&&e.contains("jaer")&&e.contains("raw"),"DVS128_UNKNOWN_CONVENTION_MUST_REFUSE: {e:?}");
    let mut b=b"#!AER-DAT2.0\r\n# AEChip: DAVIS\r\n".to_vec();b.extend_from_slice(&davis(5,6,1,9));
    for c in ["jaer","raw"]{
        let e=run(&b,Options{format:Some("aedat2".into()),chip:Some("davis".into()),geometry:Some((346,260)),convention:Some(c.into()),..Options::default()}).err().unwrap_or_default();
        assert!(e.contains("convention")&&e.contains("DVS128"),"DAVIS_CONVENTION_MUST_REFUSE: {e:?}");
    }
    let e=run(&a3(),Options{convention:Some("raw".into()),..opts("aedat3")}).err().unwrap_or_default();
    assert!(e.contains("convention")&&e.contains("AEDAT2"),"NON_AEDAT2_CONVENTION_MUST_REFUSE: {e:?}");
}

fn es_file(kind:u8,body:&[u8])->Vec<u8>{let mut b=b"Event Stream\x02\x00\x00".to_vec();b.push(kind);b.extend_from_slice(&[0x40,1,0xf0,0]);b.extend_from_slice(body);b}
#[test]
fn es_dvs_overflow_reset_and_time(){
    let f=es_file(1,&[0x03,5,0,6,0,0xfe,0xff,0x04,7,0,8,0]);
    let r=run(&f,Options::default()).unwrap();
    assert_eq!((r.events.x(),r.events.y(),r.events.p()),([5,7].as_slice(),[6,8].as_slice(),[1,0].as_slice()));
    assert_eq!(r.events.t(),[1,1+127+2]);
    assert!(!r.ledger.records().iter().any(|x|x.cause==unievent_evidence::Cause::TruncatedStream));
}
#[test]
fn es_atis_keeps_dvs_events_and_counts_overflow(){
    let f=es_file(2,&[0x06,5,0,6,0,0xfe,0x05,9,0,9,0,0x08,7,0,8,0]);
    let r=run(&f,Options::default()).unwrap();
    assert_eq!((r.events.x(),r.events.p()),([5,7].as_slice(),[1,0].as_slice()));
    assert_eq!(r.events.t(),[1,1+126+1+2]);
    assert!(r.header.iter().any(|(k,v)|k=="es.atis_threshold_crossings_not_events"&&v=="1"));
}
#[test]
fn es_refuses_types_without_polarity_and_other_versions(){
    for k in [0u8,3,4]{assert!(run(&es_file(k,&[]),Options::default()).is_err());}
    let mut f=es_file(1,&[]);f[12]=1;assert!(run(&f,Options::default()).is_err());
}
#[test]
fn es_cut_event_is_recorded(){
    let f=es_file(1,&[0x02,5,0,6,0,0x02,7]);
    let r=run(&f,Options::default()).unwrap();
    assert_eq!(r.events.x(),[5]);
    assert!(r.ledger.records().iter().any(|x|x.cause==unievent_evidence::Cause::TruncatedStream));
}

fn pq_file(name:&str,schema:&str,cols:&[(Vec<i64>,Option<(Vec<i16>,Vec<i16>)>)])->std::path::PathBuf{
    use parquet::data_type::{Int32Type,Int64Type};
    use parquet::file::{properties::WriterProperties,writer::SerializedFileWriter};
    let p=std::env::temp_dir().join(format!("{name}_{}.parquet",std::process::id()));
    let s=std::sync::Arc::new(parquet::schema::parser::parse_message_type(schema).unwrap());
    let mut w=SerializedFileWriter::new(std::fs::File::create(&p).unwrap(),s,std::sync::Arc::new(WriterProperties::builder().build())).unwrap();
    let mut g=w.next_row_group().unwrap();
    for (v,lv) in cols{
        let mut c=g.next_column().unwrap().unwrap();
        let (d,r)=match lv{Some((d,r))=>(Some(d.as_slice()),Some(r.as_slice())),None=>(None,None)};
        match c.untyped(){
            parquet::column::writer::ColumnWriter::Int32ColumnWriter(_)=>{let n:Vec<i32>=v.iter().map(|&x|x as i32).collect();c.typed::<Int32Type>().write_batch(&n,d,r).unwrap();}
            _=>{c.typed::<Int64Type>().write_batch(v,d,r).unwrap();}
        }
        c.close().unwrap();
    }
    g.close().unwrap();w.close().unwrap();p
}
#[test]
fn parquet_flat_columns_read_in_order(){
    let p=pq_file("flat","message e { required int32 x; required int32 y; required int32 p; required int64 t; }",&[(vec![1,2],None),(vec![3,4],None),(vec![0,1],None),(vec![10,20],None)]);
    let r=crate::open(&p,Options{geometry:Some((8,8)),..Options::default()}).unwrap();
    std::fs::remove_file(&p).unwrap();
    assert_eq!((r.events.x(),r.events.y(),r.events.p(),r.events.t()),([1,2].as_slice(),[3,4].as_slice(),[0,1].as_slice(),[10,20].as_slice()));
}
#[test]
fn parquet_list_columns_join_rows(){
    let lv=||Some((vec![3i16,3,3],vec![0i16,1,0]));
    let l=|n:&str,ty:&str|format!("optional group {n} (LIST) {{ repeated group list {{ optional {ty} element; }} }}");
    let sc=format!("message e {{ {} {} {} {} }}",l("t","int64"),l("x","int32"),l("y","int32"),l("p","int32"));
    let p=pq_file("list",&sc,&[(vec![5,6,1],lv()),(vec![1,2,3],lv()),(vec![4,5,6],lv()),(vec![0,1,1],lv())]);
    let r=crate::open(&p,Options{geometry:Some((8,8)),..Options::default()}).unwrap();
    std::fs::remove_file(&p).unwrap();
    assert_eq!(r.events.x(),[1,2,3]);assert_eq!(r.events.t(),[5,6,1]);assert_eq!(r.time_regressions,1);
    assert!(r.header.iter().any(|(k,v)|k=="parquet.rows"&&v=="2"));
}
#[test]
fn parquet_without_geometry_or_event_columns_is_refused(){
    let p=pq_file("nog","message e { required int32 x; required int32 y; required int32 p; required int64 t; }",&[(vec![1],None),(vec![3],None),(vec![0],None),(vec![10],None)]);
    assert!(crate::open(&p,Options::default()).is_err());
    std::fs::remove_file(&p).unwrap();
    let p=pq_file("nop","message e { required int32 x; required int32 y; required int64 t; }",&[(vec![1],None),(vec![3],None),(vec![10],None)]);
    assert!(crate::open(&p,Options{geometry:Some((8,8)),..Options::default()}).is_err());
    std::fs::remove_file(&p).unwrap();
}
