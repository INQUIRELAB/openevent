//! Opt-in paced EVT21 source for the exact live Session consumers. It never opens camera devices.
#[cfg(target_os="linux")]
mod linux {
    use std::io;
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use unievent_backend::{Backend, Control, NoControl, Poll};
    use unievent_contract::*;
    use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, Each, StreamId};
    use unievent_evt::{Decoder, Evt21Decoder, EvtFormat, TimeBase, WordOrder};

    struct Chunk { from: usize, to: usize, ticks: (u64,u64), events: u64 }
    pub struct Paced {
        bytes: Vec<u8>, chunks: Vec<Chunk>, pos: usize, seq: u64, phase: u8,
        anchor: Option<Instant>, t0: Instant, boot: u64, epoch: u64, stopping: bool,
    }
    impl Paced {
        pub fn open(path: &str, t0: Instant) -> Result<Self,String> {
            if !std::path::Path::new(path).is_absolute() { return Err("replay needs an absolute RAW path".into()); }
            let file = std::fs::read(path).map_err(|e| format!("replay {path}: {e}"))?;
            let mut reader = file.as_slice();
            let header = unievent_raw::RawHeader::read(&mut reader).map_err(|e| format!("replay header: {e}"))?;
            let spec = header.format_spec().map_err(|e| format!("replay format: {e:?}"))?;
            if spec.format != EvtFormat::Evt21 || spec.word_order != WordOrder::Native {
                return Err("live replay requires native-order EVT21".into());
            }
            if spec.geometry != Some(unievent_core::Geometry::new(320,320)) {
                return Err("live replay requires a 320x320 fixture; remap other geometries explicitly".into());
            }
            let bytes = file[header.header_bytes as usize..].to_vec();
            if bytes.len()%8 != 0 { return Err("replay partial EVT21 word".into()); }
            let mut ranges = Vec::new();
            let (mut from, mut first_hi) = (0, None);
            for (i,raw) in bytes.chunks_exact(8).enumerate() {
                let at = i*8;
                let w = u64::from_le_bytes(raw.try_into().unwrap());
                let hi = ((w>>60)==8).then_some(((w>>32)&0x0fff_ffff)<<6);
                if at>from && (at-from>=60_000 || hi.zip(first_hi).is_some_and(|(a,b)| a>=b+1_000)) {
                    ranges.push((from,at)); from=at; first_hi=None;
                }
                if first_hi.is_none() { first_hi=hi; }
            }
            if from<bytes.len() { ranges.push((from,bytes.len())); }
            let mut decoder = Evt21Decoder::new().with_geometry(320,320).with_time_base(TimeBase::Absolute);
            let mut last=0;
            let chunks: Vec<_> = ranges.into_iter().map(|(from,to)| {
                let (mut lo,mut hi,mut events)=(u64::MAX,last,0);
                decoder.decode(&bytes[from..to], &mut Each(|_x,_y,_p,t| { lo=lo.min(t as u64); hi=hi.max(t as u64); events+=1; }));
                hi=hi.max(decoder.last_time_high_us().unwrap_or(hi));
                if lo==u64::MAX {lo=last;}
                last=hi;
                Chunk { from,to,ticks:(lo,hi),events }
            }).collect();
            if chunks.is_empty() {return Err("empty replay".into());}
            eprintln!("{}", serde_json::json!({"t":"studio_replay","path":path,"bytes":bytes.len(),"packets":chunks.len(),"events":chunks.iter().map(|c|c.events).sum::<u64>(),"first_sensor_us":chunks[0].ticks.0,"last_sensor_us":chunks.last().unwrap().ticks.1,"pacing":"1x sensor timestamps; <=1ms or 60000-byte packets"}));
            Ok(Self {bytes,chunks,pos:0,seq:0,phase:0,anchor:None,t0,boot:1,epoch:1,stopping:false})
        }
        fn decl(&self) -> BackendContract<'static> {
            BackendContract {
                identity: Identity {stream:StreamId(0x53545544),boot:BootId(self.boot),sensor:"Studio opted-in EVT21 replay",serial:None,versions:&[]},
                acquisition: Acquisition {boundary:Boundary::SensorWords,format:"EVT21",preservation:Preservation::ByteExact,aux:&[]},
                observation: Observation {counters:&[],blind_spots:&["losses before the supplied RAW fixture"]},
                clock: ClockContract {tick_hz:1_000_000,epochs:&["recording start"],lateness:None,host_stamps:None},
                configuration:&[],
                resources: Resources {max_rate:None,scratch:&[],bus:"file",memory:"owned EVT21 payload and bounded packet indices",max_packet:1<<16},
                integrity: Integrity {raw:Coverage::Packet,decoded:Coverage::Packet},
            }
        }
        fn packet<'a>(&self,record:Record<'a>,ticks:Option<(u64,u64)>) -> Packet<'a> {
            Packet {stream:StreamId(0x53545544),boot:BootId(self.boot),contract:self.decl().digest(),seq:self.seq,clock_epoch:ClockEpochId(self.epoch),tick_hz:1_000_000,ticks,config:ConfigRef::Transition(ConfigEpochId(0)),coverage:Coverage::Packet,evidence:(&[][..]).into(),extensions:Extensions::NONE,record}
        }
    }
    impl Backend<'static> for Paced {
        fn contract(&self)->BackendContract<'static> {self.decl()}
        fn control(&self)->Arc<dyn Control> {Arc::new(NoControl)}
        fn stop(&mut self) {self.stopping=true;}
        fn finished(&self)->bool {self.phase==3&&!self.stopping}
        fn restart(&mut self)->io::Result<()> {self.pos=0;self.seq=0;self.phase=0;self.anchor=None;self.boot+=1;self.epoch=1;self.stopping=false;Ok(())}
        fn poll(&mut self,deadline:Instant)->io::Result<Poll<'_>> {
            if self.phase==3 {return Ok(Poll::Ended);}
            if self.phase==0 {self.phase=1;self.seq+=1;return Ok(Poll::Packet(self.packet(Record::Clock {wrap_bits:34,reason:ClockReason::Declared},None)));}
            if self.pos==self.chunks.len()&&!self.stopping {
                // A continuous stimulus: name the timestamp restart before its first bytes. No camera retry gap.
                self.pos=0;self.anchor=None;self.epoch+=1;self.seq+=1;
                return Ok(Poll::Packet(self.packet(Record::Clock {wrap_bits:34,reason:ClockReason::Restart},None)));
            }
            if self.stopping {
                self.phase=3;self.seq+=1;
                return Ok(Poll::Packet(self.packet(Record::End {last_committed_seq:self.seq-1,tail:StreamTail::Uncertain(unievent_core::count::Count::at_least(unievent_core::Unit::Events,0))},None)));
            }
            let c=&self.chunks[self.pos];
            let anchor=*self.anchor.get_or_insert_with(Instant::now);
            let due=anchor+Duration::from_micros(c.ticks.0.saturating_sub(self.chunks[0].ticks.0));
            let now=Instant::now();
            if due>deadline {std::thread::sleep(deadline.saturating_duration_since(now));return Ok(Poll::Pending);}
            std::thread::sleep(due.saturating_duration_since(now));
            crate::perf::observe("replay_release_late",due.elapsed().as_micros() as u64);
            crate::perf::gauge("sensor_anchor_us",self.chunks[0].ticks.0 as i64);
            crate::perf::gauge("sensor_clock_epoch",self.epoch as i64);
            crate::perf::gauge("sensor_anchor_mono_us",anchor.duration_since(self.t0).as_micros() as i64);
            crate::perf::count("replay_events_released",c.events);
            self.pos+=1;self.seq+=1;
            Ok(Poll::Packet(self.packet(Record::RawPacket(&self.bytes[c.from..c.to]),Some(c.ticks))))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn replay_is_paced_and_releases_original_words_without_camera_access() {
            let path=std::env::temp_dir().join(format!("studio-paced-replay-{}.raw",std::process::id()));
            let mut bytes=b"% evt 2.1\n% format EVT21;height=320;width=320\n% endianness little\n% end\n".to_vec();
            let words=[0x8000000000000000u64, 1u64, 0x8000030d00000000u64, 1u64];
            for w in words {bytes.extend_from_slice(&w.to_le_bytes());}
            std::fs::write(&path,&bytes).unwrap();
            let mut b=Paced::open(path.to_str().unwrap(),Instant::now()).unwrap();
            std::fs::remove_file(path).unwrap();
            assert!(matches!(b.poll(Instant::now()).unwrap(),Poll::Packet(Packet {record:Record::Clock {..},..})));
            let first=b.poll(Instant::now()+Duration::from_millis(1)).unwrap();
            match first {Poll::Packet(Packet {record:Record::RawPacket(raw),ticks,..}) => {assert_eq!(raw,&bytes[bytes.len()-32..bytes.len()-16]);assert_eq!(ticks,Some((0,0)));},_=>panic!("first raw packet")}
            assert!(matches!(b.poll(Instant::now()+Duration::from_millis(1)).unwrap(),Poll::Pending));
            let last=b.poll(Instant::now()+Duration::from_millis(100)).unwrap();
            match last {Poll::Packet(Packet {record:Record::RawPacket(raw),ticks,..}) => {assert_eq!(raw,&bytes[bytes.len()-16..]);assert_eq!(ticks,Some((49_984,49_984)));},_=>panic!("last raw packet")}
            assert!(matches!(b.poll(Instant::now()).unwrap(),Poll::Packet(Packet {record:Record::Clock {reason:ClockReason::Restart,..},clock_epoch:ClockEpochId(2),..})));
            b.stop();
            assert!(matches!(b.poll(Instant::now()).unwrap(),Poll::Packet(Packet {record:Record::End {..},..})));
            assert!(!b.finished());
        }
    }
}
#[cfg(target_os="linux")]
pub use linux::Paced;
