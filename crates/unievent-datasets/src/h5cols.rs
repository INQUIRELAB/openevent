//! Bulk HDF5 event columns: typed copies straight into the output columns, validated in the same pass.
//! A chunked column whose only filter is LZF or Blosc is read chunk by chunk from the file and decoded on
//! worker threads by that plugin's own filter function. HDF5 itself is called only from the opening thread.
use crate::numpy::Scalar;
use crate::Result;
use std::ffi::c_void;
use std::sync::Mutex;

/// What every value of a column must satisfy.
#[derive(Clone,Copy)]
pub(crate) enum Check { Below(u16), Polarity, Time(i64) }

/// One decoded run of a column, in file order.
#[derive(Default,Debug)]
pub(crate) struct Stats { pub bad:Option<(usize,i64)>, pub neg:bool, pub zero:bool, pub regressions:u64, pub first:Option<i64>, pub last:Option<i64> }

pub(crate) type FilterFn=unsafe extern "C" fn(u32,usize,*const u32,usize,*mut usize,*mut *mut c_void)->usize;
pub(crate) struct Filter { pub func:Option<FilterFn>, pub flags:u32, pub cd:Vec<u32>, pub blosc:bool }
pub(crate) struct Chunk { pub addr:u64, pub size:u64, pub mask:u32 }
/// Where a column's stored bytes come from.
pub(crate) enum Source<'a> {
    Memory(Vec<u8>),
    Chunks { file:&'a std::fs::File, chunks:Vec<Chunk>, chunk:usize, filter:Option<Filter> },
}

pub(crate) trait Elem: Copy+Default+Send+Sync+'static {
    fn fill(raw:&[u8], s:&Scalar, check:Check, start:usize, out:&mut [Self]) -> Result<Stats>;
    fn native_bytes(s:&Scalar)->bool;
    fn scan(s:&Scalar, check:Check, start:usize, out:&mut [Self]) -> Result<Stats>;
}

fn copy_native<T:Copy>(raw:&[u8], out:&mut [T]) {
    let n=std::mem::size_of_val(out);
    // SAFETY: `out` is n bytes of plain integers, `raw` holds at least n bytes (checked by the caller), and they do not overlap.
    unsafe {std::ptr::copy_nonoverlapping(raw.as_ptr(),out.as_mut_ptr().cast::<u8>(),n)}
}
fn native(s:&Scalar, kind:u8, size:usize)->bool {s.kind==kind && s.size==size && s.big==cfg!(target_endian="big")}

impl Elem for u16 {
    fn fill(raw:&[u8], s:&Scalar, check:Check, start:usize, out:&mut [u16]) -> Result<Stats> {
        let Check::Below(limit)=check else {return Err("coordinate column check".into())};
        let mut st=Stats::default();
        if Self::native_bytes(s) {
            copy_native(raw,out);
            return Self::scan(s,check,start,out);
        } else {
            for (i,o) in out.iter_mut().enumerate() {
                let v=s.integer(&raw[i*s.size..],"us")?;
                if (0..limit as i64).contains(&v) {*o=v as u16} else {*o=u16::MAX; if st.bad.is_none() {st.bad=Some((start+i,v));}}
            }
        }
        Ok(st)
    }
    fn native_bytes(s:&Scalar)->bool {native(s,b'u',2)}
    fn scan(_:&Scalar, check:Check, start:usize, out:&mut [u16]) -> Result<Stats> {
        let Check::Below(limit)=check else {return Err("coordinate column check".into())};
        let mut st=Stats::default();
        if out.iter().copied().fold(0,u16::max)>=limit {
            let i=out.iter().position(|&v|v>=limit).unwrap();st.bad=Some((start+i,out[i] as i64));
        }
        Ok(st)
    }
}

/// Polarity is stored as 0 or 1; a stored -1 is kept as 0xFF until the caller decides whether the layout is signed.
impl Elem for u8 {
    fn fill(raw:&[u8], s:&Scalar, check:Check, start:usize, out:&mut [u8]) -> Result<Stats> {
        let Check::Polarity=check else {return Err("polarity column check".into())};
        let mut st=Stats::default();
        if Self::native_bytes(s) {
            copy_native(raw,out);
            return Self::scan(s,check,start,out);
        } else {
            for (i,o) in out.iter_mut().enumerate() {
                match s.integer(&raw[i*s.size..],"us")? {
                    0=>{st.zero=true;*o=0}, 1=>*o=1, -1=>{st.neg=true;*o=0xFF},
                    v=>if st.bad.is_none() {st.bad=Some((start+i,v));},
                }
            }
        }
        Ok(st)
    }
    fn native_bytes(s:&Scalar)->bool {s.size==1 && matches!(s.kind,b'u'|b'i'|b'b'|b'?')}
    fn scan(s:&Scalar, check:Check, start:usize, out:&mut [u8]) -> Result<Stats> {
        let Check::Polarity=check else {return Err("polarity column check".into())};
        let mut st=Stats::default();
        let signed=s.kind==b'i';
        let seen=out.iter().fold(0u8,|a,&v|a|(v==0) as u8|((signed && v==0xFF) as u8)<<1|((v>1 && !(signed && v==0xFF)) as u8)<<2);
        st.zero=seen&1!=0;st.neg=seen&2!=0;
        if seen&4!=0 {
            let i=out.iter().position(|&v|v>1 && !(signed && v==0xFF)).unwrap();
            st.bad=Some((start+i,if signed {out[i] as i8 as i64} else {out[i] as i64}));
        }
        Ok(st)
    }
}

impl Elem for i64 {
    fn fill(raw:&[u8], s:&Scalar, check:Check, start:usize, out:&mut [i64]) -> Result<Stats> {
        let Check::Time(offset)=check else {return Err("time column check".into())};
        if Self::native_bytes(s) {
            copy_native(raw,out);
            return Self::scan(s,check,start,out);
        }
        for (i,o) in out.iter_mut().enumerate() {*o=s.integer(&raw[i*s.size..],"us")?.checked_add(offset).ok_or("HDF5 time offset overflow")?;}
        Ok(Stats {regressions:out.windows(2).filter(|w|w[1]<w[0]).count() as u64,first:out.first().copied(),last:out.last().copied(),..Stats::default()})
    }
    fn native_bytes(s:&Scalar)->bool {native(s,b'i',8)}
    fn scan(_:&Scalar, check:Check, _start:usize, out:&mut [i64]) -> Result<Stats> {
        let Check::Time(offset)=check else {return Err("time column check".into())};
        if offset!=0 {for v in out.iter_mut() {*v=v.checked_add(offset).ok_or("HDF5 time offset overflow")?;}}
        Ok(Stats {regressions:out.windows(2).filter(|w|w[1]<w[0]).count() as u64,first:out.first().copied(),last:out.last().copied(),..Stats::default()})
    }
}

static BLOSC_PLUGIN:Mutex<()>=Mutex::new(());

pub type ColumnProvider=fn(usize)->(Vec<u16>,Vec<u16>,Vec<u8>,Vec<i64>);
static PROVIDER:std::sync::OnceLock<ColumnProvider>=std::sync::OnceLock::new();

pub fn set_column_provider(f:ColumnProvider) {let _=PROVIDER.set(f);}

fn columns(n:usize)->(Vec<u16>,Vec<u16>,Vec<u8>,Vec<i64>) {
    if let Some(f)=PROVIDER.get() {
        let c=f(n);
        if c.0.len()==n && c.1.len()==n && c.2.len()==n && c.3.len()==n {return c;}
    }
    (vec![0u16;n],vec![0u16;n],vec![0u8;n],vec![0i64;n])
}

unsafe extern "C" {fn malloc(n:usize)->*mut c_void; fn free(p:*mut c_void);}

#[cfg(unix)]
pub(crate) fn read_at(file:&std::fs::File, buf:&mut [u8], at:u64)->Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file,buf,at).map_err(|e|format!("reading HDF5 chunk: {e}"))
}
#[cfg(not(unix))]
pub(crate) fn read_at(_:&std::fs::File, _:&mut [u8], _:u64)->Result<()> {Err("direct chunk reads need a Unix file API".into())}

fn one<T:Elem>(src:&Source, s:&Scalar, check:Check, start:usize, out:&mut [T], scratch:&mut Vec<u8>)->Result<Stats> {
    let need=out.len()*s.size;
    match src {
        Source::Memory(raw)=>T::fill(&raw[start*s.size..start*s.size+need],s,check,start,out),
        Source::Chunks{file,chunks,chunk,filter}=>chunk_into(file,&chunks[start/chunk],*chunk,filter.as_ref(),s,check,start,out,scratch),
    }
}

struct Native { dctx:Option<zstd::zstd_safe::DCtx<'static>>, comp:Vec<u8>, tmp:Vec<u8>, tx:Vec<u8>, out:Vec<u8> }
thread_local! {static NATIVE:std::cell::RefCell<Native>=const {std::cell::RefCell::new(Native{dctx:None,comp:Vec::new(),tmp:Vec::new(),tx:Vec::new(),out:Vec::new()})};}

fn room(v:&mut Vec<u8>,n:usize)->&mut [u8] {if v.len()<n {v.resize(n,0);} &mut v[..n]}

#[allow(clippy::too_many_arguments)]
fn own_blosc<T:Elem>(file:&std::fs::File, c:&Chunk, size:usize, full:usize, off:usize, s:&Scalar, check:Check, start:usize, out:&mut [T])->Option<Result<Stats>> {
    NATIVE.with_borrow_mut(|n|{
        let Native{dctx,comp,tmp,tx,out:dec}=n;
        let comp=room(comp,size);
        if let Err(e)=read_at(file,comp,c.addr) {return Some(Err(e));}
        let dctx=dctx.get_or_insert_with(zstd::zstd_safe::DCtx::create);
        if off==0 && T::native_bytes(s) && std::mem::size_of_val(out)==full {
            let direct=unsafe{std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(),full)};
            blosc(comp,direct,dctx,tmp,tx)?;
            return Some(T::scan(s,check,start,out));
        }
        let dec=room(dec,full);
        blosc(comp,dec,dctx,tmp,tx)?;
        Some(T::fill(&dec[off..off+out.len()*s.size],s,check,start,out))
    })
}

pub(crate) fn blosc_native(h:&[u8])->bool {
    let Some(h)=h.get(..16) else {return false};
    if h[0]!=2 || h[3]==0 {return false;}
    if h[2]&0x02!=0 {h[2]&0x0D==0} else {h[2]>>5==4 && h[2]&0x18==0x10 && h[2]&0x05!=0x05}
}

fn word(b:&[u8],i:usize)->usize {u32::from_le_bytes([b[i],b[i+1],b[i+2],b[i+3]]) as usize}

fn unshuffle_bytes(src:&[u8], out:&mut [u8], ts:usize) {
    if ts==1 {out.copy_from_slice(src);return;}
    let n=out.len()/ts;
    #[cfg(target_arch="x86_64")]
    if n%16==0 && matches!(ts,2|4|8) {
        simd::bytes(src,out,ts);
        return;
    }
    for j in 0..ts {
        let plane=&src[j*n..(j+1)*n];
        for i in 0..n {out[i*ts+j]=plane[i];}
    }
}

pub(crate) fn blosc(src:&[u8], out:&mut [u8], dctx:&mut zstd::zstd_safe::DCtx<'static>, tmp:&mut Vec<u8>, tx:&mut Vec<u8>)->Option<()> {
    let h=src.get(..16)?;
    let (flags,ts,nbytes,bsize)=(h[2],h[3] as usize,word(h,4),word(h,8));
    if h[0]!=2 || nbytes!=out.len() || word(h,12)!=src.len() || ts==0 || bsize==0 {return None;}
    if flags&0x02!=0 {
        if flags&0x0D!=0 || src.len()!=nbytes+16 {return None;}
        out.copy_from_slice(&src[16..]);return Some(());
    }
    if flags>>5!=4 || flags&0x18!=0x10 || flags&0x05==0x05 {return None;}
    let bit=flags&0x04!=0;
    let byte_shuf=flags&0x01!=0 && ts>1;
    let blocks=nbytes.div_ceil(bsize);
    let starts=src.get(16..16+4*blocks)?;
    for k in 0..blocks {
        let (b0,o)=(k*bsize,word(starts,4*k));
        let bl=bsize.min(nbytes-b0);
        if bl%ts!=0 {return None;}
        let bit_shuf=bit && (bl/ts)%8==0;
        let need_tmp=bit_shuf || byte_shuf;
        let cs=i32::from_le_bytes(src.get(o..o+4)?.try_into().ok()?);
        if cs<=0 {return None;}
        let z=src.get(o+4..o+4+cs as usize)?;
        let dst=&mut out[b0..b0+bl];
        let stage:&mut [u8]=if need_tmp {room(tmp,bl)} else {&mut *dst};
        if z.len()==bl {stage.copy_from_slice(z);} else if dctx.decompress(&mut *stage,z).ok()?!=bl {return None;}
        if bit_shuf {unshuffle_bits(&tmp[..bl],dst,ts,tx);}
        else if byte_shuf {unshuffle_bytes(&tmp[..bl],dst,ts);}
    }
    Some(())
}

fn transpose8(mut x:u64)->u64 {
    let t=(x^(x>>7))&0x00AA_00AA_00AA_00AA;x^=t^(t<<7);
    let t=(x^(x>>14))&0x0000_CCCC_0000_CCCC;x^=t^(t<<14);
    let t=(x^(x>>28))&0x0000_0000_F0F0_F0F0;x^t^(t<<28)
}

fn unshuffle_bits(src:&[u8], out:&mut [u8], ts:usize, tx:&mut Vec<u8>) {
    let row=out.len()/ts/8;
    #[cfg(target_arch="x86_64")]
    if row%16==0 && matches!(ts,1|2|4|8) {
        if ts==1 {simd::bits(src,out,row);return;}
        let tx=room(tx,out.len());
        for (j,t) in tx.chunks_exact_mut(8*row).enumerate() {simd::bits(&src[j*8*row..(j+1)*8*row],t,row);}
        simd::bytes(tx,out,ts);
        return;
    }
    for j in 0..ts {
        let rows:[&[u8];8]=std::array::from_fn(|k|&src[(j*8+k)*row..(j*8+k+1)*row]);
        for g in 0..row {
            let x=transpose8(u64::from_le_bytes(std::array::from_fn(|k|rows[k][g])));
            for (m,b) in x.to_le_bytes().into_iter().enumerate() {out[(g*8+m)*ts+j]=b;}
        }
    }
}

#[cfg(target_arch="x86_64")]
mod simd {
    use std::arch::x86_64::*;
    #[inline(always)]
    fn ld(s:&[u8],at:usize)->__m128i {let b=&s[at..at+16];unsafe{_mm_loadu_si128(b.as_ptr().cast())}}
    #[inline(always)]
    fn st(d:&mut [u8],at:usize,v:__m128i) {let b=&mut d[at..at+16];unsafe{_mm_storeu_si128(b.as_mut_ptr().cast(),v)}}
    #[inline(always)]
    fn weave2(a:__m128i,b:__m128i)->[__m128i;2] {unsafe{[_mm_unpacklo_epi8(a,b),_mm_unpackhi_epi8(a,b)]}}
    #[inline(always)]
    fn weave4(s:[__m128i;4])->[__m128i;4] {
        unsafe {
            let [al,ah]=weave2(s[0],s[1]);let [bl,bh]=weave2(s[2],s[3]);
            [_mm_unpacklo_epi16(al,bl),_mm_unpackhi_epi16(al,bl),_mm_unpacklo_epi16(ah,bh),_mm_unpackhi_epi16(ah,bh)]
        }
    }
    #[inline(always)]
    fn weave8(s:[__m128i;8])->[__m128i;8] {
        unsafe {
            let a=weave4([s[0],s[1],s[2],s[3]]);let b=weave4([s[4],s[5],s[6],s[7]]);
            [_mm_unpacklo_epi32(a[0],b[0]),_mm_unpackhi_epi32(a[0],b[0]),_mm_unpacklo_epi32(a[1],b[1]),_mm_unpackhi_epi32(a[1],b[1]),
             _mm_unpacklo_epi32(a[2],b[2]),_mm_unpackhi_epi32(a[2],b[2]),_mm_unpacklo_epi32(a[3],b[3]),_mm_unpackhi_epi32(a[3],b[3])]
        }
    }
    #[inline(always)]
    fn tbits(mut x:__m128i)->__m128i {
        unsafe {
            let t=_mm_and_si128(_mm_xor_si128(x,_mm_srli_epi64(x,7)),_mm_set1_epi64x(0x00AA_00AA_00AA_00AA));x=_mm_xor_si128(x,_mm_xor_si128(t,_mm_slli_epi64(t,7)));
            let t=_mm_and_si128(_mm_xor_si128(x,_mm_srli_epi64(x,14)),_mm_set1_epi64x(0x0000_CCCC_0000_CCCC));x=_mm_xor_si128(x,_mm_xor_si128(t,_mm_slli_epi64(t,14)));
            let t=_mm_and_si128(_mm_xor_si128(x,_mm_srli_epi64(x,28)),_mm_set1_epi64x(0x0000_0000_F0F0_F0F0));_mm_xor_si128(x,_mm_xor_si128(t,_mm_slli_epi64(t,28)))
        }
    }
    pub(super) fn bits(src:&[u8],out:&mut [u8],row:usize) {
        let (src,out)=(&src[..8*row],&mut out[..8*row]);
        for o in (0..row).step_by(16) {
            let v=weave8(std::array::from_fn(|k|ld(src,k*row+o)));
            for (q,v) in v.into_iter().enumerate() {st(out,o*8+q*16,tbits(v));}
        }
    }
    pub(super) fn bytes(tx:&[u8],out:&mut [u8],ts:usize) {
        let n=out.len()/ts;
        for i in (0..n).step_by(16) {
            match ts {
                2=>{for (q,v) in weave2(ld(tx,i),ld(tx,n+i)).into_iter().enumerate() {st(out,i*2+q*16,v);}}
                4=>{for (q,v) in weave4(std::array::from_fn(|j|ld(tx,j*n+i))).into_iter().enumerate() {st(out,i*4+q*16,v);}}
                _=>{for (q,v) in weave8(std::array::from_fn(|j|ld(tx,j*n+i))).into_iter().enumerate() {st(out,i*8+q*16,v);}}
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_into<T:Elem>(file:&std::fs::File, c:&Chunk, chunk:usize, filter:Option<&Filter>, s:&Scalar, check:Check, start:usize, out:&mut [T], scratch:&mut Vec<u8>)->Result<Stats> {
    let skip=start%chunk;
    let off=skip*s.size;
    let need=out.len()*s.size;
    let full=chunk*s.size;
    let size=usize::try_from(c.size).map_err(|_|"HDF5 chunk size overflow")?;
    match filter {
        Some(f) if c.mask&1==0 => {
            if f.blosc {if let Some(r)=own_blosc(file,c,size,full,off,s,check,start,out) {return r;}}
            let Some(func)=f.func else {return Err(format!("HDF5 chunk at {} needs the Blosc plugin; set HDF5_PLUGIN_PATH to its folder",c.addr))};
            let mut buf=unsafe{malloc(size.max(1))};
            if buf.is_null() {return Err("HDF5 chunk allocation failed".into());}
            let r=read_at(file,unsafe{std::slice::from_raw_parts_mut(buf.cast::<u8>(),size)},c.addr).and_then(|()|{
                let mut cap=size;
                let guard=f.blosc.then(||BLOSC_PLUGIN.lock().unwrap_or_else(|e|e.into_inner()));
                let n=unsafe{func(f.flags|0x0100,f.cd.len(),f.cd.as_ptr(),size,&mut cap,&mut buf)};
                drop(guard);
                if n!=full {return Err(format!("HDF5 chunk at {} decoded to {n} bytes, expected {full}",c.addr));}
                T::fill(unsafe{std::slice::from_raw_parts(buf.cast::<u8>().add(off),need)},s,check,start,out)
            });
            unsafe{free(buf)};r
        }
        _=>{
            if size!=full && size<off+need {return Err(format!("unfiltered HDF5 chunk at {} holds {size} bytes, expected {full}",c.addr));}
            if T::native_bytes(s) && s.size==std::mem::size_of::<T>() {
                let bytes=unsafe{std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(),need)};
                read_at(file,bytes,c.addr+off as u64)?;
                return T::scan(s,check,start,out);
            }
            scratch.resize(need,0);read_at(file,scratch,c.addr+off as u64)?;T::fill(&scratch[..need],s,check,start,out)
        }
    }
}

fn lzf_prefix(src:&[u8], want:usize)->Option<Vec<u8>> {
    let mut out=Vec::with_capacity(want+300);
    let mut i=0;
    while out.len()<want {
        let ctrl=*src.get(i)? as usize;
        i+=1;
        if ctrl<32 {
            out.extend_from_slice(src.get(i..i+ctrl+1)?);
            i+=ctrl+1;
        } else {
            let mut len=ctrl>>5;
            if len==7 {len+=*src.get(i)? as usize;i+=1;}
            let back=((ctrl&0x1f)<<8)+*src.get(i)? as usize+1;
            i+=1;
            let from=out.len().checked_sub(back)?;
            for j in 0..len+2 {let b=out[from+j];out.push(b);}
        }
    }
    out.truncate(want);
    Some(out)
}

pub(crate) fn first_value<T:Elem>(file:&std::fs::File, c:&Chunk, filter:Option<&Filter>, s:&Scalar, check:Check, start:usize)->Result<T> {
    let size=usize::try_from(c.size).map_err(|_|"HDF5 chunk size overflow")?;
    let want=s.size;
    let raw=match filter {
        Some(f) if c.mask&1==0 => {
            if f.blosc {return Err("first value of a Blosc chunk".into());}
            let mut take=size.min(256);
            loop {
                let mut buf=vec![0u8;take];
                read_at(file,&mut buf,c.addr)?;
                if let Some(v)=lzf_prefix(&buf,want) {break v;}
                if take>=size {return Err(format!("LZF chunk at {} holds fewer than {want} bytes",c.addr));}
                take=(take*8).min(size);
            }
        }
        _=>{
            if size<want {return Err(format!("HDF5 chunk at {} holds fewer than {want} bytes",c.addr));}
            let mut buf=vec![0u8;want];
            read_at(file,&mut buf,c.addr)?;
            buf
        }
    };
    let mut out=[T::default()];
    T::fill(&raw,s,check,start,&mut out)?;
    Ok(out[0])
}

pub(crate) type Col<T>=(Vec<T>,Vec<(usize,Stats)>);
enum Part<'o> {X(&'o mut [u16]),Y(&'o mut [u16]),P(&'o mut [u8]),T(&'o mut [i64])}

pub(crate) fn decode4(src:[&Source;4], s:[&Scalar;4], n:usize, check:[Check;4])->std::result::Result<(Col<u16>,Col<u16>,Col<u8>,Col<i64>),(usize,String)> {
    let mut units=[0usize;4];
    for c in 0..4 {
        units[c]=match src[c] {Source::Memory(raw)=>{if raw.len()<n*s[c].size {return Err((c,"HDF5 column shorter than its extent".into()));}1<<20},Source::Chunks{chunk,..}=>*chunk};
    }
    let (mut x,mut y,mut p,mut t)=columns(n);
    let mut jobs:Vec<(usize,usize,Part)>=Vec::new();
    jobs.extend(x.chunks_mut(units[0]).enumerate().map(|(k,o)|(k*units[0],0,Part::X(o))));
    jobs.extend(y.chunks_mut(units[1]).enumerate().map(|(k,o)|(k*units[1],1,Part::Y(o))));
    jobs.extend(p.chunks_mut(units[2]).enumerate().map(|(k,o)|(k*units[2],2,Part::P(o))));
    jobs.extend(t.chunks_mut(units[3]).enumerate().map(|(k,o)|(k*units[3],3,Part::T(o))));
    jobs.sort_by_key(|(start,c,_)|(*start,*c));
    let threads=unievent_parallel::threads().min(jobs.len()).max(1);
    let work=Mutex::new(jobs.into_iter());
    let done:[Mutex<Vec<(usize,Stats)>>;4]=Default::default();
    let failed=Mutex::new(None::<(usize,usize,String)>);
    std::thread::scope(|scope| for _ in 0..threads {scope.spawn(|| {
        let mut scratch=Vec::new();
        loop {
            let Some((start,c,part))=work.lock().unwrap_or_else(|e|e.into_inner()).next() else {break};
            let r=match part {
                Part::X(o)=>one(src[0],s[0],check[0],start,o,&mut scratch),
                Part::Y(o)=>one(src[1],s[1],check[1],start,o,&mut scratch),
                Part::P(o)=>one(src[2],s[2],check[2],start,o,&mut scratch),
                Part::T(o)=>one(src[3],s[3],check[3],start,o,&mut scratch),
            };
            match r {
                Ok(st)=>done[c].lock().unwrap_or_else(|e|e.into_inner()).push((start,st)),
                Err(e)=>{let mut f=failed.lock().unwrap_or_else(|e|e.into_inner());if f.as_ref().is_none_or(|(fc,at,_)|(c,start)<(*fc,*at)) {*f=Some((c,start,e));}}
            }
        }
    });});
    if let Some((c,_,e))=failed.into_inner().unwrap_or_else(|e|e.into_inner()) {return Err((c,e));}
    let [dx,dy,dp,dt]=done.map(|d|{let mut d=d.into_inner().unwrap_or_else(|e|e.into_inner());d.sort_unstable_by_key(|(start,_)|*start);d});
    Ok(((x,dx),(y,dy),(p,dp),(t,dt)))
}

/// Decodes `n` values on all available cores. Results are ordered by their first row.
pub(crate) fn decode<T:Elem>(src:&Source, s:&Scalar, n:usize, check:Check)->Result<(Vec<T>,Vec<(usize,Stats)>)> {
    let unit=match src {Source::Memory(raw)=>{if raw.len()<n*s.size {return Err("HDF5 column shorter than its extent".into());}1<<20},Source::Chunks{chunk,..}=>*chunk};
    let mut out=vec![T::default();n];
    let items:Vec<(usize,&mut [T])>=out.chunks_mut(unit).enumerate().map(|(k,o)|(k*unit,o)).collect();
    let threads=unievent_parallel::threads().min(items.len()).max(1);
    let work=Mutex::new(items.into_iter());
    let done=Mutex::new(Vec::new());
    let failed=Mutex::new(None::<(usize,String)>);
    std::thread::scope(|scope| for _ in 0..threads {scope.spawn(|| {
        let mut scratch=Vec::new();
        loop {
            let Some((start,o))=work.lock().unwrap_or_else(|e|e.into_inner()).next() else {break};
            match one(src,s,check,start,o,&mut scratch) {
                Ok(st)=>done.lock().unwrap_or_else(|e|e.into_inner()).push((start,st)),
                Err(e)=>{let mut f=failed.lock().unwrap_or_else(|e|e.into_inner());if f.as_ref().is_none_or(|(at,_)|start<*at) {*f=Some((start,e));}}
            }
        }
    });});
    if let Some((_,e))=failed.into_inner().unwrap_or_else(|e|e.into_inner()) {return Err(e);}
    let mut done=done.into_inner().unwrap_or_else(|e|e.into_inner());
    done.sort_unstable_by_key(|(start,_)|*start);
    Ok((out,done))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roomy(n:usize)->(Vec<u16>,Vec<u16>,Vec<u8>,Vec<i64>) {
        if n==3 {return (vec![1;2],vec![1;3],vec![1;3],vec![1;3]);}
        let mut t=Vec::with_capacity(n+64);
        t.resize(n,7i64);
        (vec![7;n],vec![7;n],vec![7;n],t)
    }

    #[test]
    fn a_provider_supplies_the_columns_and_a_short_one_is_ignored() {
        set_column_provider(roomy);
        let (x,y,p,t)=columns(5);
        assert_eq!((x.len(),y.len(),p.len(),t.len()),(5,5,5,5));
        assert!(t.capacity()>=69,"the provider's columns were not used");
        let (x,_,_,t)=columns(3);
        assert_eq!((x,t),(vec![0u16;3],vec![0i64;3]),"a provider column of the wrong length must fall back to fresh zeroed columns");
    }

    fn shuffle_bits(src:&[u8],ts:usize)->Vec<u8> {
        let n=src.len()/ts;
        let mut out=vec![0u8;src.len()];
        for byte in 0..ts {
            for bit in 0..8 {
                for i in 0..n {
                    if src[i*ts+byte]>>bit&1==1 {
                        let at=(byte*8+bit)*(n/8)+i/8;
                        out[at]|=1<<(i%8);
                    }
                }
            }
        }
        out
    }

    fn frame(blocks:&[Vec<u8>],ts:usize,nbytes:usize,bsize:usize)->Vec<u8> {
        let mut out=vec![2u8,1,(4<<5)|0x10|0x04,ts as u8];
        out.extend((nbytes as u32).to_le_bytes());
        out.extend((bsize as u32).to_le_bytes());
        out.extend(0u32.to_le_bytes());
        let mut at=16+4*blocks.len();
        for b in blocks {out.extend((at as u32).to_le_bytes());at+=4+b.len();}
        for b in blocks {out.extend((b.len() as i32).to_le_bytes());out.extend(b);}
        let total=out.len() as u32;
        out[12..16].copy_from_slice(&total.to_le_bytes());
        out
    }

    #[test]
    fn trailing_block_short_of_eight_elements_is_stored_unshuffled() {
        for ts in [2usize,8] {
            let (bsize,n)=(64*ts,64*2+5);
            let data:Vec<u8>=(0..n*ts).map(|i|(i*37+i/7) as u8).collect();
            let blocks=vec![shuffle_bits(&data[..bsize],ts),shuffle_bits(&data[bsize..2*bsize],ts),data[2*bsize..].to_vec()];
            let src=frame(&blocks,ts,data.len(),bsize);
            let mut out=vec![0u8;data.len()];
            let mut dctx=zstd::zstd_safe::DCtx::create();
            blosc(&src,&mut out,&mut dctx,&mut Vec::new(),&mut Vec::new()).expect("decodes");
            assert_eq!(out,data);
        }
    }

    #[test]
    fn native_header_supports_zstd_bit_and_byte_shuffle() {
        let mut h=[0u8;16];
        h[0]=2;h[3]=8;
        for (flags,want) in [((4u8<<5)|0x10|0x04,true),((4u8<<5)|0x10|0x01,true),((4u8<<5)|0x10,true),(0x02,true),((1<<5)|0x10|0x04,false),((4<<5)|0x10|0x05,false),((4<<5)|0x04,false)] {
            h[2]=flags;
            assert_eq!(blosc_native(&h),want,"flags {flags:#x}");
        }
        h[2]=(4<<5)|0x10|0x04;h[0]=3;
        assert!(!blosc_native(&h));
        assert!(!blosc_native(&h[..15]));
    }

    #[test]
    fn byte_shuffled_blosc_decodes_natively() {
        for ts in [1usize,2,4,8] {
            let (bsize,n)=(64*ts,64*2+5);
            let data:Vec<u8>=(0..n*ts).map(|i|(i*31+i/5) as u8).collect();
            let shuf=|chunk:&[u8]|{
                let m=chunk.len()/ts;
                let mut o=vec![0u8;chunk.len()];
                for j in 0..ts {for i in 0..m {o[j*m+i]=chunk[i*ts+j];}}
                o
            };
            let blocks=vec![shuf(&data[..bsize]),shuf(&data[bsize..2*bsize]),shuf(&data[2*bsize..])];
            let mut src=frame(&blocks,ts,data.len(),bsize);
            src[2]=(4<<5)|0x10|0x01;
            let mut out=vec![0u8;data.len()];
            let mut dctx=zstd::zstd_safe::DCtx::create();
            blosc(&src,&mut out,&mut dctx,&mut Vec::new(),&mut Vec::new()).expect("decodes");
            assert_eq!(out,data);
        }
    }

    #[test]
    fn block_not_a_whole_number_of_elements_goes_to_the_plugin() {
        let data=vec![7u8;2*16+3];
        let src=frame(&[data[..16].to_vec(),data[16..32].to_vec(),data[32..].to_vec()],2,data.len(),16);
        let mut out=vec![0u8;data.len()];
        let mut dctx=zstd::zstd_safe::DCtx::create();
        assert!(blosc(&src,&mut out,&mut dctx,&mut Vec::new(),&mut Vec::new()).is_none());
    }
}
