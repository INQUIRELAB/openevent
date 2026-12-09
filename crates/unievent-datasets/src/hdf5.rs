//! Event-list layouts through a dynamically loaded libhdf5. The original ECF reader stays pure Rust.
//! No HDF5 path, shape, compression filter or numeric conversion is guessed.
use crate::{Builder,Options,Result};
use crate::numpy::Scalar;
use crate::h5cols::{self,Check,Chunk,Filter,FilterFn,Source,Stats};
use libloading::Library;
use std::ffi::{CString,CStr,c_char,c_void};
use std::path::Path;
use std::sync::{Arc,Mutex};
use std::ffi::OsString;

static LOCK:Mutex<()>=Mutex::new(());
pub(crate) fn lock()->std::sync::MutexGuard<'static,()> {LOCK.lock().unwrap_or_else(|e|e.into_inner())}
type Hid=i64;
type Callback=unsafe extern "C" fn(Hid,*const c_char,*const c_void,*mut c_void)->i32;

// HDF5 may register pthread cleanup callbacks whose code must outlive reader threads.
// Keep one library reference per selected name until process exit; H5close would also
// invalidate files owned by other users of the same library, including h5py.
static LIBRARIES:Mutex<Vec<(OsString,Arc<Library>)>>=Mutex::new(Vec::new());
const PARALLEL_FILTERS:[i32;2]=[32000,32001];
static PLUGINS:Mutex<Vec<(i32,Arc<Library>,FilterFn)>>=Mutex::new(Vec::new());
#[repr(C)]
struct FilterClass {version:i32,id:i32,encoder:u32,decoder:u32,name:*const c_char,can_apply:*const c_void,set_local:*const c_void,filter:Option<FilterFn>}
const LZF_ID:i32=32000;
unsafe extern "C" {fn event_vision_sdk_lzf_filter(flags:u32,cd_nelmts:usize,cd_values:*const u32,nbytes:usize,buf_size:*mut usize,buf:*mut *mut c_void)->usize;}
/// A one-dimensional numeric column and, when its chunks can be read directly, their file extents.
struct Column {path:String,n:usize,scalar:Scalar,chunks:Option<(Vec<Chunk>,usize,Option<Filter>)>}
struct Api { lib:Arc<Library> }
type ErrorCallback=Option<unsafe extern "C" fn(Hid,*mut c_void)->i32>;
struct ErrorSilence<'a>{api:&'a Api,callback:ErrorCallback,data:*mut c_void}
impl<'a> ErrorSilence<'a> {
    fn new(api:&'a Api)->Result<Self> {
        let mut callback=None;let mut data=std::ptr::null_mut();
        unsafe {
            let get=api.lib.get::<unsafe extern "C" fn(Hid,*mut ErrorCallback,*mut *mut c_void)->i32>(b"H5Eget_auto2\0").map_err(|e|e.to_string())?;
            let set=api.lib.get::<unsafe extern "C" fn(Hid,ErrorCallback,*mut c_void)->i32>(b"H5Eset_auto2\0").map_err(|e|e.to_string())?;
            status(get(0,&mut callback,&mut data),"reading HDF5 error callback")?;
            status(set(0,None,std::ptr::null_mut()),"setting HDF5 error callback")?;
        }
        Ok(Self{api,callback,data})
    }
}
impl Drop for ErrorSilence<'_> {
    fn drop(&mut self){unsafe{if let Ok(set)=self.api.lib.get::<unsafe extern "C" fn(Hid,ErrorCallback,*mut c_void)->i32>(b"H5Eset_auto2\0"){set(0,self.callback,self.data);}}}
}
impl Api {
    fn load()->Result<Self> {
        let names:Vec<_>=if let Some(p)=std::env::var_os("EVENT_VISION_SDK_HDF5_LIBRARY") {vec![p]}
            else {vec!["libhdf5_serial.so".into(),"libhdf5.so".into(),"libhdf5.dylib".into(),"hdf5.dll".into()]};
        let mut libraries=LIBRARIES.lock().unwrap_or_else(|e|e.into_inner());
        for p in &names {
            if let Some((_,lib))=libraries.iter().find(|(name,_)|name==p) {
                let api=Self{lib:Arc::clone(lib)};api.status0(b"H5open\0")?;return Ok(api);
            }
            // The selected shared library must implement the documented HDF5 C ABI.
            if let Ok(lib)=unsafe {crate::load_library(p)} {
                let lib=Arc::new(lib);
                libraries.push((p.clone(),Arc::clone(&lib)));
                let api=Self{lib}; api.status0(b"H5open\0")?;api.register_lzf()?;return Ok(api);
            }
        }
        Err(format!("dataset HDF5 needs libhdf5; set EVENT_VISION_SDK_HDF5_LIBRARY to its path ({}) (tried {names:?})",crate::LIBRARY_PATH_TRUST))
    }
    fn register_lzf(&self)->Result<()> {
        let _silence=ErrorSilence::new(self)?;
        unsafe {
            let avail=self.lib.get::<unsafe extern "C" fn(i32)->i32>(b"H5Zfilter_avail\0").map_err(|e|e.to_string())?;
            if avail(LZF_ID)>0 {return Ok(());}
            let register=self.lib.get::<unsafe extern "C" fn(*const c_void)->i32>(b"H5Zregister\0").map_err(|e|e.to_string())?;
            let class=FilterClass{version:1,id:LZF_ID,encoder:1,decoder:1,name:c"lzf".as_ptr(),can_apply:std::ptr::null(),set_local:std::ptr::null(),filter:Some(event_vision_sdk_lzf_filter)};
            status(register((&class as *const FilterClass).cast()),"registering the LZF filter")
        }
    }
    fn status0(&self,n:&[u8])->Result<()> {unsafe{let f=self.lib.get::<unsafe extern "C" fn()->i32>(n).map_err(|e|e.to_string())?;status(f(),"HDF5 initialization")}}
    fn open(&self,name:&[u8],parent:Hid,path:&str)->Result<Hid> {
        let p=CString::new(path).map_err(|_|"NUL in HDF5 path")?;
        unsafe {let f=self.lib.get::<unsafe extern "C" fn(Hid,*const c_char,Hid)->Hid>(name).map_err(|e|e.to_string())?;
            let id=f(parent,p.as_ptr(),0);if id<0 {Err(format!("HDF5 object {path:?} unavailable"))}else{Ok(id)}}
    }
    fn close(&self,name:&[u8],id:Hid) {unsafe{if let Ok(f)=self.lib.get::<unsafe extern "C" fn(Hid)->i32>(name){f(id);}}}
    fn id(&self,name:&[u8],id:Hid)->Result<Hid> {unsafe{let f=self.lib.get::<unsafe extern "C" fn(Hid)->Hid>(name).map_err(|e|e.to_string())?;let n=f(id);if n<0{Err("HDF5 type/space unavailable".into())}else{Ok(n)}}}
    fn size(&self,id:Hid)->Result<usize> {unsafe{let f=self.lib.get::<unsafe extern "C" fn(Hid)->usize>(b"H5Tget_size\0").map_err(|e|e.to_string())?;let n=f(id);if n==0{Err("zero HDF5 dtype size".into())}else{Ok(n)}}}
    fn int(&self,name:&[u8],id:Hid)->Result<i32> {unsafe{let f=self.lib.get::<unsafe extern "C" fn(Hid)->i32>(name).map_err(|e|e.to_string())?;let n=f(id);if n<0{Err("HDF5 type inquiry failed".into())}else{Ok(n)}}}
    fn scalar(&self,id:Hid)->Result<Scalar> {
        let class=self.int(b"H5Tget_class\0",id)?;
        let size=self.size(id)?;
        let kind=match class {0=>if self.int(b"H5Tget_sign\0",id)?==0{b'u'}else{b'i'},1=>b'f',8=>b'u',_=>return Err(format!("HDF5 dtype class {class} is not a numeric scalar"))};
        unsafe {
            let precision=self.lib.get::<unsafe extern "C" fn(Hid)->usize>(b"H5Tget_precision\0").map_err(|e|e.to_string())?;
            let offset=self.lib.get::<unsafe extern "C" fn(Hid)->i32>(b"H5Tget_offset\0").map_err(|e|e.to_string())?;
            if precision(id)!=size*8 || offset(id)!=0 {return Err("HDF5 scalar has nonstandard precision/bit offset".into());}
        }
        let order=self.int(b"H5Tget_order\0",id)?;
        if !matches!(order,0|1|4) {return Err("unsupported HDF5 byte order".into());}
        Scalar::parse(&format!("{}{}{}",if order==1{'>'}else{'<'},kind as char,size))
    }
    fn dataset(&self,file:Hid,path:&str)->Result<Data> {
        let ds=Handle::new(self,self.open(b"H5Dopen2\0",file,path)?,b"H5Dclose\0");
        let ty=Handle::new(self,self.id(b"H5Dget_type\0",ds.id)?,b"H5Tclose\0");
        let space=Handle::new(self,self.id(b"H5Dget_space\0",ds.id)?,b"H5Sclose\0");
        let rank=self.int(b"H5Sget_simple_extent_ndims\0",space.id)? as usize;
        if rank>8 {return Err(format!("dataset {path}: rank {rank} exceeds event-list dimensions"));}
        let mut dims=vec![0u64;rank];
        unsafe {let f=self.lib.get::<unsafe extern "C" fn(Hid,*mut u64,*mut u64)->i32>(b"H5Sget_simple_extent_dims\0").map_err(|e|e.to_string())?;status(f(space.id,dims.as_mut_ptr(),std::ptr::null_mut()),path)?;}
        let size=self.size(ty.id)?;
        let count=dims.iter().try_fold(1usize,|n,&d|usize::try_from(d).ok().and_then(|d|n.checked_mul(d))).ok_or("HDF5 shape overflow")?;
        let len=count.checked_mul(size).filter(|&n|n<=1<<34).ok_or("HDF5 dataset exceeds 16 GiB limit")?;
        let mut raw=vec![0u8;len];
        let mut members=Vec::new();
        if self.int(b"H5Tget_class\0",ty.id)?==6 {
            let n=self.int(b"H5Tget_nmembers\0",ty.id)?;
            if n>32 {return Err("too many compound fields".into());}
            for i in 0..n as u32 {unsafe{
                let name_fn=self.lib.get::<unsafe extern "C" fn(Hid,u32)->*mut c_char>(b"H5Tget_member_name\0").map_err(|e|e.to_string())?;
                let ptr=name_fn(ty.id,i);if ptr.is_null(){return Err("HDF5 member name unavailable".into());}
                let name=CStr::from_ptr(ptr).to_string_lossy().into_owned();
                let free=self.lib.get::<unsafe extern "C" fn(*mut c_void)->i32>(b"H5free_memory\0").map_err(|e|e.to_string())?;free(ptr.cast());
                let off_fn=self.lib.get::<unsafe extern "C" fn(Hid,u32)->usize>(b"H5Tget_member_offset\0").map_err(|e|e.to_string())?;
                let tf=self.lib.get::<unsafe extern "C" fn(Hid,u32)->Hid>(b"H5Tget_member_type\0").map_err(|e|e.to_string())?;
                let mt=Handle::new(self,tf(ty.id,i),b"H5Tclose\0");
                let scalar=self.scalar(mt.id)?;let off=off_fn(ty.id,i);
                if off.checked_add(scalar.size).is_none_or(|n|n>size){return Err("compound field outside record".into());}
                members.push((name,off,scalar));
            }}
        }
        let scalar=if members.is_empty(){Some(self.scalar(ty.id)?)}else{None};
        if len>0 {unsafe{let f=self.lib.get::<unsafe extern "C" fn(Hid,Hid,Hid,Hid,Hid,*mut c_void)->i32>(b"H5Dread\0").map_err(|e|e.to_string())?;status(f(ds.id,ty.id,0,0,0,raw.as_mut_ptr().cast()),&format!("reading {path} (a compression plugin may be missing)"))?;}}
        Ok(Data{raw,dims,size,members,scalar})
    }
    fn column(&self,file:Hid,path:&str,os:Option<&std::fs::File>)->Result<Column> {
        let ds=Handle::new(self,self.open(b"H5Dopen2\0",file,path)?,b"H5Dclose\0");
        let ty=Handle::new(self,self.id(b"H5Dget_type\0",ds.id)?,b"H5Tclose\0");
        let space=Handle::new(self,self.id(b"H5Dget_space\0",ds.id)?,b"H5Sclose\0");
        if self.int(b"H5Sget_simple_extent_ndims\0",space.id)?!=1 {return Err("HDF5 event columns must be one-dimensional and equal length".into());}
        let mut n=0u64;
        unsafe {let f=self.lib.get::<unsafe extern "C" fn(Hid,*mut u64,*mut u64)->i32>(b"H5Sget_simple_extent_dims\0").map_err(|e|e.to_string())?;status(f(space.id,&mut n,std::ptr::null_mut()),path)?;}
        let n=usize::try_from(n).map_err(|_|"HDF5 shape overflow")?;
        let scalar=self.scalar(ty.id)?;
        n.checked_mul(scalar.size).filter(|&b|b<=1<<34).ok_or("HDF5 dataset exceeds 16 GiB limit")?;
        let chunks=if cfg!(unix) {self.chunks(ds.id,n,scalar.size,os)} else {None};
        Ok(Column{path:path.into(),n,scalar,chunks})
    }
    fn vlen_rows(&self,file:Hid,path:&str,mut each:impl FnMut(usize,[&[u8];3])->Result<()>)->Result<usize> {
        #[repr(C)] struct Hvl {len:usize,p:*const u8}
        let ds=Handle::new(self,self.open(b"H5Dopen2\0",file,path)?,b"H5Dclose\0");
        let ty=Handle::new(self,self.id(b"H5Dget_type\0",ds.id)?,b"H5Tclose\0");
        if self.int(b"H5Tget_class\0",ty.id)?!=9 {return Err(format!("{path} must hold variable-length byte strings"));}
        let base=Handle::new(self,self.id(b"H5Tget_super\0",ty.id)?,b"H5Tclose\0");
        if self.int(b"H5Tget_class\0",base.id)?!=0 || self.size(base.id)?!=1 {return Err(format!("{path} must hold variable-length uint8"));}
        let space=Handle::new(self,self.id(b"H5Dget_space\0",ds.id)?,b"H5Sclose\0");
        if self.int(b"H5Sget_simple_extent_ndims\0",space.id)?!=2 {return Err(format!("{path} must be an Nx3 array"));}
        let mut dims=[0u64;2];
        unsafe {
            let f=self.lib.get::<unsafe extern "C" fn(Hid,*mut u64,*mut u64)->i32>(b"H5Sget_simple_extent_dims\0").map_err(|e|e.to_string())?;status(f(space.id,dims.as_mut_ptr(),std::ptr::null_mut()),path)?;
            if dims[1]!=3 {return Err(format!("{path} has {} columns; DDD17 rows hold system time, packet header and packet body",dims[1]));}
            let hyper=self.lib.get::<unsafe extern "C" fn(Hid,i32,*const u64,*const u64,*const u64,*const u64)->i32>(b"H5Sselect_hyperslab\0").map_err(|e|e.to_string())?;
            let simple=self.lib.get::<unsafe extern "C" fn(i32,*const u64,*const u64)->Hid>(b"H5Screate_simple\0").map_err(|e|e.to_string())?;
            let read=self.lib.get::<unsafe extern "C" fn(Hid,Hid,Hid,Hid,Hid,*mut c_void)->i32>(b"H5Dread\0").map_err(|e|e.to_string())?;
            let reclaim=self.lib.get::<unsafe extern "C" fn(Hid,Hid,Hid,*mut c_void)->i32>(b"H5Treclaim\0").or_else(|_|self.lib.get::<unsafe extern "C" fn(Hid,Hid,Hid,*mut c_void)->i32>(b"H5Dvlen_reclaim\0")).map_err(|e|e.to_string())?;
            let n=usize::try_from(dims[0]).map_err(|_|"HDF5 shape overflow")?;
            let mut start=0usize;
            while start<n {
                let count=(n-start).min(4096);
                status(hyper(space.id,0,[start as u64,0].as_ptr(),std::ptr::null(),[count as u64,3].as_ptr(),std::ptr::null()),path)?;
                let mem=simple(2,[count as u64,3].as_ptr(),std::ptr::null());
                if mem<0 {return Err("HDF5 memory space unavailable".into());}
                let mem=Handle::new(self,mem,b"H5Sclose\0");
                let mut buf:Vec<Hvl>=(0..count*3).map(|_|Hvl{len:0,p:std::ptr::null()}).collect();
                status(read(ds.id,ty.id,mem.id,space.id,0,buf.as_mut_ptr().cast()),&format!("reading {path}"))?;
                let mut out=Ok(());
                for (r,cells) in buf.chunks_exact(3).enumerate() {
                    let s=|c:&Hvl|if c.len==0 {&[][..]} else {std::slice::from_raw_parts(c.p,c.len)};
                    out=each(start+r,[s(&cells[0]),s(&cells[1]),s(&cells[2])]);
                    if out.is_err() {break;}
                }
                status(reclaim(ty.id,mem.id,0,buf.as_mut_ptr().cast()),"releasing variable-length rows")?;
                out?;
                start+=count;
            }
            Ok(n)
        }
    }
    /// The chunk extents of a column stored as whole 1-D chunks with no filter or one parallel plugin filter; `None` otherwise.
    fn chunks(&self,ds:Hid,n:usize,elem:usize,os:Option<&std::fs::File>)->Option<(Vec<Chunk>,usize,Option<Filter>)> {
        unsafe {
            let plist=Handle::new(self,self.id(b"H5Dget_create_plist\0",ds).ok()?,b"H5Pclose\0");
            let layout=self.lib.get::<unsafe extern "C" fn(Hid)->i32>(b"H5Pget_layout\0").ok()?(plist.id);
            if layout==1 {
                let addr=self.lib.get::<unsafe extern "C" fn(Hid)->u64>(b"H5Dget_offset\0").ok()?(ds);
                if addr==u64::MAX || n==0 {return None;}
                return Some(((0..n.div_ceil(CONTIGUOUS_ROWS)).map(|k|Chunk{addr:addr+(k*CONTIGUOUS_ROWS*elem) as u64,size:((n-k*CONTIGUOUS_ROWS).min(CONTIGUOUS_ROWS)*elem) as u64,mask:0}).collect(),CONTIGUOUS_ROWS,None));
            }
            if layout!=2 {return None;}
            let mut chunk=0u64;
            if self.lib.get::<unsafe extern "C" fn(Hid,i32,*mut u64)->i32>(b"H5Pget_chunk\0").ok()?(plist.id,1,&mut chunk)!=1 || chunk==0 {return None;}
            let chunk=usize::try_from(chunk).ok()?;
            let filter=match self.lib.get::<unsafe extern "C" fn(Hid)->i32>(b"H5Pget_nfilters\0").ok()?(plist.id) {
                0=>None,
                1=>{
                    let (mut flags,mut nelem,mut cd,mut name,mut config)=(0u32,32usize,[0u32;32],[0 as c_char;64],0u32);
                    let get=self.lib.get::<unsafe extern "C" fn(Hid,u32,*mut u32,*mut usize,*mut u32,usize,*mut c_char,*mut u32)->i32>(b"H5Pget_filter2\0").ok()?;
                    let id=get(plist.id,0,&mut flags,&mut nelem,cd.as_mut_ptr(),name.len(),name.as_mut_ptr(),&mut config);
                    if !PARALLEL_FILTERS.contains(&id) || nelem>cd.len() {return None;}
                    Some(Filter{func:self.plugin(id),flags,cd:cd[..nelem].to_vec(),blosc:id==32001})
                }
                _=>return None,
            };
            let space=Handle::new(self,self.id(b"H5Dget_space\0",ds).ok()?,b"H5Sclose\0");
            let mut count=0u64;
            if self.lib.get::<unsafe extern "C" fn(Hid,Hid,*mut u64)->i32>(b"H5Dget_num_chunks\0").ok()?(ds,space.id,&mut count)<0 || count as usize!=n.div_ceil(chunk) {return None;}
            let mut chunks=Vec::with_capacity(count as usize);
            // H5Dget_chunk_info finds chunk i by walking the index, so a loop over it is quadratic; 1.14 adds a one-pass iterator.
            let (mut major,mut minor,mut release)=(0u32,0u32,0u32);
            let version=self.lib.get::<unsafe extern "C" fn(*mut u32,*mut u32,*mut u32)->i32>(b"H5get_libversion\0").ok()?(&mut major,&mut minor,&mut release);
            type Visit=unsafe extern "C" fn(*const u64,u32,u64,u64,*mut c_void)->i32;
            unsafe extern "C" fn visit(off:*const u64,mask:u32,addr:u64,size:u64,ctx:*mut c_void)->i32 {
                // HDF5 passes the chunk's coordinates (rank 1 here) and the context pointer given below.
                unsafe {(*ctx.cast::<Vec<(u64,Chunk)>>()).push((*off,Chunk{addr,size,mask}));}0
            }
            match self.lib.get::<unsafe extern "C" fn(Hid,Hid,Visit,*mut c_void)->i32>(b"H5Dchunk_iter\0") {
                Ok(iter) if version>=0 && (major,minor)>=(1,14) => {if iter(ds,0,visit,(&mut chunks as *mut Vec<(u64,Chunk)>).cast())<0 {return None;}}
                _ => {
                    let info=self.lib.get::<unsafe extern "C" fn(Hid,Hid,u64,*mut u64,*mut u32,*mut u64,*mut u64)->i32>(b"H5Dget_chunk_info\0").ok()?;
                    for i in 0..count {
                        let (mut off,mut mask,mut addr,mut size)=(0u64,0u32,0u64,0u64);
                        if info(ds,space.id,i,&mut off,&mut mask,&mut addr,&mut size)<0 {return None;}
                        chunks.push((off,Chunk{addr,size,mask}));
                    }
                }
            }
            if chunks.len()!=count as usize || chunks.iter().any(|(_,c)|c.addr==u64::MAX || c.size==0 || c.size>(2*chunk*elem+65536) as u64) {return None;}
            chunks.sort_unstable_by_key(|(off,_)|*off);
            if chunks.iter().enumerate().any(|(k,(off,_))|*off!=(k*chunk) as u64) {return None;}
            if filter.as_ref().is_some_and(|f|f.func.is_none()) {
                let (_,first)=chunks.first()?;
                let mut head=[0u8;16];
                if first.mask&1!=0 || h5cols::read_at(os?,&mut head,first.addr).is_err() || !h5cols::blosc_native(&head) {return None;}
            }
            Some((chunks.into_iter().map(|(_,c)|c).collect(),chunk,filter))
        }
    }
    /// The decode function of filter `id`, from the plugin directories HDF5 itself searches.
    fn plugin(&self,id:i32)->Option<FilterFn> {
        if id==LZF_ID {return Some(event_vision_sdk_lzf_filter);}
        let mut plugins=PLUGINS.lock().unwrap_or_else(|e|e.into_inner());
        if let Some((_,_,f))=plugins.iter().find(|(i,_,_)|*i==id) {return Some(*f);}
        unsafe {
            let mut dirs:Vec<std::path::PathBuf>=std::env::var_os("HDF5_PLUGIN_PATH").map_or(Vec::new(),|v|std::env::split_paths(&v).collect());
            let (mut paths,size,get)=(0u32,self.lib.get::<unsafe extern "C" fn(*mut u32)->i32>(b"H5PLsize\0"),self.lib.get::<unsafe extern "C" fn(u32,*mut c_char,usize)->isize>(b"H5PLget\0"));
            if let (Ok(size),Ok(get))=(size,get) {
                if size(&mut paths)>=0 {
                    for i in 0..paths {
                        let mut buf=[0 as c_char;4096];
                        if get(i,buf.as_mut_ptr(),buf.len())>0 {dirs.push(CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned().into());}
                    }
                }
            }
            for dir in dirs {
                let Ok(entries)=std::fs::read_dir(&dir) else {continue};
                for e in entries.flatten() {
                    let p=e.path();
                    if !p.extension().is_some_and(|x|x=="so"||x=="dylib"||x=="dll") {continue;}
                    let Ok(lib)=crate::load_library(&p) else {continue};
                    let (Ok(kind),Ok(info))=(lib.get::<unsafe extern "C" fn()->i32>(b"H5PLget_plugin_type\0"),lib.get::<unsafe extern "C" fn()->*const FilterClass>(b"H5PLget_plugin_info\0")) else {continue};
                    if kind()!=0 {continue;}
                    let class=info();
                    if class.is_null() || (*class).version!=1 || (*class).id!=id || (*class).decoder==0 {continue;}
                    let Some(f)=(*class).filter else {continue};
                    plugins.push((id,Arc::new(lib),f));
                    return Some(f);
                }
            }
        }
        None
    }
    /// Decodes one column into its output type, validating every value on the way.
    fn decode<T:h5cols::Elem>(&self,file:Hid,c:&Column,os:Option<&std::fs::File>,check:Check)->Result<(Vec<T>,Vec<(usize,Stats)>)> {
        let src=match (&c.chunks,os) {
            (Some((chunks,chunk,filter)),Some(file))=>Source::Chunks{file,chunks:chunks.iter().map(|c|Chunk{addr:c.addr,size:c.size,mask:c.mask}).collect(),chunk:*chunk,filter:filter.as_ref().map(|f|Filter{func:f.func,flags:f.flags,cd:f.cd.clone(),blosc:f.blosc})},
            _=>Source::Memory(self.dataset(file,&c.path)?.raw),
        };
        h5cols::decode(&src,&c.scalar,c.n,check).map_err(|e|format!("{}: {e}",c.path))
    }
    fn decode4(&self,cols:[&Column;4],os:&std::fs::File,check:[Check;4])->Result<(Col<u16>,Col<u16>,Col<u8>,Col<i64>)> {
        let src=cols.map(|c|{let (chunks,chunk,filter)=c.chunks.as_ref().expect("chunked column");
            Source::Chunks{file:os,chunks:chunks.iter().map(|c|Chunk{addr:c.addr,size:c.size,mask:c.mask}).collect(),chunk:*chunk,filter:filter.as_ref().map(|f|Filter{func:f.func,flags:f.flags,cd:f.cd.clone(),blosc:f.blosc})}});
        h5cols::decode4([&src[0],&src[1],&src[2],&src[3]],cols.map(|c|&c.scalar),cols[0].n,check).map_err(|(c,e)|format!("{}: {e}",cols[c].path))
    }
    fn names(&self,file:Hid)->Result<Vec<String>> {
        unsafe extern "C" fn collect(_id:Hid,name:*const c_char,_info:*const c_void,ctx:*mut c_void)->i32 {
            // H5Lvisit supplies a NUL-terminated link name and the exact context pointer passed below.
            let names=unsafe{&mut *ctx.cast::<Vec<String>>()};
            if names.len()>=10000 {return -1;}
            names.push(unsafe{CStr::from_ptr(name)}.to_string_lossy().into_owned());0
        }
        let mut names=Vec::<String>::new();
        unsafe {
            type Visit=unsafe extern "C" fn(Hid,i32,i32,Option<Callback>,*mut c_void)->i32;
            let f=self.lib.get::<Visit>(b"H5Lvisit2\0").or_else(|_|self.lib.get::<Visit>(b"H5Lvisit\0")).map_err(|e|e.to_string())?;
            status(f(file,0,0,Some(collect),(&mut names as *mut Vec<String>).cast()),"HDF5 link inventory")?;
        }
        Ok(names)
    }
}
const LATE_EVENT_SLACK_US:i64=10_000;

pub(crate) fn megapixel_name(path:&Path)->bool {
    let Some(stem)=path.file_name().and_then(|n|n.to_str()).and_then(|n|n.strip_suffix("_td.h5")) else {return false};
    let f:Vec<&str>=stem.split('_').collect();
    let numeric=|s:&str|!s.is_empty()&&s.bytes().all(|c|c.is_ascii_digit());
    let date=|s:&str|s.len()==10&&s.bytes().enumerate().all(|(i,c)|if i==4||i==7 {c==b'-'} else {c.is_ascii_digit()});
    f.len()>=3&&numeric(f[f.len()-1])&&numeric(f[f.len()-2])&&f.iter().any(|s|date(s))
}

pub(crate) fn tumvie_name(path:&Path)->bool {
    let Some(name)=path.file_name().and_then(|n|n.to_str()) else {return false};
    name.strip_suffix("-events_left.h5").or_else(||name.strip_suffix("-events_right.h5")).is_some_and(|s|!s.is_empty())
}

fn status(n:i32,what:&str)->Result<()> {if n<0{Err(format!("HDF5 failed: {what}"))}else{Ok(())}}
struct Handle<'a>{api:&'a Api,id:Hid,close:&'static [u8]}
impl<'a> Handle<'a>{fn new(api:&'a Api,id:Hid,close:&'static [u8])->Self{Self{api,id,close}}}
impl Drop for Handle<'_>{fn drop(&mut self){self.api.close(self.close,self.id)}}
struct Data {raw:Vec<u8>,dims:Vec<u64>,size:usize,members:Vec<(String,usize,Scalar)>,scalar:Option<Scalar>}
impl Data {
    fn val(&self,i:usize,unit:&str)->Result<i64>{self.scalar.as_ref().ok_or("compound array used as scalar")?.integer(self.raw.get(i*self.size..).ok_or("HDF5 scalar index outside extent")?,unit)}
    fn len(&self)->usize{self.raw.len()/self.size}
}

pub(crate) fn read(path:&Path,o:&Options,b:&mut Builder,events:bool)->Result<()> {read_mode(path,o,b,events,None)}

const CONTIGUOUS_ROWS:usize=1<<20;
pub(crate) fn read_stream(path:&Path,o:&Options,b:&mut Builder,slot:&mut Option<EventListStream>)->Result<()> {read_mode(path,o,b,true,Some(slot))}

fn read_mode(path:&Path,o:&Options,b:&mut Builder,events:bool,stream:Option<&mut Option<EventListStream>>)->Result<()> {
    let _lock=LOCK.lock().unwrap_or_else(|e|e.into_inner());
    let api=match Api::load() {
        Ok(api)=>api,
        Err(_) if stream.is_some()=>return Ok(()),
        Err(missing)=>return crate::hdf5_plain::read(path,o,b,events).map_err(|plain|format!("{missing}; without it: {plain}")),
    };
    // Return named errors through Result. C's automatic stderr printer would escape Rust's test capture
    // and split its result line; restore the caller's callback even when an open/read fails.
    let _silence=ErrorSilence::new(&api)?;
    let p=CString::new(path.to_string_lossy().as_bytes()).map_err(|_|"NUL in filename")?;
    let file=unsafe{let f=api.lib.get::<unsafe extern "C" fn(*const c_char,u32,Hid)->Hid>(b"H5Fopen\0").map_err(|e|e.to_string())?;f(p.as_ptr(),0,0)};
    if file<0 {return Err("HDF5 file could not be opened".into());}
    let file=Handle::new(&api,file,b"H5Fclose\0");
    let names=api.names(file.id)?;
    let mut candidates=Vec::new();
    for prefix in ["events","prophesee/left","prophesee/right",""] {
        let key=|f:&str|if prefix.is_empty(){f.to_string()}else{format!("{prefix}/{f}")};
        if ["x","y","t","p"].iter().all(|f|names.contains(&key(f))) {candidates.push(prefix.to_string());}
    }
    for prefix in ["davis/left/events","davis/right/events","events","CD/events"] {
        if names.contains(&prefix.to_string()) && !candidates.iter().any(|c|c==prefix) {
            if api.open(b"H5Dopen2\0",file.id,prefix).map(|id|{api.close(b"H5Dclose\0",id);}).is_ok(){candidates.push(prefix.into());}
        }
    }
    if candidates.is_empty() && ["dvs/data","dvs/timestamp"].iter().all(|n|names.iter().any(|x|x==n)) {
        if stream.is_some() {return Ok(());}
        return ddd17(&api,file.id,b,events);
    }
    let selected=select(&candidates,&names,o.stream.as_deref())?;
    let dsec=selected=="events" && names.contains(&"t_offset".into());
    if dsec && !names.contains(&"ms_to_idx".into()) {return Err("DSEC layout missing ms_to_idx".into());}
    let mvsec=selected.starts_with("davis/");
    let m3ed=selected.starts_with("prophesee/");
    if dsec {b.geometry((640,480),"DSEC convention")?;}
    else if mvsec {b.geometry((346,260),"MVSEC DAVIS346 convention")?;}
    else if m3ed {
        let d=api.dataset(file.id,&format!("{selected}/calib/resolution"))?;
        if d.len()!=2{return Err("M3ED calib/resolution must contain width,height".into());}
        b.geometry((u16::try_from(d.val(0,"us")?).map_err(|_|"invalid M3ED width")?,u16::try_from(d.val(1,"us")?).map_err(|_|"invalid M3ED height")?),"M3ED calib/resolution")?;
    }
    else if [format!("{selected}/width"),"width".into()].iter().any(|p|names.contains(p)) && [format!("{selected}/height"),"height".into()].iter().any(|p|names.contains(p)) {
        let wp=if names.contains(&format!("{selected}/width")){format!("{selected}/width")}else{"width".into()};
        let hp=if names.contains(&format!("{selected}/height")){format!("{selected}/height")}else{"height".into()};
        let w=api.dataset(file.id,&wp)?;let h=api.dataset(file.id,&hp)?;
        if w.len()!=1 || h.len()!=1 {return Err("HDF5 width/height must be scalars".into());}
        b.geometry((u16::try_from(w.val(0,"us")?).map_err(|_|"invalid HDF5 width")?,u16::try_from(h.val(0,"us")?).map_err(|_|"invalid HDF5 height")?),"HDF5 width/height")?;
    } else if b.geometry.is_none() && megapixel_name(path) {
        let Some(g)=crate::registry::read_options("1mpx").0 else {return Err("1mpx read option missing".into())};
        b.geometry(g,"1Mpx recording name")?;
    } else if b.geometry.is_none() && !dsec && selected=="events" && names.contains(&"ms_to_idx".into()) && tumvie_name(path) {
        let Some(g)=crate::registry::read_options("tum-vie").0 else {return Err("tum-vie read option missing".into())};
        b.geometry(g,"TUM-VIE recording name")?;
    } else {b.require_geometry()?;}
    let offset=if dsec {
        let d=api.dataset(file.id,"t_offset")?;if d.len()!=1{return Err("DSEC t_offset must be scalar".into());}d.val(0,"us")?
    } else {0};
    b.format=if dsec{"HDF5/DSEC"}else if mvsec{"HDF5/MVSEC"}else if m3ed{"HDF5/M3ED"}else{"HDF5/event-list"}.into();
    b.note(format!("hdf5.stream:{selected};time_offset_us:{offset};found:{names:?}"));
    if names.contains(&"event_vision_sdk/header".to_string()) {
        let d=api.dataset(file.id,"event_vision_sdk/header")?;
        let json:Vec<u8>=(0..d.len()).map(|i|d.val(i,"us").map(|v|v as u8)).collect::<Result<_>>()?;
        let pairs:Vec<(String,String)>=serde_json::from_slice(&json).map_err(|e|format!("HDF5 event_vision_sdk/header: {e}"))?;
        b.header.extend(pairs);
    }
    if b.ns && !mvsec {return Err("timestamp_unit='ns' applies only to ROS readers and MVSEC HDF5".into());}
    if !events {return Ok(());}
    let key=|f:&str|if selected.is_empty(){f.to_string()}else{format!("{selected}/{f}")};
    if names.contains(&key("x")) {
        let os=std::fs::File::open(path).ok();
        let [cx,cy,cp,ct]=[key("x"),key("y"),key("p"),key("t")].map(|k|api.column(file.id,&k,os.as_ref()));
        let (cx,cy,cp,ct)=(cx?,cy?,cp?,ct?);
        if [cy.n,cp.n,ct.n].iter().any(|&n|n!=cx.n) {return Err("HDF5 event columns must be one-dimensional and equal length".into());}
        b.room(cx.n as u64)?;
        // RVT's event-list input uses either 0/1 or -1/+1. DSEC and M3ED remain binary.
        let signed_layout=!dsec && !m3ed && matches!(selected.as_str(),"events"|"");
        let g=b.geometry.ok_or("missing geometry")?;
        if let Some(slot)=stream {
            *slot=EventListStream::new(path,g,[cx,cy,cp,ct],signed_layout,offset,b.strict)?;
            return Ok(());
        }
        let checks=[Check::Below(g.width),Check::Below(g.height),Check::Polarity,Check::Time(offset)];
        let (x,y,p,t)=match os.as_ref().filter(|_|[&cx,&cy,&cp,&ct].iter().all(|c|c.chunks.is_some())) {
            Some(os)=>api.decode4([&cx,&cy,&cp,&ct],os,checks)?,
            None=>(api.decode::<u16>(file.id,&cx,os.as_ref(),checks[0])?,api.decode::<u16>(file.id,&cy,os.as_ref(),checks[1])?,
                api.decode::<u8>(file.id,&cp,os.as_ref(),checks[2])?,api.decode::<i64>(file.id,&ct,os.as_ref(),checks[3])?),
        };
        adopt_columns(b,g,x,y,p,t,signed_layout)?;
    } else if stream.is_some() {
        return Ok(());
    } else {
        let d=api.dataset(file.id,&selected)?;
        if !d.members.is_empty() {
            if d.dims.len()!=1 || d.members.len()!=4 || !["x","y","t","p"].iter().all(|name|d.members.iter().any(|(n,_,_)|n==name)) {return Err(format!("unknown HDF5 event compound fields {:?}",d.members));}
            for row in d.raw.chunks_exact(d.size) {
                let get=|name:&str|->Result<i64>{let (_,off,s)=d.members.iter().find(|(n,_,_)|n==name).ok_or("missing compound field")?;s.integer(&row[*off..],"us")};
                b.event(get("x")?,get("y")?,get("p")?,get("t")?)?;
            }
        } else {
            if d.dims.len()!=2 || d.dims[1]!=4 || (!mvsec && o.columns.is_none()) {return Err(format!("ambiguous HDF5 array {selected} shape {:?}; only MVSEC declares Nx4 x,y,t(seconds),p; another Nx4 array needs columns='xytp' (or another permutation)",d.dims));}
            if !mvsec {
                let order=o.columns.as_deref().unwrap_or_default();
                let mut chars:Vec<_>=order.chars().collect();chars.sort_unstable();
                if chars!=['p','t','x','y'] {return Err("columns must be a permutation of xytp".into());}
                if d.scalar.is_none() {return Err(format!("HDF5 array {selected} must be numeric"));}
                b.note(format!("hdf5.columns:{order}"));
                let at=|i:usize,name:char|->Result<i64>{d.val(i*4+order.find(name).ok_or("missing column")?,"us").map_err(|e|format!("record {i} column {name}: {e}"))};
                for i in 0..d.dims[0] as usize {b.event(at(i,'x')?,at(i,'y')?,at(i,'p')?,at(i,'t')?)?;}
                return Ok(());
            }
            // MVSEC stores polarity as -1/+1 and time as float seconds since the ROS epoch.
            let n=d.dims[0] as usize;
            let (mut negative,mut zero)=(false,false);
            for i in 0..n {match d.val(i*4+3,"us")? {-1=>negative=true,0=>zero=true,1=>{},v=>return Err(format!("record {i}: MVSEC polarity {v}; expected -1/+1 or 0/1"))}}
            if zero && negative {return Err("mixed signed/binary MVSEC polarity (-1 and 0)".into());}
            b.note(format!("hdf5.polarity:{}",if negative {"signed_minus1_plus1_to_0_1"} else {"binary_0_1"}));
            let s=d.scalar.clone().ok_or("MVSEC events must be a numeric array")?;
            for i in 0..n {
                let raw=&d.raw[(i*4+2)*d.size..];
                let t=if b.ns {seconds_ns(&s,raw).ok_or_else(||format!("record {i}: MVSEC time is not a finite second count"))?}
                    else {s.integer(raw,"s").map_err(|_|format!("record {i}: MVSEC float seconds are not an exact integer microsecond; open with timestamp_unit='ns' to keep every stored value"))?};
                let p=d.val(i*4+3,"us")?;
                b.event(d.val(i*4,"us")?,d.val(i*4+1,"us")?,i64::from(p==1),t)?;
            }
        }
    }
    Ok(())
}

fn ddd17(api:&Api,file:Hid,b:&mut Builder,events:bool)->Result<()> {
    use unievent_evidence::{Cause,Stage};
    use unievent_core::count::{Count,Unit};
    b.geometry((346,260),"DDD17 DAVIS346B")?;
    b.format="HDF5/DDD17".into();
    b.note("hdf5.stream:dvs/data;layout:DDD17 cAER packets (AEDAT 3.1)".into());
    if b.ns {return Err("timestamp_unit='ns' applies only to ROS readers and MVSEC HDF5".into());}
    if !events {return Ok(());}
    let stamp=api.dataset(file,"dvs/timestamp")?;
    let (mut zero,mut other,mut packets,mut invalid,mut mismatch)=(0u64,0u64,0u64,0u64,0u64);
    let rows=api.vlen_rows(file,"dvs/data",|i,[_,head,body]|{
        if i>=stamp.len() {return Err(format!("DDD17 row {i} has no dvs/timestamp entry"));}
        if stamp.val(i,"us")?==0 {zero+=1;return Ok(());}
        if head.len()!=28 {return Err(format!("DDD17 row {i}: cAER packet header is {} bytes, not 28",head.len()));}
        let h=|k:usize|i32::from_le_bytes(head[k..k+4].try_into().unwrap());
        if i16::from_le_bytes([head[0],head[1]])!=1 {other+=1;return Ok(());}
        let (size,overflow,number,valid)=(h(4),h(12),h(20),h(24));
        if size!=8 || overflow<0 || number<0 || body.len()<number as usize*8 {return Err(format!("DDD17 row {i}: polarity packet of event size {size}, overflow {overflow}, {number} events in {} bytes",body.len()));}
        packets+=1;
        let mut kept=0i64;
        for e in body[..number as usize*8].chunks_exact(8) {
            let d=u32::from_le_bytes(e[..4].try_into().unwrap());
            let ts=i32::from_le_bytes(e[4..].try_into().unwrap());
            if ts<0 {return Err(format!("DDD17 row {i}: negative 32-bit event timestamp {ts}"));}
            if d&1==0 {invalid+=1;continue;}
            kept+=1;
            b.event(i64::from(d>>17&0x7fff),i64::from(d>>2&0x7fff),i64::from(d>>1&1),i64::from(overflow)<<31|i64::from(ts))?;
        }
        mismatch+=u64::from(kept!=i64::from(valid));
        Ok(())
    })?;
    if rows!=stamp.len() {return Err(format!("DDD17 dvs/data has {rows} rows but dvs/timestamp has {}",stamp.len()));}
    b.ledger.anomaly(Stage::Decode,"ddd17_zero_time_rows",zero);
    b.ledger.anomaly(Stage::Decode,"ddd17_polarity_packets",packets);
    b.ledger.anomaly(Stage::Decode,"ddd17_other_packets",other);
    b.ledger.anomaly(Stage::Decode,"ddd17_invalid_events",invalid);
    b.ledger.anomaly(Stage::Decode,"ddd17_valid_count_mismatches",mismatch);
    if invalid>0 {b.ledger.record(Stage::Decode,Cause::IntentionalFilter,0,0,Count::exact(Unit::Events,invalid),None);}
    Ok(())
}

use h5cols::Col;

/// Decoded event columns into the builder, refused at the first coordinate outside the geometry or polarity that is
/// not binary; a signed layout (RVT's 0/1 or -1/+1) maps -1 to 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adopt_columns(b:&mut Builder,g:unievent_core::Geometry,(mut x,sx):Col<u16>,(mut y,sy):Col<u16>,(mut p,sp):Col<u8>,(mut t,st):Col<i64>,signed_layout:bool)->Result<()> {
    let first=|s:&[(usize,Stats)]|s.iter().find_map(|(_,s)|s.bad);
    let (negative,zero)=(sp.iter().any(|(_,s)|s.neg),sp.iter().any(|(_,s)|s.zero));
    let mut bad_p=first(&sp);
    if signed_layout {
        if let Some((_,value))=bad_p {return Err(format!("invalid RVT HDF5 polarity {value}; expected 0/1 or -1/+1"));}
        if negative && zero {return Err("mixed signed/binary HDF5 polarity (-1 and 0)".into());}
        b.note(if negative {"hdf5.polarity:signed_minus1_plus1_to_0_1"} else {"hdf5.polarity:binary_0_1"}.into());
        if negative {for v in p.iter_mut() {*v=(*v==1) as u8;}}
    } else if negative {
        let i=p.iter().position(|&v|v==0xFF).unwrap();
        bad_p=bad_p.filter(|(j,_)|*j<i).or(Some((i,-1)));
    }
    let (bad_x,bad_y)=(first(&sx),first(&sy));
    let outside=bad_x.is_some()||bad_y.is_some();
    let (bad_x,bad_y)=if b.strict {(bad_x,bad_y)} else {(None,None)};
    if let Some(i)=[bad_x,bad_y,bad_p].iter().flatten().map(|(i,_)|*i).min() {
        let at=|bad:Option<(usize,i64)>,col:&[u16]|bad.filter(|(j,_)|*j==i).map_or(col[i] as i64,|(_,v)|v);
        return Err(if bad_x.is_some_and(|(j,_)|j==i) || bad_y.is_some_and(|(j,_)|j==i) {
            format!("record {i}: coordinate ({},{}) outside {}x{}",at(bad_x,&x),at(bad_y,&y),g.width,g.height)
        } else {format!("record {i}: polarity {} is not binary",bad_p.unwrap().1)});
    }
    if outside {
        let k=keep_inside(g,&mut x,&mut y,&mut p,&mut t);
        b.out_of_frame+=(x.len()-k) as u64;
        x.truncate(k);y.truncate(k);p.truncate(k);t.truncate(k);
        let regressions=t.windows(2).filter(|w|w[1]<w[0]).count() as u64;
        return b.adopt(x,y,p,t,regressions);
    }
    let regressions=st.iter().map(|(_,s)|s.regressions).sum::<u64>()+st.windows(2).filter(|w|w[1].1.first<w[0].1.last).count() as u64;
    b.adopt(x,y,p,t,regressions)
}

fn keep_inside(g:unievent_core::Geometry,x:&mut [u16],y:&mut [u16],p:&mut [u8],t:&mut [i64])->usize {
    let mut k=0;
    for i in 0..x.len() {
        if x[i]<g.width && y[i]<g.height {x[k]=x[i];y[k]=y[i];p[k]=p[i];t[k]=t[i];k+=1;}
    }
    k
}

/// Stored seconds as the integer nanosecond whose correctly rounded value in seconds is the stored value,
/// so the original number is recovered exactly. `None` when no integer nanosecond does that.
fn seconds_ns(s:&Scalar,raw:&[u8])->Option<i64> {
    if s.kind!=b'f' {return s.integer(raw,"s").ok()?.checked_mul(1000);}
    let f=if s.size==4 {f32::from_bits(s.integer_bits(raw)? as u32) as f64} else {f64::from_bits(s.integer_bits(raw)?)};
    exact_ns(f)
}
pub(crate) fn exact_ns(f:f64)->Option<i64> {
    if !f.is_finite() {return None;}
    if f==0.0 {return Some(0);}
    let bits=f.to_bits();
    let exp=((bits>>52)&0x7ff) as i32;
    if exp==0 {return None;}
    let frac=bits&((1<<52)-1);
    let (m,e)=((frac|1<<52) as i128,exp-1075); // |f| = m * 2^e
    let n=if e>=0 {
        m.checked_mul(1_000_000_000)?.checked_mul(1i128.checked_shl(e as u32).filter(|&v|v>0)?)?
    } else {
        let k=(-e) as u32;
        if k>100 {return None;}
        let num=m*1_000_000_000;
        let n=(num+(1i128<<(k-1)))>>k;
        // The double nearest n/1e9 is f when n lies within half a spacing of f; the spacing below a power of two is half as wide.
        let half=if frac==0 {250_000_000} else {500_000_000};
        if ((n<<k)-num).abs()>=half {return None;}
        n
    };
    let n=i64::try_from(n).ok()?;
    Some(if bits>>63!=0 {-n} else {n})
}

pub(crate) fn select(candidates:&[String],names:&[String],stream:Option<&str>)->Result<String> {
    if let Some(s)=stream {
        let s=s.trim_start_matches('/');if !candidates.iter().any(|c|c==s){return Err(format!("HDF5 stream {s:?} absent; event candidates {candidates:?}; found {names:?}"));}Ok(s.to_string())
    } else if candidates.len()==1 {Ok(candidates[0].clone())}
    else if candidates.len()==2 && candidates[0]=="prophesee/left" && candidates[1]=="prophesee/right" {Ok("prophesee/left".into())}
        else {Err(format!("HDF5 layout unknown or ambiguous; event candidates {candidates:?}; found {names:?}; choose stream when several event lists exist"))}
}

struct StreamCol {chunks:Vec<Chunk>,chunk:usize,filter:Option<Filter>,scalar:Scalar}

pub(crate) struct EventListStream {
    file:std::fs::File,
    cols:[StreamCol;4],
    n:usize,
    pos:usize,
    unit:usize,
    g:unievent_core::Geometry,
    signed:bool,
    offset:i64,
    neg:bool,
    zero:bool,
    last:Option<i64>,
    regressions:u64,
    scratch:Vec<u8>,
    strict:bool,
    dropped:u64,
}

fn gcd(a:usize,b:usize)->usize {if b==0 {a} else {gcd(b,a%b)}}

impl EventListStream {
    fn new(path:&Path,g:unievent_core::Geometry,cols:[Column;4],signed:bool,offset:i64,strict:bool)->Result<Option<Self>> {
        if cols.iter().any(|c|c.chunks.is_none()) {return Ok(None);}
        let n=cols[0].n;
        let cols=cols.map(|c|{let (chunks,chunk,filter)=c.chunks.unwrap();StreamCol{chunks,chunk,filter,scalar:c.scalar}});
        let unit=cols.iter().try_fold(1usize,|u,c|(u/gcd(u,c.chunk)).checked_mul(c.chunk)).filter(|&u|u<=1<<22).unwrap_or(cols[3].chunk);
        if unit==0 {return Ok(None);}
        let Ok(file)=std::fs::File::open(path) else {return Ok(None)};
        Ok(Some(Self{file,cols,n,pos:0,unit,g,signed,offset,neg:false,zero:false,last:None,regressions:0,scratch:Vec::new(),strict,dropped:0}))
    }

    pub(crate) fn len(&self)->usize {self.n}
    pub(crate) fn left(&self)->usize {self.n-self.pos}
    pub(crate) fn regressions(&self)->u64 {self.regressions}
    pub(crate) fn dropped(&self)->u64 {self.dropped}
    pub(crate) fn last(&self)->Option<i64> {self.last}
    pub(crate) fn polarity_note(&self)->Option<&'static str> {
        self.signed.then_some(if self.neg {"hdf5.polarity:signed_minus1_plus1_to_0_1"} else {"hdf5.polarity:binary_0_1"})
    }

    fn fill<T:h5cols::Elem>(file:&std::fs::File,c:&StreamCol,check:Check,a:usize,out:&mut [T],scratch:&mut Vec<u8>)->Result<Vec<Stats>> {
        let e=a+out.len();
        let mut stats=Vec::new();
        let mut start=a;
        while start<e {
            let end=(start/c.chunk*c.chunk+c.chunk).min(e);
            stats.push(h5cols::chunk_into(file,&c.chunks[start/c.chunk],c.chunk,c.filter.as_ref(),&c.scalar,check,start,&mut out[start-a..end-a],scratch)?);
            start=end;
        }
        Ok(stats)
    }

    pub(crate) fn unit(&self)->usize {self.unit}

    unsafe fn fill_rows(&mut self,a:usize,m:usize,rows:Rows)->Result<[Vec<Stats>;4]> {
        let (g,offset,unit,file,cols)=(self.g,self.offset,self.unit,&self.file,&self.cols);
        let one=|k:usize,c:usize,scratch:&mut Vec<u8>|->Result<Vec<Stats>> {
            let (lo,hi)=(k*unit,((k+1)*unit).min(m));
            let rows=rows;
            unsafe {match c {
                0=>Self::fill(file,&cols[0],Check::Below(g.width),a+lo,rows.x.part(lo,hi),scratch),
                1=>Self::fill(file,&cols[1],Check::Below(g.height),a+lo,rows.y.part(lo,hi),scratch),
                2=>Self::fill(file,&cols[2],Check::Polarity,a+lo,rows.p.part(lo,hi),scratch),
                _=>Self::fill(file,&cols[3],Check::Time(offset),a+lo,rows.t.part(lo,hi),scratch),
            }}
        };
        let units=m.div_ceil(unit);
        let jobs=units*4;
        let workers=unievent_parallel::threads().min(jobs);
        let pool=if workers<2 || unievent_parallel::in_worker() {None} else {unievent_parallel::pool_for(workers)};
        let mut out:[Vec<Stats>;4]=Default::default();
        let Some(pool)=pool else {
            let mut scratch=std::mem::take(&mut self.scratch);
            let r=(0..jobs).try_for_each(|j|{out[j%4].extend(one(j/4,j%4,&mut scratch)?);Ok::<_,String>(())});
            self.scratch=scratch;
            r?;
            return Ok(out);
        };
        let slots:Vec<Mutex<Option<Result<Vec<Stats>>>>>=(0..jobs).map(|_|Mutex::new(None)).collect();
        pool.in_place_scope(|scope| {
            for j in [3,0,1,2].into_iter().flat_map(|c|(0..units).map(move |k|k*4+c)) {
                let (slot,one)=(&slots[j],&one);
                scope.spawn(move |_| {let r=one(j/4,j%4,&mut Vec::new());*slot.lock().unwrap_or_else(|e|e.into_inner())=Some(r);});
            }
        });
        for (j,slot) in slots.into_iter().enumerate() {
            out[j%4].extend(slot.into_inner().unwrap_or_else(|e|e.into_inner()).ok_or("HDF5 block worker stopped")??);
        }
        Ok(out)
    }

    pub(crate) fn seek(&mut self,pos:usize)->Result<()> {
        if pos>self.n || (pos%self.unit!=0 && pos!=self.n) {return Err(format!("seek to record {pos}: not a block start of {} records",self.unit));}
        self.pos=pos;
        Ok(())
    }

    fn block_times(file:&std::fs::File,c:&StreamCol,offset:i64,a:usize,t:&mut [i64],scratch:&mut Vec<u8>)->Result<[i64;4]> {
        Self::fill(file,c,Check::Time(offset),a,t,scratch)?;
        let (mut lo,mut hi,mut sorted)=(t[0],t[0],1);
        for w in t.windows(2) {if w[1]<w[0] {sorted=0;}}
        for &v in t.iter() {lo=lo.min(v);hi=hi.max(v);}
        Ok([t[0],lo,hi,sorted])
    }

    pub(crate) fn time_index(&mut self)->Result<Vec<[i64;4]>> {
        let (n,unit,offset)=(self.n,self.unit,self.offset);
        let units=n.div_ceil(unit);
        let workers=unievent_parallel::threads().min(units);
        let pool=if workers<2 || unievent_parallel::in_worker() {None} else {unievent_parallel::pool_for(workers)};
        let Some(pool)=pool else {
            let mut t=vec![0i64;unit];
            let mut scratch=std::mem::take(&mut self.scratch);
            let r=(0..units).map(|k|{let (a,e)=(k*unit,((k+1)*unit).min(n));Self::block_times(&self.file,&self.cols[3],offset,a,&mut t[..e-a],&mut scratch)}).collect();
            self.scratch=scratch;
            return r;
        };
        let (file,col)=(&self.file,&self.cols[3]);
        let per=units.div_ceil(workers*4).max(1);
        let slots:Vec<Mutex<Option<Result<Vec<[i64;4]>>>>>=(0..units.div_ceil(per)).map(|_|Mutex::new(None)).collect();
        pool.in_place_scope(|scope| {
            for (j,slot) in slots.iter().enumerate() {
                scope.spawn(move |_| {
                    let (mut t,mut scratch)=(vec![0i64;unit],Vec::new());
                    let r=(j*per..((j+1)*per).min(units)).map(|k|{let (a,e)=(k*unit,((k+1)*unit).min(n));Self::block_times(file,col,offset,a,&mut t[..e-a],&mut scratch)}).collect();
                    *slot.lock().unwrap_or_else(|e|e.into_inner())=Some(r);
                });
            }
        });
        let mut out=Vec::with_capacity(units);
        for slot in slots {out.extend(slot.into_inner().unwrap_or_else(|e|e.into_inner()).ok_or("HDF5 index worker stopped")??);}
        Ok(out)
    }

    pub(crate) fn prefix_index(&mut self)->Result<Option<Vec<[i64;4]>>> {
        let (n,unit,offset)=(self.n,self.unit,self.offset);
        let units=n.div_ceil(unit);
        if units==0 {return Ok(Some(Vec::new()));}
        let (file,col)=(&self.file,&self.cols[3]);
        if col.filter.as_ref().is_some_and(|f|f.blosc) {return Ok(None);}
        let first=|k:usize|->Result<i64> {h5cols::first_value(file,&col.chunks[k*unit/col.chunk],col.filter.as_ref(),&col.scalar,Check::Time(offset),k*unit)};
        let mut firsts=vec![0i64;units];
        let workers=unievent_parallel::threads().min(units);
        let pool=if workers<2 || unievent_parallel::in_worker() {None} else {unievent_parallel::pool_for(workers)};
        match pool {
            None=>{for (k,f) in firsts.iter_mut().enumerate() {*f=first(k)?;}}
            Some(pool)=>{
                let per=units.div_ceil(workers*4).max(1);
                let failed=Mutex::new(None::<String>);
                pool.in_place_scope(|scope| {
                    for (j,part) in firsts.chunks_mut(per).enumerate() {
                        let (first,failed)=(&first,&failed);
                        scope.spawn(move |_| {
                            for (i,f) in part.iter_mut().enumerate() {
                                match first(j*per+i) {Ok(v)=>*f=v,Err(e)=>{*failed.lock().unwrap_or_else(|e|e.into_inner())=Some(e);return;}}
                            }
                        });
                    }
                });
                if let Some(e)=failed.into_inner().unwrap_or_else(|e|e.into_inner()) {return Err(e);}
            }
        }
        if firsts.windows(2).any(|w|w[1]<w[0]) {return Ok(None);}
        let k=units-1;
        let mut t=vec![0i64;n-k*unit];
        let last=Self::block_times(file,col,offset,k*unit,&mut t,&mut Vec::new())?;
        if last[3]!=1 || last[0]!=firsts[k] {return Ok(None);}
        let mut rows:Vec<[i64;4]>=(0..k).map(|j|[firsts[j],firsts[j],firsts[j+1],2]).collect();
        rows.push(last);
        Ok(Some(rows))
    }

    fn t_chunk(&mut self,start:usize,buf:&mut [i64])->Result<usize> {
        let m=self.cols[3].chunk.min(self.n-start);
        Self::fill(&self.file,&self.cols[3],Check::Time(self.offset),start,&mut buf[..m],&mut self.scratch)?;
        Ok(m)
    }

    fn block_first(&mut self,u:usize,probes:&mut std::collections::BTreeMap<usize,i64>,buf:&mut [i64])->Result<i64> {
        if let Some(&v)=probes.get(&u) {return Ok(v);}
        self.t_chunk(u*self.unit,buf)?;
        probes.insert(u,buf[0]);
        Ok(buf[0])
    }

    fn blocks_before(&mut self,from:usize,time:i64,inclusive:bool,probes:&mut std::collections::BTreeMap<usize,i64>,buf:&mut [i64])->Result<usize> {
        let (mut lo,mut hi)=(from,self.n.div_ceil(self.unit));
        while lo<hi {
            let mid=lo+(hi-lo)/2;
            let v=self.block_first(mid,probes,buf)?;
            if v<time||(inclusive&&v==time) {lo=mid+1;} else {hi=mid;}
        }
        Ok(lo)
    }

    pub(crate) fn locate(&mut self,ends:&[i64],dt:i64)->Result<Option<Vec<(usize,usize,Option<i64>)>>> {
        let chunk=self.cols[3].chunk;
        if chunk==0||self.unit%chunk!=0 {return Ok(None);}
        let mut probes=std::collections::BTreeMap::new();
        let mut buf=vec![0i64;chunk];
        let mut blocks:Vec<(usize,usize)>=Vec::new();
        let (mut i,mut from)=(0,0);
        while i<ends.len() {
            let (lo,mut hi)=(ends[i].saturating_sub(dt),ends[i]);
            i+=1;
            while i<ends.len()&&ends[i].saturating_sub(dt)<=hi {hi=ends[i];i+=1;}
            let a=self.blocks_before(from,lo.saturating_sub(LATE_EVENT_SLACK_US),false,&mut probes,&mut buf)?;
            let b=self.blocks_before(a,hi,true,&mut probes,&mut buf)?;
            from=a;
            let a=a.saturating_sub(1);
            if b<=a {continue;}
            match blocks.last_mut() {
                Some(last) if last.1>=a => last.1=b,
                _ => blocks.push((a,b)),
            }
        }
        if !probes.values().zip(probes.values().skip(1)).all(|(p,q)|p<=q) {return Ok(None);}
        let mut runs=Vec::with_capacity(blocks.len());
        for (a,b) in blocks {
            let start=a*self.unit;
            let prior=if start==0 {None} else {
                let m=self.t_chunk((start-1)/chunk*chunk,&mut buf)?;
                buf[..m].iter().copied().max()
            };
            runs.push((start,(b*self.unit).min(self.n),prior));
        }
        Ok(Some(runs))
    }

    pub(crate) fn span(&self,want:usize)->usize {(self.pos+want.max(1).div_ceil(self.unit)*self.unit).min(self.n)-self.pos.min(self.n)}

    pub(crate) fn next(&mut self,want:usize)->Result<Option<(Vec<u16>,Vec<u16>,Vec<u8>,Vec<i64>)>> {
        let m=self.span(want);
        let (mut x,mut y,mut p,mut t)=(Vec::<u16>::with_capacity(m),Vec::<u16>::with_capacity(m),Vec::<u8>::with_capacity(m),Vec::<i64>::with_capacity(m));
        let rows=Rows{x:RowPtr(x.as_mut_ptr()),y:RowPtr(y.as_mut_ptr()),p:RowPtr(p.as_mut_ptr()),t:RowPtr(t.as_mut_ptr())};
        let Some(k)=(unsafe{self.next_rows(want,rows)})? else {return Ok(None)};
        unsafe {x.set_len(k);y.set_len(k);p.set_len(k);t.set_len(k);}
        Ok(Some((x,y,p,t)))
    }

    pub(crate) fn next_into(&mut self,want:usize,spare:&mut unievent_core::CdSpare<'_>)->Result<Option<usize>> {
        let m=self.span(want);
        if spare.room()<m {return Err(format!("HDF5 block of {m} records exceeds the {} rows lent",spare.room()));}
        let (x,y,p,t)=spare.next_rows();
        let Some(k)=(unsafe{self.next_rows(want,Rows{x:RowPtr(x),y:RowPtr(y),p:RowPtr(p),t:RowPtr(t)})})? else {return Ok(None)};
        unsafe {spare.assume_pushed(k)};
        Ok(Some(k))
    }

    unsafe fn next_rows(&mut self,want:usize,rows:Rows)->Result<Option<usize>> {
        if self.pos>=self.n {return Ok(None);}
        let a=self.pos;
        let m=self.span(want);
        let e=a+m;
        let [sx,sy,sp,st]=unsafe{self.fill_rows(a,m,rows)}?;
        let (x,y,p,t)=unsafe{(rows.x.part_written(m),rows.y.part_written(m),rows.p.part_written(m),rows.t.part_written(m))};
        let first=|s:&[Stats]|s.iter().find_map(|s|s.bad);
        let (neg,zero)=(sp.iter().any(|s|s.neg),sp.iter().any(|s|s.zero));
        let mut bad_p=first(&sp);
        if self.signed {
            if let Some((_,value))=bad_p {return Err(format!("invalid RVT HDF5 polarity {value}; expected 0/1 or -1/+1"));}
            self.neg|=neg;self.zero|=zero;
            if self.neg && self.zero {return Err("mixed signed/binary HDF5 polarity (-1 and 0)".into());}
            if self.neg {for v in p.iter_mut() {*v=(*v==1) as u8;}}
        } else if neg {
            let i=a+p.iter().position(|&v|v==0xFF).unwrap();
            bad_p=bad_p.filter(|(j,_)|*j<i).or(Some((i,-1)));
        }
        let (bad_x,bad_y)=(first(&sx),first(&sy));
        let outside=bad_x.is_some()||bad_y.is_some();
        let (bad_x,bad_y)=if self.strict {(bad_x,bad_y)} else {(None,None)};
        if let Some(i)=[bad_x,bad_y,bad_p].iter().flatten().map(|(i,_)|*i).min() {
            let at=|bad:Option<(usize,i64)>,col:&[u16]|bad.filter(|(j,_)|*j==i).map_or(col[i-a] as i64,|(_,v)|v);
            return Err(if bad_x.is_some_and(|(j,_)|j==i) || bad_y.is_some_and(|(j,_)|j==i) {
                format!("record {i}: coordinate ({},{}) outside {}x{}",at(bad_x,&x),at(bad_y,&y),self.g.width,self.g.height)
            } else {format!("record {i}: polarity {} is not binary",bad_p.unwrap().1)});
        }
        let k=if outside {keep_inside(self.g,x,y,p,t)} else {m};
        self.dropped+=(m-k) as u64;
        let t=&t[..k];
        self.regressions+=if outside {t.windows(2).filter(|w|w[1]<w[0]).count() as u64} else {st.iter().map(|s|s.regressions).sum::<u64>()+st.windows(2).filter(|w|w[1].first<w[0].last).count() as u64};
        if let (Some(l),Some(&f))=(self.last,t.first()) {self.regressions+=u64::from(f<l);}
        if let Some(&l)=t.last() {self.last=Some(l);}
        self.pos=e;
        Ok(Some(k))
    }
}

#[derive(Clone,Copy)]
struct RowPtr<T>(*mut T);
unsafe impl<T> Send for RowPtr<T> {}
unsafe impl<T> Sync for RowPtr<T> {}
impl<T> RowPtr<T> {
    unsafe fn part<'a>(self,lo:usize,hi:usize)->&'a mut [T] {unsafe{let q=self.0.add(lo);q.write_bytes(0,hi-lo);std::slice::from_raw_parts_mut(q,hi-lo)}}
    unsafe fn part_written<'a>(self,m:usize)->&'a mut [T] {unsafe{std::slice::from_raw_parts_mut(self.0,m)}}
}
#[derive(Clone,Copy)]
struct Rows {x:RowPtr<u16>,y:RowPtr<u16>,p:RowPtr<u8>,t:RowPtr<i64>}
