use crate::buf::{ChunkData, Cols, Layout, Piece, Vecs};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr::{null, null_mut, NonNull};
use std::sync::Arc;

#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub private_data: *mut c_void,
}

#[repr(C)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

unsafe impl Send for ArrowSchema {}
unsafe impl Send for ArrowArray {}
unsafe impl Send for ArrowArrayStream {}

impl Drop for ArrowSchema {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: an unreleased schema this value still owns; the callback marks it released.
            unsafe { release(self) }
        }
    }
}

impl Drop for ArrowArray {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: an unreleased array this value still owns; the callback marks it released.
            unsafe { release(self) }
        }
    }
}

impl Drop for ArrowArrayStream {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: an unreleased stream this value still owns; the callback marks it released.
            unsafe { release(self) }
        }
    }
}

struct SchemaPrivate {
    _format: CString,
    _name: CString,
    _metadata: Option<Vec<u8>>,
    children: Vec<*mut ArrowSchema>,
}

fn metadata(pairs: &[(&str, &str)]) -> Option<Vec<u8>> {
    if pairs.is_empty() {
        return None;
    }
    let mut out = (pairs.len() as i32).to_ne_bytes().to_vec();
    for s in pairs.iter().flat_map(|(k, v)| [k, v]) {
        out.extend_from_slice(&(s.len() as i32).to_ne_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    Some(out)
}

fn schema(format: &str, name: &str, meta: &[(&str, &str)], children: Vec<ArrowSchema>) -> ArrowSchema {
    let mut p = Box::new(SchemaPrivate {
        _format: CString::new(format).expect("format has no NUL"),
        _name: CString::new(name).expect("name has no NUL"),
        _metadata: metadata(meta),
        children: children.into_iter().map(|c| Box::into_raw(Box::new(c))).collect(),
    });
    ArrowSchema {
        format: p._format.as_ptr(),
        name: p._name.as_ptr(),
        metadata: p._metadata.as_ref().map_or(null(), |m| m.as_ptr().cast()),
        flags: 0,
        n_children: p.children.len() as i64,
        children: p.children.as_mut_ptr(),
        dictionary: null_mut(),
        release: Some(release_schema),
        private_data: Box::into_raw(p).cast(),
    }
}

unsafe extern "C" fn release_schema(s: *mut ArrowSchema) {
    if s.is_null() || (*s).release.is_none() {
        return;
    }
    let p = Box::from_raw((*s).private_data as *mut SchemaPrivate);
    for &c in &p.children {
        if let Some(release) = (*c).release {
            release(c);
        }
        drop(Box::from_raw(c));
    }
    (*s).release = None;
}

pub fn events_schema(ns: bool, geometry: (u16, u16)) -> ArrowSchema {
    let g = format!("{}x{}", geometry.0, geometry.1);
    let (unit, format) = if ns { ("ns", "tsn:") } else { ("us", "tsu:") };
    let fields = vec![schema("S", "x", &[], vec![]), schema("S", "y", &[], vec![]), schema("C", "p", &[], vec![]), schema(format, "t", &[("event_vision_sdk.time_unit", unit)], vec![])];
    schema("+s", "", &[("event_vision_sdk.geometry", &g)], fields)
}

struct ArrayPrivate {
    _owner: Arc<ChunkData>,
    buffers: Vec<*const c_void>,
    children: Vec<*mut ArrowArray>,
}

fn array(owner: &Arc<ChunkData>, length: usize, offset: usize, buffers: Vec<*const c_void>, children: Vec<ArrowArray>) -> ArrowArray {
    let mut p = Box::new(ArrayPrivate { _owner: owner.clone(), buffers, children: children.into_iter().map(|c| Box::into_raw(Box::new(c))).collect() });
    ArrowArray {
        length: length as i64,
        null_count: 0,
        offset: offset as i64,
        n_buffers: p.buffers.len() as i64,
        n_children: p.children.len() as i64,
        buffers: p.buffers.as_mut_ptr(),
        children: p.children.as_mut_ptr(),
        dictionary: null_mut(),
        release: Some(release_array),
        private_data: Box::into_raw(p).cast(),
    }
}

unsafe extern "C" fn release_array(a: *mut ArrowArray) {
    if a.is_null() || (*a).release.is_none() {
        return;
    }
    let p = Box::from_raw((*a).private_data as *mut ArrayPrivate);
    for &c in &p.children {
        if let Some(release) = (*c).release {
            release(c);
        }
        drop(Box::from_raw(c));
    }
    (*a).release = None;
}

pub fn export(piece: &Piece) -> ArrowArray {
    if !matches!(piece.data.cols, Cols::Soa { .. }) {
        unreachable!("callers export column pieces");
    }
    if piece.data.seal() {
        return share(piece);
    }
    crate::seal::copied();
    let mut v = Vecs::new(Layout::Soa, piece.len);
    piece.data.copy_range_to(piece.off, piece.off + piece.len, &mut v);
    share(&Piece::whole(Arc::new(v.seal(piece.data.mono, piece.data.geometry))))
}

fn share(piece: &Piece) -> ArrowArray {
    let Cols::Soa { x, y, p, t } = &piece.data.cols else { unreachable!("callers export column pieces") };
    let column = |base: *const c_void| array(&piece.data, piece.len, piece.off, vec![null(), base], vec![]);
    let children = vec![column(x.shown().as_ptr().cast()), column(y.shown().as_ptr().cast()), column(p.shown().as_ptr().cast()), column(t.shown().as_ptr().cast())];
    array(&piece.data, piece.len, 0, vec![null()], children)
}

pub trait Batches: Send {
    fn schema(&self) -> ArrowSchema;
    fn next(&mut self) -> Result<Option<ArrowArray>, String>;
}

struct StreamPrivate {
    src: Box<dyn Batches>,
    error: Option<CString>,
}

pub fn stream(src: Box<dyn Batches>) -> ArrowArrayStream {
    ArrowArrayStream {
        get_schema: Some(stream_schema),
        get_next: Some(stream_next),
        get_last_error: Some(stream_error),
        release: Some(release_stream),
        private_data: Box::into_raw(Box::new(StreamPrivate { src, error: None })).cast(),
    }
}

const EIO: c_int = 5;

unsafe fn guarded(s: *mut ArrowArrayStream, f: impl FnOnce(&mut dyn Batches) -> Result<(), String>) -> c_int {
    let p = &mut *((*s).private_data as *mut StreamPrivate);
    let src = &mut *p.src;
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(src))) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            p.error = CString::new(e.replace('\0', " ")).ok();
            EIO
        }
        Err(_) => {
            p.error = CString::new("event_vision_sdk: the event stream panicked").ok();
            EIO
        }
    }
}

unsafe extern "C" fn stream_schema(s: *mut ArrowArrayStream, out: *mut ArrowSchema) -> c_int {
    guarded(s, |src| {
        out.write(src.schema());
        Ok(())
    })
}

unsafe extern "C" fn stream_next(s: *mut ArrowArrayStream, out: *mut ArrowArray) -> c_int {
    guarded(s, |src| {
        let next = src.next()?;
        out.write(next.unwrap_or(ArrowArray { length: 0, null_count: 0, offset: 0, n_buffers: 0, n_children: 0, buffers: null_mut(), children: null_mut(), dictionary: null_mut(), release: None, private_data: null_mut() }));
        Ok(())
    })
}

unsafe extern "C" fn stream_error(s: *mut ArrowArrayStream) -> *const c_char {
    let p = &*((*s).private_data as *const StreamPrivate);
    p.error.as_deref().map_or(null(), CStr::as_ptr)
}

unsafe extern "C" fn release_stream(s: *mut ArrowArrayStream) {
    if s.is_null() || (*s).release.is_none() {
        return;
    }
    drop(Box::from_raw((*s).private_data as *mut StreamPrivate));
    (*s).release = None;
}

pub struct One {
    pub piece: Option<Piece>,
    pub ns: bool,
    pub geometry: (u16, u16),
}

impl Batches for One {
    fn schema(&self) -> ArrowSchema {
        events_schema(self.ns, self.geometry)
    }
    fn next(&mut self) -> Result<Option<ArrowArray>, String> {
        Ok(self.piece.take().map(|p| export(&p)))
    }
}

unsafe extern "C" fn free_capsule<T>(capsule: *mut pyo3::ffi::PyObject) {
    let p = pyo3::ffi::PyCapsule_GetPointer(capsule, pyo3::ffi::PyCapsule_GetName(capsule));
    if !p.is_null() {
        drop(Box::from_raw(p.cast::<T>()));
    }
}

/// A capsule owning `value`. PyO3 leaks the value when the capsule cannot be made, so a failure drops it here, and
/// its `Drop` releases the export.
fn capsule<'py, T>(value: T, make: impl FnOnce(NonNull<c_void>) -> PyResult<Bound<'py, PyCapsule>>) -> PyResult<Bound<'py, PyCapsule>> {
    let p = NonNull::from(Box::leak(Box::new(value))).cast::<c_void>();
    // SAFETY: on failure no capsule took `p`, which is still the box made above.
    make(p).inspect_err(|_| unsafe { drop(Box::from_raw(p.as_ptr().cast::<T>())) })
}

pub fn schema_capsule(py: Python<'_>, s: ArrowSchema) -> PyResult<Bound<'_, PyCapsule>> {
    // SAFETY: `free_capsule` frees the box `capsule` made, with the capsule's own name.
    capsule(s, |p| unsafe { PyCapsule::new_with_pointer_and_destructor(py, p, c"arrow_schema", Some(free_capsule::<ArrowSchema>)) })
}

pub fn array_capsule(py: Python<'_>, a: ArrowArray) -> PyResult<Bound<'_, PyCapsule>> {
    // SAFETY: as for `schema_capsule`.
    capsule(a, |p| unsafe { PyCapsule::new_with_pointer_and_destructor(py, p, c"arrow_array", Some(free_capsule::<ArrowArray>)) })
}

pub fn stream_capsule(py: Python<'_>, s: ArrowArrayStream) -> PyResult<Bound<'_, PyCapsule>> {
    // SAFETY: as for `schema_capsule`.
    capsule(s, |p| unsafe { PyCapsule::new_with_pointer_and_destructor(py, p, c"arrow_array_stream", Some(free_capsule::<ArrowArrayStream>)) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::soa_chunk;

    fn piece() -> Piece {
        let n = 40usize;
        let c = soa_chunk((0..n as u16).collect(), (0..n as u16).map(|v| v * 2).collect(), (0..n).map(|v| (v % 2) as u8).collect(), (0..n as i64).map(|v| v * 3).collect(), (64, 128));
        Piece { data: Arc::new(c), off: 3, len: 30 }
    }

    #[test]
    #[cfg_attr(not(all(target_os = "linux", not(miri))), ignore = "only sealed event storage is shared")]
    fn today_arrow_export_shares_event_storage() {
        let p = piece();
        let Cols::Soa { x, y, p: pol, t } = &p.data.cols else { unreachable!() };
        let bases = [x.as_slice().as_ptr() as usize, y.as_slice().as_ptr() as usize, pol.as_slice().as_ptr() as usize, t.as_slice().as_ptr() as usize];
        let mut a = export(&p);
        assert_eq!((a.length, a.n_children, a.n_buffers, a.null_count), (30, 4, 1, 0));
        for (i, base) in bases.iter().enumerate() {
            let child = unsafe { &**a.children.add(i) };
            assert_eq!((child.length, child.offset, child.n_buffers, child.null_count), (30, 3, 2, 0));
            let data = unsafe { *child.buffers.add(1) } as usize;
            assert_eq!(data, *base, "ARROW_EXPORT_MUST_SHARE_EVENT_STORAGE");
        }
        unsafe { release_array(&mut a) };
        assert!(a.release.is_none());
    }

    #[test]
    #[cfg_attr(not(all(target_os = "linux", not(miri))), ignore = "only sealed event storage is shared")]
    fn today_arrow_release_drops_its_owner() {
        let p = piece();
        let mut a = export(&p);
        assert_eq!(Arc::strong_count(&p.data), 6);
        let mut moved = unsafe { std::ptr::read(*a.children.add(3)) };
        unsafe { (**a.children.add(3)).release = None };
        unsafe { release_array(&mut a) };
        assert_eq!(Arc::strong_count(&p.data), 2, "ARROW_RELEASE_MUST_DROP_ITS_OWNER");
        unsafe { release_array(&mut moved) };
        assert_eq!(Arc::strong_count(&p.data), 1, "a moved child releases its own owner");
    }

    #[test]
    fn today_arrow_failed_capsule_releases_its_export() {
        let p = piece();
        let failed = capsule(export(&p), |_| Err::<Bound<'static, PyCapsule>, _>(pyo3::exceptions::PyMemoryError::new_err("planted")));
        assert!(failed.is_err());
        assert_eq!(Arc::strong_count(&p.data), 1, "ARROW_FAILED_CAPSULE_MUST_RELEASE_ITS_EXPORT");
        let failed = capsule(stream(Box::new(One { piece: Some(p.clone()), ns: false, geometry: (64, 128) })), |_| Err::<Bound<'static, PyCapsule>, _>(pyo3::exceptions::PyMemoryError::new_err("planted")));
        assert!(failed.is_err());
        assert_eq!(Arc::strong_count(&p.data), 1, "a failed stream capsule releases its stream");
        drop(capsule(events_schema(false, (4, 4)), |_| Err::<Bound<'static, PyCapsule>, _>(pyo3::exceptions::PyMemoryError::new_err("planted"))));
    }

    #[test]
    fn today_arrow_schema_names_types_and_unit() {
        let mut s = events_schema(true, (640, 480));
        let field = |i: usize| unsafe { &**s.children.add(i) };
        let text = |p: *const c_char| unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string();
        assert_eq!(text(s.format), "+s");
        let got: Vec<(String, String)> = (0..4).map(|i| (text(field(i).name), text(field(i).format))).collect();
        assert_eq!(got, [("x", "S"), ("y", "S"), ("p", "C"), ("t", "tsn:")].map(|(a, b)| (a.to_string(), b.to_string())), "ARROW_TIME_UNIT_MUST_BE_IN_THE_TYPE");
        let meta = unsafe { std::slice::from_raw_parts(field(3).metadata as *const u8, 4 + 4 + 26 + 4 + 2) };
        assert_eq!(&meta[8..34], b"event_vision_sdk.time_unit");
        assert_eq!(&meta[38..40], b"ns");
        unsafe { release_schema(&mut s) };
        assert!(s.release.is_none());
    }

    #[test]
    fn today_arrow_stream_yields_once_then_ends() {
        let p = piece();
        let mut s = stream(Box::new(One { piece: Some(p.clone()), ns: false, geometry: (64, 128) }));
        let mut a = std::mem::MaybeUninit::<ArrowArray>::uninit();
        unsafe {
            assert_eq!(s.get_next.unwrap()(&mut s, a.as_mut_ptr()), 0);
            let mut first = a.assume_init_read();
            assert_eq!(first.length, 30);
            release_array(&mut first);
            assert_eq!(s.get_next.unwrap()(&mut s, a.as_mut_ptr()), 0);
            assert!(a.assume_init_read().release.is_none(), "a released array ends the stream");
            release_stream(&mut s);
        }
        assert_eq!(Arc::strong_count(&p.data), 1);
    }

    #[test]
    #[cfg_attr(not(all(target_os = "linux", not(miri))), ignore = "only sealed event storage is shared")]
    fn today_arrow_parent_released_before_its_moved_children() {
        let p = piece();
        let mut a = export(&p);
        let mut moved: Vec<ArrowArray> = (0..4)
            .map(|i| unsafe {
                let c = *a.children.add(i);
                let m = std::ptr::read(c);
                (*c).release = None;
                m
            })
            .collect();
        unsafe { release_array(&mut a) };
        assert_eq!(Arc::strong_count(&p.data), 5);
        for m in moved.iter_mut().rev() {
            unsafe { release_array(m) };
        }
        assert_eq!(Arc::strong_count(&p.data), 1);
        let mut s = events_schema(true, (64, 128));
        let mut field = unsafe {
            let c = *s.children.add(3);
            let m = std::ptr::read(c);
            (*c).release = None;
            m
        };
        unsafe { release_schema(&mut s) };
        assert_eq!(unsafe { CStr::from_ptr(field.name) }.to_bytes(), b"t");
        unsafe { release_schema(&mut field) };
    }

    #[test]
    #[cfg_attr(not(all(target_os = "linux", not(miri))), ignore = "only sealed event storage is shared")]
    fn today_arrow_stream_released_mid_way_and_read_past_its_end() {
        let p = piece();
        let mut s = stream(Box::new(One { piece: Some(p.clone()), ns: false, geometry: (64, 128) }));
        unsafe { release_stream(&mut s) };
        assert_eq!(Arc::strong_count(&p.data), 1);
        let mut s = stream(Box::new(One { piece: Some(p.clone()), ns: false, geometry: (64, 128) }));
        let mut a = std::mem::MaybeUninit::<ArrowArray>::uninit();
        unsafe {
            assert_eq!(s.get_next.unwrap()(&mut s, a.as_mut_ptr()), 0);
            let mut first = a.assume_init_read();
            for _ in 0..3 {
                assert_eq!(s.get_next.unwrap()(&mut s, a.as_mut_ptr()), 0);
                assert!(a.assume_init_read().release.is_none());
            }
            assert!(s.get_last_error.unwrap()(&mut s).is_null());
            release_stream(&mut s);
            assert_eq!(Arc::strong_count(&p.data), 6);
            release_array(&mut first);
        }
        assert_eq!(Arc::strong_count(&p.data), 1);
    }

    #[test]
    fn today_arrow_copied_children_outlive_their_released_parent() {
        let p = piece();
        let Cols::Soa { t, .. } = &p.data.cols else { unreachable!() };
        crate::buf::SEAL_REFUSED.set(true);
        let mut a = export(&p);
        crate::buf::SEAL_REFUSED.set(false);
        let mut moved: Vec<ArrowArray> = (0..4)
            .map(|i| unsafe {
                let c = *a.children.add(i);
                let m = std::ptr::read(c);
                (*c).release = None;
                m
            })
            .collect();
        unsafe { release_array(&mut a) };
        assert_eq!(Arc::strong_count(&p.data), 1, "ARROW_COPIED_CHILDREN_MUST_NOT_HOLD_THE_SOURCE");
        let times = unsafe { std::slice::from_raw_parts(*moved[3].buffers.add(1) as *const i64, 30) };
        assert_eq!(times, &t.as_slice()[3..33], "ARROW_COPIED_CHILD_MUST_OUTLIVE_ITS_PARENT");
        for m in moved.iter_mut().rev() {
            unsafe { release_array(m) };
        }
    }

    #[test]
    fn today_arrow_export_copies_storage_it_cannot_seal() {
        let p = piece();
        let Cols::Soa { x, y, p: pol, t } = &p.data.cols else { unreachable!() };
        let bases = [x.as_slice().as_ptr() as usize, y.as_slice().as_ptr() as usize, pol.as_slice().as_ptr() as usize, t.as_slice().as_ptr() as usize];
        crate::buf::SEAL_REFUSED.set(true);
        let mut a = export(&p);
        crate::buf::SEAL_REFUSED.set(false);
        assert_eq!(Arc::strong_count(&p.data), 1, "ARROW_FALLBACK_MUST_NOT_SHARE_EVENT_STORAGE");
        for (i, base) in bases.iter().enumerate() {
            let child = unsafe { &**a.children.add(i) };
            assert_eq!((child.length, child.offset), (30, 0));
            assert_ne!(unsafe { *child.buffers.add(1) } as usize, *base, "ARROW_FALLBACK_CHILDREN_MUST_POINT_AT_THE_COPY");
        }
        let times = unsafe { std::slice::from_raw_parts(*(**a.children.add(3)).buffers.add(1) as *const i64, 30) };
        assert_eq!(times, &t.as_slice()[3..33], "ARROW_FALLBACK_MUST_COPY_THE_EVENTS");
        unsafe { release_array(&mut a) };
    }
}
