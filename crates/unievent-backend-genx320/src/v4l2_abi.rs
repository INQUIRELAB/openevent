//! Linux UAPI layouts. Parameterized C word types let the conformance test exercise both data models on one host.

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) union BufferMemory<Ptr: Copy> {
    pub(super) fd: i32,
    _userptr: Ptr,
}

/// `struct v4l2_buffer`: the kernel's timeval uses C longs, and the memory union contains a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Buffer<Long, Ptr: Copy> {
    pub(super) index: u32,
    pub(super) type_: u32,
    pub(super) bytesused: u32,
    pub(super) flags: u32,
    pub(super) field: u32,
    pub(super) tv_sec: Long,
    pub(super) tv_usec: Long,
    pub(super) timecode: [u32; 4],
    pub(super) sequence: u32,
    pub(super) memory: u32,
    pub(super) m: BufferMemory<Ptr>,
    pub(super) length: u32,
    pub(super) reserved2: u32,
    pub(super) request_fd: u32,
}

#[repr(C)]
pub(super) struct V4l2Capability {
    pub(super) driver: [u8; 16],
    pub(super) card: [u8; 32],
    pub(super) bus_info: [u8; 32],
    pub(super) version: u32,
    pub(super) capabilities: u32,
    pub(super) device_caps: u32,
    pub(super) reserved: [u32; 3],
}

#[repr(C)]
pub(super) struct V4l2RequestBuffers {
    pub(super) count: u32,
    pub(super) type_: u32,
    pub(super) memory: u32,
    pub(super) capabilities: u32,
    pub(super) flags: u8,
    pub(super) reserved: [u8; 3],
}

/// `struct v4l2_format`: the 200-byte union includes a pointer, which sets its alignment.
#[repr(C)]
pub(super) struct Format<Ptr> {
    pub(super) type_: u32,
    pub(super) _align: [Ptr; 0],
    pub(super) fmt: [u8; 200],
}

#[repr(C)]
pub(super) struct HeapAlloc {
    pub(super) len: u64,
    pub(super) fd: u32,
    pub(super) fd_flags: u32,
    pub(super) heap_flags: u64,
}

pub(super) type V4l2Buffer = Buffer<libc::c_long, libc::c_ulong>;
pub(super) type V4l2Format = Format<libc::c_ulong>;

/// G_FMT, QBUF, DQBUF: sizes and request numbers always use the same C data model.
pub(super) const fn requests<Long, Ptr: Copy>() -> [libc::c_ulong; 3] {
    [
        libc::_IOWR::<Format<Ptr>>(b'V' as u32, 4) as libc::c_ulong,
        libc::_IOWR::<Buffer<Long, Ptr>>(b'V' as u32, 15) as libc::c_ulong,
        libc::_IOWR::<Buffer<Long, Ptr>>(b'V' as u32, 17) as libc::c_ulong,
    ]
}

const NATIVE: [libc::c_ulong; 3] = requests::<libc::c_long, libc::c_ulong>();
pub(super) const VIDIOC_QUERYCAP: libc::c_ulong = libc::_IOR::<V4l2Capability>(b'V' as u32, 0) as libc::c_ulong;
pub(super) const VIDIOC_G_FMT: libc::c_ulong = NATIVE[0];
pub(super) const VIDIOC_REQBUFS: libc::c_ulong = libc::_IOWR::<V4l2RequestBuffers>(b'V' as u32, 8) as libc::c_ulong;
pub(super) const VIDIOC_QBUF: libc::c_ulong = NATIVE[1];
pub(super) const VIDIOC_DQBUF: libc::c_ulong = NATIVE[2];
pub(super) const VIDIOC_STREAMON: libc::c_ulong = libc::_IOW::<libc::c_int>(b'V' as u32, 18) as libc::c_ulong;
pub(super) const VIDIOC_STREAMOFF: libc::c_ulong = libc::_IOW::<libc::c_int>(b'V' as u32, 19) as libc::c_ulong;
pub(super) const DMA_HEAP_IOCTL_ALLOC: libc::c_ulong = libc::_IOWR::<HeapAlloc>(b'H' as u32, 0) as libc::c_ulong;
pub(super) const DMA_BUF_IOCTL_SYNC: libc::c_ulong = libc::_IOW::<u64>(b'b' as u32, 0) as libc::c_ulong;

const _: () = {
    assert!(core::mem::size_of::<V4l2RequestBuffers>() == 20);
    assert!(core::mem::size_of::<HeapAlloc>() == 24);
    assert!(core::mem::size_of::<V4l2Capability>() == 104);
};

// Linux media-controller legacy enumeration ABI (linux/media.h). The device union is 184 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MediaEntity {
    pub(super) id: u32,
    pub(super) name: [u8; 32],
    pub(super) type_: u32,
    pub(super) revision: u32,
    pub(super) flags: u32,
    pub(super) group_id: u32,
    pub(super) pads: u16,
    pub(super) links: u16,
    pub(super) reserved: [u32; 4],
    pub(super) dev: [u32; 46],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct MediaPad {
    pub(super) entity: u32,
    pub(super) index: u16,
    pub(super) flags: u32,
    pub(super) reserved: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct MediaLink {
    pub(super) source: MediaPad,
    pub(super) sink: MediaPad,
    pub(super) flags: u32,
    pub(super) reserved: [u32; 2],
}

#[repr(C)]
pub(super) struct MediaLinks {
    pub(super) entity: u32,
    pub(super) pads: *mut MediaPad,
    pub(super) links: *mut MediaLink,
    pub(super) reserved: [u32; 4],
}

pub(super) const MEDIA_IOC_ENUM_ENTITIES: libc::c_ulong = libc::_IOWR::<MediaEntity>(b'|' as u32, 1) as libc::c_ulong;
pub(super) const MEDIA_IOC_ENUM_LINKS: libc::c_ulong = libc::_IOWR::<MediaLinks>(b'|' as u32, 2) as libc::c_ulong;
pub(super) const MEDIA_ENT_ID_FLAG_NEXT: u32 = 1 << 31;
pub(super) const MEDIA_ENT_F_CAM_SENSOR: u32 = 0x0002_0001;
pub(super) const MEDIA_LNK_FL_ENABLED: u32 = 1;

const _: () = {
    assert!(core::mem::size_of::<MediaEntity>() == 256);
    assert!(core::mem::size_of::<MediaPad>() == 20);
    assert!(core::mem::size_of::<MediaLink>() == 52);
    assert!(core::mem::offset_of!(MediaEntity, dev) == 72);
    assert!(core::mem::size_of::<MediaLinks>() == if core::mem::size_of::<usize>() == 8 { 40 } else { 28 });
};
