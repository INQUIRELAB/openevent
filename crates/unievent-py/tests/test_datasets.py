"""Public open(), whole reads, count slices and loud refusals for dataset event lists."""
import struct
import numpy as np
import pytest
import event_vision_sdk as ue


def attempt(path, **options):
    try:
        return ue.open(str(path), **options).read()
    except (ValueError, TypeError, OSError):
        return None


def test_dataset_aedat2(tmp_path):
    p = tmp_path / 'a.aedat'
    p.write_bytes(b'#!AER-DAT2.0\r\n# AEChip: DVS128\r\n' + struct.pack('>IIII', 2 | 3 << 8 | 1, 7, 4 | 4 << 8, 6))
    ev = attempt(p)
    assert ev is not None, 'AEDAT2_OPEN_REQUIRED'
    assert ev['x'].tolist() == [126, 125]
    assert ev['y'].tolist() == [3, 4]
    assert ev['p'].tolist() == [0, 1]
    assert ev['t'].tolist() == [7, 6]
    ev = attempt(p, convention='raw')
    assert ev is not None, 'AEDAT2_RAW_CONVENTION_OPEN_REQUIRED'
    assert ev['x'].tolist() == [1, 2]
    assert ev['y'].tolist() == [3, 4]
    assert ev['p'].tolist() == [1, 0]
    assert ev['t'].tolist() == [7, 6]


def aedat3():
    return (b'#!AER-DAT3.1\r\n#Format: RAW\r\n#Source 1: DVS128\r\n#Start-Time: 2016-01-01 00:00:00 (TZ+0000)\r\n#!END-HEADER\r\n'
            + struct.pack('<HHIIIIII', 1, 1, 8, 4, 2, 2, 2, 2)
            + struct.pack('<IIII', 1 | 2 << 17 | 3 << 2 | 2, 7, 1 | 4 << 17 | 5 << 2, 8))


def test_dataset_aedat3(tmp_path):
    p = tmp_path / 'a.aedat'
    p.write_bytes(aedat3())
    ev = attempt(p)
    assert ev is not None, 'AEDAT3_OPEN_REQUIRED'
    assert ev['x'].tolist() == [2, 4]
    assert ev['t'].tolist() == [(2 << 31) + 7, (2 << 31) + 8]


def test_dataset_atis(tmp_path):
    p = tmp_path / 'a.bin'
    p.write_bytes(bytes([1, 2, 128, 0, 7, 0, 240, 0, 0, 0, 2, 3, 0, 0, 1]))
    ev = attempt(p, format='nmnist')
    assert ev is not None, 'ATIS_OPEN_REQUIRED'
    assert ev['t'].tolist() == [7, 8193]
    assert attempt(p) is None


def test_dataset_numpy_float_ms_is_exact_microseconds_or_refused(tmp_path):
    p = tmp_path / 'ms.npy'
    np.save(p, np.array([[1.0, 2.0, 1.0, 1.023], [3.0, 4.0, 0.0, 2.5]], dtype='<f8'))
    ev = ue.open(str(p), geometry=(8, 8), columns='xypt', time_unit='ms').read()
    assert ev['t'].tolist() == [1023, 2500], 'NUMPY_MS_EXACT'
    assert ev['x'].tolist() == [1, 3] and ev['y'].tolist() == [2, 4]
    bad = tmp_path / 'bad_ms.npy'
    np.save(bad, np.array([[1.0, 2.0, 1.0, 1.023], [3.0, 4.0, 0.0, 1.0234]], dtype='<f8'))
    with pytest.raises(ue.ReadError, match=r'1\.0234 ms cannot be represented losslessly.*first bad event index 1'):
        ue.open(str(bad), geometry=(8, 8), columns='xypt', time_unit='ms').read()
    with pytest.raises(ue.ReadError, match='cannot be represented losslessly'):
        ue.open(str(p), geometry=(8, 8), columns='xypt', time_unit='us').read()


def test_dataset_numpy(tmp_path):
    p = tmp_path / 'events.npy'
    np.save(p, np.array([(2, 3, 7, 1), (4, 5, 6, 0)], dtype=[('x', '>u2'), ('y', 'u1'), ('t', '<i8'), ('p', '?')]))
    ev = attempt(p, geometry=(8, 8))
    assert ev is not None, 'NUMPY_OPEN_REQUIRED'
    assert ev['t'].tolist() == [7, 6]
    plain = tmp_path / 'plain.npy'
    np.save(plain, np.array([[2, 3, 7, 1]], dtype=np.int64))
    assert attempt(plain, geometry=(8, 8)) is None
    assert attempt(plain, geometry=(8, 8), columns='xytp') is not None


def test_dataset_npz(tmp_path):
    p = tmp_path / 'events.npz'
    np.savez_compressed(p, events=np.array([[2, 3, 7, 1]], dtype='>i8'))
    ev = attempt(p, geometry=(8, 8), columns='xytp')
    assert ev is not None, 'NPZ_OPEN_REQUIRED'
    assert ev['x'].tolist() == [2]


def test_dataset_hdf5(tmp_path):
    h5py = pytest.importorskip('h5py')
    p = tmp_path / 'dsec.h5'
    with h5py.File(p, 'w') as f:
        for key, values in dict(x=[2, 4], y=[3, 5], t=[7, 8], p=[1, 0]).items():
            f['events/' + key] = np.array(values, dtype='i8')
        f['t_offset'] = 100
        f['ms_to_idx'] = [0]
    ev = attempt(p)
    assert ev is not None, 'HDF5_LAYOUT_OPEN_REQUIRED'
    assert ev['t'].tolist() == [107, 108]


# ROS2 messages serialized by rosbags 0.11.9 `serialize_cdr`: events (2,3,1 s+nsec[0],1) and (4,5,1 s+nsec[1],0) at 8x8.
ROS2_CDR = {
    (7000, 6000): '00010000000000000000000001000000000000000800000008000000020000000200030001000000581b00000100040005000000010000007017000000',
    (7057, 999_999_058): '00010000000000000000000001000000000000000800000008000000020000000200030001000000911b000001000400050000000100000052c69a3b00',
}


def ros_message(cdr=False, nsec=(7000, 6000)):
    if cdr:
        return bytes.fromhex(ROS2_CDR[nsec])
    b = struct.pack('<IIII', 0, 0, 0, 0)
    b += struct.pack('<III', 8, 8, 2)
    b += struct.pack('<HHIIB', 2, 3, 1, nsec[0], 1)
    b += struct.pack('<HHIIB', 4, 5, 1, nsec[1], 0)
    return b


def test_ros2_fixture_matches_rosbags():
    typesys = pytest.importorskip('rosbags.typesys')
    store = typesys.get_typestore(typesys.Stores.ROS2_HUMBLE)
    store.register(typesys.get_types_from_msg('uint16 x\nuint16 y\nbuiltin_interfaces/Time ts\nbool polarity', 'dvs_msgs/msg/Event'))
    store.register(typesys.get_types_from_msg('std_msgs/Header header\nuint32 height\nuint32 width\ndvs_msgs/Event[] events', 'dvs_msgs/msg/EventArray'))
    T = store.types
    time, event = T['builtin_interfaces/msg/Time'], T['dvs_msgs/msg/Event']
    for nsec, expected in ROS2_CDR.items():
        msg = T['dvs_msgs/msg/EventArray'](header=T['std_msgs/msg/Header'](stamp=time(sec=0, nanosec=0), frame_id=''), height=8, width=8,
                                            events=[event(x=2, y=3, ts=time(sec=1, nanosec=nsec[0]), polarity=True),
                                                    event(x=4, y=5, ts=time(sec=1, nanosec=nsec[1]), polarity=False)])
        assert bytes(store.serialize_cdr(msg, 'dvs_msgs/msg/EventArray')).hex() == expected, 'ROS2_FIXTURE_FROM_ROSBAGS'


def ros_fields(**fields):
    return b''.join(struct.pack('<I', len(k)+1+len(v)) + k.encode()+b'='+v for k, v in fields.items())


def ros_record(fields, data):
    return struct.pack('<I',len(fields))+fields+struct.pack('<I',len(data))+data


def write_rosbag(p, message):
    conn = ros_record(ros_fields(op=b'\x07', conn=struct.pack('<I',1), topic=b'/events'),
                      ros_fields(type=b'dvs_msgs/EventArray', md5sum=b'abc', message_definition=b'Header header\nuint32 height\nuint32 width\nEvent[] events'))
    msg = ros_record(ros_fields(op=b'\x02', conn=struct.pack('<I',1), time=b'\0'*8),message)
    header = ros_record(ros_fields(op=b'\x03', index_pos=b'\0'*8, conn_count=struct.pack('<I',1), chunk_count=struct.pack('<I',1)),b'')
    body = conn+msg
    p.write_bytes(b'#ROSBAG V2.0\n'+header+ros_record(ros_fields(op=b'\x05', compression=b'none', size=struct.pack('<I',len(body))),body))


def test_dataset_rosbag(tmp_path):
    p = tmp_path / 'events.bag'
    write_rosbag(p, ros_message())
    ev = attempt(p)
    assert ev is not None, 'ROSBAG_OPEN_REQUIRED'
    assert ev['t'].tolist() == [1000007, 1000006]


def mcap_record(op, data):
    return bytes([op])+struct.pack('<Q',len(data))+data


def mcap_string(v):
    return struct.pack('<I',len(v))+v


def write_mcap(p, message):
    magic = b'\x89MCAP0\r\n'
    schema = struct.pack('<H',1)+mcap_string(b'dvs_msgs/msg/EventArray')+mcap_string(b'ros2msg')+mcap_string(b'std_msgs/Header header\nuint32 height\nuint32 width\nEvent[] events')
    channel = struct.pack('<HH',1,1)+mcap_string(b'/events')+mcap_string(b'cdr')+struct.pack('<I',0)
    msg = struct.pack('<HIQQ',1,0,1,1)+message
    p.write_bytes(magic+mcap_record(1,mcap_string(b'ros2')+mcap_string(b'spec'))+mcap_record(3,schema)+mcap_record(4,channel)+mcap_record(5,msg)+mcap_record(15,b'\0'*4)+mcap_record(2,b'\0'*20)+magic)


def test_dataset_ros_mcap(tmp_path):
    p = tmp_path / 'events.mcap'
    write_mcap(p, ros_message(True))
    ev = attempt(p)
    assert ev is not None, 'ROS_MCAP_OPEN_REQUIRED'
    assert ev['t'].tolist() == [1000007,1000006]


def write_db3(p, message):
    import sqlite3
    with sqlite3.connect(p) as db:
        db.execute('CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT,type TEXT,serialization_format TEXT)')
        db.execute('CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER,timestamp INTEGER,data BLOB)')
        db.execute('INSERT INTO topics VALUES(1,?,?,?)',('/events','dvs_msgs/msg/EventArray','cdr'))
        db.execute('INSERT INTO messages VALUES(1,1,0,?)',(message,))


def test_dataset_ros_db3(tmp_path):
    p = tmp_path / 'events.db3'
    write_db3(p, ros_message(True))
    ev = attempt(p)
    assert ev is not None, 'ROS_DB3_OPEN_REQUIRED'
    assert ev['x'].tolist() == [2,4]


# Shaped like UZH slider_close.bag and MVSEC: every event carries a sub-microsecond remainder (57 ns, 58 ns).
@pytest.mark.parametrize('suffix,write,cdr', [('bag',write_rosbag,False),('mcap',write_mcap,True),('db3',write_db3,True)])
def test_dataset_ros_nanoseconds(tmp_path, suffix, write, cdr):
    p = tmp_path / f'events.{suffix}'
    write(p, ros_message(cdr, nsec=(7057, 999_999_058)))
    with pytest.raises(ue.ReadError, match='sub-microsecond'):
        ue.open(str(p)).read()
    r = ue.open(str(p), timestamp_unit='ns')
    assert r.header['dataset.time_unit'] == 'ns', 'ROS_NS_UNIT_RECORDED'
    ev = r.read()
    assert ev['t'].tolist() == [1_000_007_057, 1_999_999_058], 'ROS_NS_EXACT'
    assert ev['x'].tolist() == [2,4] and ev['y'].tolist() == [3,5] and ev['p'].tolist() == [1,0]


# A nanosecond recording keeps its unit: microsecond arguments scale, microsecond consumers refuse.
def test_dataset_ns_unit_reaches_windows_and_refusals(tmp_path):
    p = tmp_path / 'events.bag'
    write_rosbag(p, ros_message(False, nsec=(7057, 999_999_058)))
    r = ue.open(str(p), timestamp_unit='ns')
    ev = r.read()
    assert r.time_unit == 'ns' and ev.time_unit == 'ns' and ev[:1].time_unit == 'ns', 'NS_UNIT_ON_EVENTS'
    # 1 s windows hold both events (1.000007057 s, 1.999999058 s); read as nanoseconds they would be 1 ms windows.
    windows = [(len(w), w.time_unit) for w in r.stream(delta_t=1_000_000, layout='soa')]
    assert windows == [(2, 'ns')], 'NS_STREAM_WINDOWS'
    aos = next(iter(r.stream(n_events=1)))
    assert getattr(aos, 'time_unit', None) == 'ns', 'NS_AOS_STREAM_KEEPS_UNIT'
    def refusal(call):
        try:
            call()
        except ValueError as error:
            return str(error)
    assert 'nanoseconds' in (refusal(lambda: ue.Filter(8, 8).apply(ev)) or ''), 'NS_FILTER_REFUSED'
    assert 'nanoseconds' in (refusal(lambda: ue.write_raw(str(tmp_path / 'out.raw'), ev)) or ''), 'NS_WRITE_REFUSED'
    assert 'nanoseconds' in (refusal(lambda: ue.archive.write(str(tmp_path / 'out.mcap'), ev)) or ''), 'NS_ARCHIVE_REFUSED'
    assert 'nanoseconds' in (refusal(lambda: ue.represent(ev, 'time_surface')) or ''), 'NS_TIME_SURFACE_REFUSED'
    assert ue.Events.from_records(ev.records, ev.geometry, 'ns').time_unit == 'ns'


def test_dataset_ns_unit_scales_torch_windows(tmp_path):
    pytest.importorskip('torch', exc_type=ImportError)
    torch_module = pytest.importorskip('event_vision_sdk.torch', exc_type=ImportError)
    p = tmp_path / 'events.bag'
    write_rosbag(p, ros_message(False, nsec=(7057, 999_999_058)))
    # The streaming dataset stitches one-event reads, so the window is joined from two parts.
    dataset = torch_module.IterableEventDataset(str(p), window_us=1_000_000, read_events=1, transform=lambda events: events.time_unit,
                                        open_kwargs={'timestamp_unit': 'ns'})
    samples = [(s['event_count'], s['window_unit'], s['window_start'], s['data']) for s in dataset]
    assert samples == [(2, 'ns', 1_000_000_000, 'ns')], 'NS_TORCH_WINDOWS'


def test_dataset_nanoseconds_ros_only(tmp_path):
    p = tmp_path / 'events.npy'
    np.save(p, np.zeros(1,dtype=[('x','u2'),('y','u2'),('t','i8'),('p','u1')]))
    with pytest.raises(ue.ReadError, match='only to ROS'):
        ue.open(str(p), geometry=(8,8), timestamp_unit='ns')
    with pytest.raises(ue.ReadError, match='timestamp_unit'):
        ue.open(str(p), geometry=(8,8), timestamp_unit='ms')
    assert ue.open(str(p), geometry=(8,8)).header['dataset.time_unit'] == 'us'


@pytest.mark.parametrize('layout', ['mvsec', 'm3ed', 'columns', 'compound'])
def test_dataset_hdf5_layouts(tmp_path, layout):
    import h5py
    p = tmp_path / (layout + '.h5')
    options = {}
    with h5py.File(p, 'w') as f:
        if layout == 'mvsec':
            f['davis/left/events'] = np.array([[2,3,1.0,1],[4,5,2.0,0]],dtype='>f8')
        elif layout == 'm3ed':
            for key, values in dict(x=[2,4],y=[3,5],t=[1,2],p=[1,0]).items():
                f['prophesee/left/'+key] = np.array(values,dtype='>i8')
            f['prophesee/left/calib/resolution'] = [1280,720]
        elif layout == 'columns':
            for key, values in dict(x=[2,4],y=[3,5],t=[1,2],p=[1,0]).items():
                f['events/'+key] = np.array(values,dtype='<i8')
            f['width'] = 304
            f['height'] = 240
        else:
            f['events'] = np.array([(2,3,1,1),(4,5,2,0)],dtype=[('x','u2'),('y','u2'),('t','i8'),('p','u1')])
            options['geometry'] = (304,240)
    ev = ue.open(str(p),**options).read()
    assert ev['x'].tolist() == [2,4]
    assert ev['t'].tolist() == ([1000000,2000000] if layout=='mvsec' else [1,2])


def test_dataset_hdf5_open_is_metadata_only(tmp_path):
    h5py = pytest.importorskip('h5py')
    p = tmp_path / 'bad.h5'
    with h5py.File(p, 'w') as f:
        for key, values in dict(x=[2, 400], y=[3, 5], t=[7, 8], p=[1, 0]).items():
            f['events/' + key] = np.array(values, dtype='<i8')
        f['width'] = 304
        f['height'] = 240
    r = ue.open(str(p), strict_geometry=True)
    assert r.geometry == (304, 240), 'HDF5_OPEN_WITHOUT_DECODE'
    with pytest.raises(ue.ReadError, match='record 1: coordinate'):
        r.read(layout='soa')


def _out_of_frame(ev):
    return [(r.events.lo, r.events.hi) for r in ev.ledger.records if (r.stage, r.cause) == ('Decode', 'OutOfGeometry')]


def test_an_event_outside_the_frame_is_dropped_and_declared_on_the_ledger(tmp_path):
    h5py = pytest.importorskip('h5py')
    p = tmp_path / 'moorea_test_td.h5'
    n = 50_000
    x = np.arange(n, dtype=np.int32) % 1280
    x[30_001] = 1285
    with h5py.File(p, 'w') as f:
        for key, values in dict(x=x, y=np.full(n, 195, np.int32), p=np.where(np.arange(n) % 2, 1, -1).astype(np.int32), t=np.arange(n, dtype=np.uint32)).items():
            f.create_dataset('events/' + key, data=values, chunks=(4096,), compression='gzip')
    keep = np.delete(np.arange(n), 30_001)
    whole = ue.open(str(p), geometry=(1280, 720)).read(layout='soa')
    assert whole.t.tolist() == keep.tolist() and whole.x.max() == 1279
    assert _out_of_frame(whole) == [(1, 1)]
    r = ue.open(str(p), geometry=(1280, 720))
    t = np.concatenate([np.asarray(c.t) for c in r.stream(layout='soa', coalesce=True)])
    assert t.tolist() == keep.tolist()
    assert _out_of_frame(r.read(layout='soa')) == [(1, 1)]
    with pytest.raises(ue.ReadError, match=r'record 30001: coordinate \(1285,195\) outside 1280x720'):
        ue.open(str(p), geometry=(1280, 720), strict_geometry=True).read(layout='soa')
    with pytest.raises(ue.ReadError, match=r'coordinate \(1285,195\) outside 1280x720'):
        list(ue.open(str(p), geometry=(1280, 720), strict_geometry=True).stream(layout='soa', coalesce=True))


def test_dataset_open_decode_is_reused(tmp_path):
    p = tmp_path / 'events.npy'
    np.save(p, np.array([(2, 3, 7, 1), (4, 5, 6, 0)], dtype=[('x', 'u2'), ('y', 'u2'), ('t', 'i8'), ('p', 'u1')]))
    r = ue.open(str(p), geometry=(8, 8))
    first, again = r.read(layout='soa'), r.read(layout='soa')
    assert first['t'].tolist() == again['t'].tolist() == [7, 6]
    assert first.ledger is not None


def test_dataset_hdf5_unknown(tmp_path):
    import h5py
    p=tmp_path/'unknown.h5'
    with h5py.File(p,'w') as f:
        f['event_representations_v2/data'] = np.zeros((2,4,8,8),dtype='u1')
    with pytest.raises(ue.ReadError,match='event_representations_v2/data'):
        ue.open(str(p))


def test_dataset_stream(tmp_path):
    p=tmp_path/'events.npy'
    a=np.zeros(65539,dtype=[('x','u2'),('y','u2'),('t','i8'),('p','u1')])
    a['t']=np.arange(len(a));a['t'][65536]=1
    np.save(p,a)
    r=ue.open(str(p),geometry=(8,8))
    whole=r.read()
    chunks=list(r.stream(n_events=10000))
    assert sum(len(c) for c in chunks)==len(a)
    assert np.array_equal(np.concatenate([c['t'] for c in chunks]),whole['t'])


@pytest.mark.parametrize('format,make', [('aedat3',aedat3),('rosbag',None),('npy',None)])
def test_dataset_truncation(tmp_path,format,make):
    p=tmp_path/'damaged'
    if make:
        p.write_bytes(make()[:-1])
    elif format=='npy':
        import io
        f=io.BytesIO();np.save(f,np.zeros(1,dtype=[('x','u2'),('y','u2'),('t','i8'),('p','u1')]))
        p.write_bytes(f.getvalue()[:-1])
    else:
        p.write_bytes(b'#ROSBAG V2.0\n'+struct.pack('<I',12)+b'op=')
    assert attempt(p,format=format,geometry=(128,128)) is None


@pytest.mark.parametrize('compression', ['none','bz2'])
def test_rosbag_compression(tmp_path,compression):
    import bz2
    import ctypes
    if compression=='bz2':
        found=False
        for name in ('libbz2.so.1.0','libbz2.dylib','libbz2.dll','bzip2.dll'):
            try:
                ctypes.CDLL(name)
                found=True
                break
            except OSError:
                pass
        if not found:
            pytest.skip('ROS1 bz2 chunks need libbz2 (libbz2.so.1.0, libbz2.dylib, libbz2.dll or bzip2.dll), which this system does not have')
    p=tmp_path/'chunk.bag'
    conn=ros_record(ros_fields(op=b'\x07',conn=struct.pack('<I',1),topic=b'/events'),ros_fields(type=b'dvs_msgs/EventArray'))
    msg=ros_record(ros_fields(op=b'\x02',conn=struct.pack('<I',1),time=b'\0'*8),ros_message())
    body=conn+msg
    compressed=bz2.compress(body) if compression=='bz2' else body
    header=ros_record(ros_fields(op=b'\x03'),b'')
    p.write_bytes(b'#ROSBAG V2.0\n'+header+ros_record(ros_fields(op=b'\x05',compression=compression.encode(),size=struct.pack('<I',len(body))),compressed))
    ev=ue.open(str(p)).read()
    assert ev['t'].tolist()==[1000007,1000006]


def test_an_nx4_hdf5_array_reads_in_the_column_order_the_caller_names(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "subj_1_vid_1.h5"
    with h5py.File(p, "w") as f:
        f["events"] = np.array([[21052, 91, 65, 1], [31578, 239, 179, 0]], dtype=np.uint32)
    with pytest.raises(Exception, match="needs columns"):
        ue.read(p, geometry=(240, 180))
    a = np.asarray(ue.read(p, geometry=(240, 180), columns="txyp"))
    assert [tuple(int(e[k]) for k in "txyp") for e in a] == [(21052, 91, 65, 1), (31578, 239, 179, 0)]
    with pytest.raises(Exception, match="outside|geometry|bounds"):
        ue.read(p, geometry=(240, 180), columns="xytp", strict_geometry=True)
    assert len(ue.read(p, geometry=(240, 180), columns="xytp")) == 0


def _caer(etype, number, valid, overflow, body):
    size = 8 if etype == 1 else 36
    return np.frombuffer(struct.pack("<hhiiiiii", etype, 1, size, 4, overflow, number, number, valid), np.uint8), np.frombuffer(body, np.uint8)


def test_ddd17_packets_decode_with_overflow_and_declare_invalid_events(tmp_path):
    h5py = pytest.importorskip("h5py")
    word = lambda x, y, p, valid: (x << 17) | (y << 2) | (p << 1) | valid
    pol = struct.pack("<IiIiIi", word(345, 259, 1, 1), 5, word(7, 3, 0, 0), 6, word(0, 0, 0, 1), 2**31 - 1)
    rows = [(b"1500314184000000", *_caer(1, 3, 2, 2, pol)), (b"1500314184000001", *_caer(3, 1, 1, 0, bytes(36))), (b"", np.zeros(0, np.uint8), np.zeros(0, np.uint8))]
    p = tmp_path / "rec.hdf5"
    with h5py.File(p, "w") as f:
        d = f.create_dataset("dvs/data", (3, 3), dtype=h5py.vlen_dtype(np.uint8))
        for i, (s, h, b) in enumerate(rows):
            d[i] = [np.frombuffer(s, np.uint8), h, b]
        f["dvs/timestamp"] = np.array([1500314184000000, 1500314184000001, 0], np.int64)
    ev = ue.open(str(p)).read(layout="soa")
    assert ev.x.tolist() == [345, 0] and ev.y.tolist() == [259, 0] and ev.p.tolist() == [1, 0]
    assert ev.t.tolist() == [(2 << 31) | 5, (2 << 31) | (2**31 - 1)]
    a = {name: n for _, name, n in ev.ledger.anomalies}
    assert (a["ddd17_invalid_events"], a["ddd17_other_packets"], a["ddd17_zero_time_rows"], a.get("ddd17_valid_count_mismatches", 0)) == (1, 1, 1, 0)
    assert [r.events.lo for r in ev.ledger.records if (r.stage, r.cause) == ("Decode", "IntentionalFilter")] == [1]
