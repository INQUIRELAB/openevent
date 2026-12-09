from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rosbags")

import event_vision_sdk as ue

N = 60000
PACKET = 5000
EPOCH_US = 1_700_000_000_000_000
ROS2_EVENT = "uint16 x\nuint16 y\nbuiltin_interfaces/Time ts\nbool polarity\n"
ROS2_ARRAY = "std_msgs/Header header\nuint32 height\nuint32 width\ndvs_msgs/Event[] events\n"
ROS1_EVENT = "uint16 x\nuint16 y\ntime ts\nbool polarity\n"
ROS1_ARRAY = "Header header\nuint32 height\nuint32 width\nEvent[] events\n"


@pytest.fixture(scope="module")
def events(ref_dir):
    ev = ue.read(str(ref_dir / "data" / "sparklers.raw"), layout="soa")
    return ue.Events.from_arrays(np.asarray(ev.x)[:N], np.asarray(ev.y)[:N], np.asarray(ev.p)[:N],
                                 np.asarray(ev.t)[:N] + EPOCH_US, ev.geometry, "us")


def _expected(events):
    return (np.asarray(events.x).astype(np.int64), np.asarray(events.y).astype(np.int64),
            np.asarray(events.p).astype(np.int64), np.asarray(events.t).astype(np.int64) * 1000)


def _assert_columns(got, events):
    for name, a, b in zip("xypt", got, _expected(events)):
        assert np.array_equal(a, b), name


def _columns(messages):
    x, y, p, t = [], [], [], []
    for m in messages:
        for e in m.events:
            x.append(e.x)
            y.append(e.y)
            p.append(int(e.polarity))
            t.append(e.ts.sec * 1_000_000_000 + e.ts.nanosec)
    return tuple(np.array(c, np.int64) for c in (x, y, p, t))


def _anyreader(path):
    from rosbags.highlevel import AnyReader
    with AnyReader([Path(path)]) as reader:
        conns = [c for c in reader.connections if c.msgtype.split("/")[-1] == "EventArray"]
        assert len(conns) == 1
        messages = [reader.deserialize(raw, c.msgtype) for c, _, raw in reader.messages(connections=conns)]
    assert {(m.width, m.height) for m in messages} == {(640, 480)}
    return _columns(messages)


def _sdk_read(path, events):
    back = ue.read(str(path), layout="soa")
    assert back.geometry == events.geometry
    assert len(back) == len(events)
    for f in "xyp":
        assert np.array_equal(np.asarray(getattr(back, f)), np.asarray(getattr(events, f))), f
    scale = 1 if back.time_unit == "us" else 1000
    assert np.array_equal(np.asarray(back.t) // scale, np.asarray(events.t))


def test_sdk_ros2_mcap_read_by_rosbags(events, tmp_path):
    path = tmp_path / "events.mcap"
    ue.write(str(path), events, format="ros2")
    _assert_columns(_anyreader(path), events)


def test_sdk_ros2_mcap_read_by_mcap_ros2(events, tmp_path):
    pytest.importorskip("mcap_ros2")
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    path = tmp_path / "events.mcap"
    ue.write(str(path), events, format="ros2")
    with open(path, "rb") as f:
        decoded = list(make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages())
    assert {(s.name, s.encoding, c.message_encoding) for s, c, _, _ in decoded} == {("dvs_msgs/msg/EventArray", "ros2msg", "cdr")}
    _assert_columns(_columns(m for _, _, _, m in decoded), events)


def test_sdk_ros1_bag_read_by_rosbags(events, tmp_path):
    path = tmp_path / "events.bag"
    ue.write(str(path), events, format="rosbag")
    _assert_columns(_anyreader(path), events)


def _packets(events, typestore):
    Event = typestore.types["dvs_msgs/msg/Event"]
    Array = typestore.types["dvs_msgs/msg/EventArray"]
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]
    x, y, p, t = _expected(events)
    for start in range(0, len(t), PACKET):
        stop = min(start + PACKET, len(t))
        evs = [Event(x=int(x[i]), y=int(y[i]), ts=Time(sec=int(t[i] // 10**9), nanosec=int(t[i] % 10**9)), polarity=bool(p[i]))
               for i in range(start, stop)]
        stamp = int(t[stop - 1])
        seq = {"seq": start // PACKET} if "seq" in Header.__dataclass_fields__ else {}
        header = Header(**seq, stamp=Time(sec=stamp // 10**9, nanosec=stamp % 10**9), frame_id="camera")
        yield stamp, Array(header=header, height=480, width=640, events=evs)


def test_rosbags_ros2_mcap_read_by_sdk(events, tmp_path):
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    store = get_typestore(Stores.ROS2_HUMBLE)
    store.register({**get_types_from_msg(ROS2_EVENT, "dvs_msgs/msg/Event"), **get_types_from_msg(ROS2_ARRAY, "dvs_msgs/msg/EventArray")})
    bag = tmp_path / "ros2_bag"
    with Writer(bag, version=8, storage_plugin=StoragePlugin.MCAP) as writer:
        conn = writer.add_connection("/dvs/events", "dvs_msgs/msg/EventArray", typestore=store)
        for stamp, msg in _packets(events, store):
            writer.write(conn, stamp, store.serialize_cdr(msg, "dvs_msgs/msg/EventArray"))
    files = list(bag.glob("*.mcap"))
    assert len(files) == 1
    _sdk_read(files[0], events)


def test_rosbags_ros1_bag_read_by_sdk(events, tmp_path):
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC)
    store.register({**get_types_from_msg(ROS1_EVENT, "dvs_msgs/msg/Event"), **get_types_from_msg(ROS1_ARRAY, "dvs_msgs/msg/EventArray")})
    path = tmp_path / "events.bag"
    with Writer(path) as writer:
        conn = writer.add_connection("/dvs/events", "dvs_msgs/msg/EventArray", typestore=store)
        for stamp, msg in _packets(events, store):
            writer.write(conn, stamp, store.serialize_ros1(msg, "dvs_msgs/msg/EventArray"))
    _sdk_read(path, events)


def test_ros1_round_trip_through_rosbags(events, tmp_path):
    from rosbags.rosbag1 import Reader, Writer
    src = tmp_path / "sdk.bag"
    dst = tmp_path / "copy.bag"
    ue.write(str(src), events, format="rosbag")
    with Reader(src) as reader, Writer(dst) as writer:
        conns = {c.id: writer.add_connection(c.topic, c.msgtype, msgdef=c.msgdef.data, md5sum=c.digest) for c in reader.connections}
        for c, stamp, raw in reader.messages():
            writer.write(conns[c.id], stamp, raw)
    _sdk_read(dst, events)


def test_rosbags_nanoseconds_kept_exactly(tmp_path):
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC)
    store.register({**get_types_from_msg(ROS1_EVENT, "dvs_msgs/msg/Event"), **get_types_from_msg(ROS1_ARRAY, "dvs_msgs/msg/EventArray")})
    Event, Time = store.types["dvs_msgs/msg/Event"], store.types["builtin_interfaces/msg/Time"]
    stamps = [100 * 10**9 + 1500, 100 * 10**9 + 2999, 101 * 10**9 + 7]
    evs = [Event(x=i, y=2 * i, ts=Time(sec=s // 10**9, nanosec=s % 10**9), polarity=bool(i % 2)) for i, s in enumerate(stamps)]
    msg = store.types["dvs_msgs/msg/EventArray"](header=store.types["std_msgs/msg/Header"](seq=0, stamp=Time(sec=100, nanosec=0), frame_id=""),
                                                 height=480, width=640, events=evs)
    path = tmp_path / "ns.bag"
    with Writer(path) as writer:
        conn = writer.add_connection("/dvs/events", "dvs_msgs/msg/EventArray", typestore=store)
        writer.write(conn, stamps[-1], store.serialize_ros1(msg, "dvs_msgs/msg/EventArray"))
    with pytest.raises(Exception, match="sub-microsecond"):
        ue.read(str(path), layout="soa")
    back = ue.read(str(path), layout="soa", timestamp_unit="ns")
    assert back.time_unit == "ns"
    assert np.asarray(back.t).tolist() == stamps
    assert np.asarray(back.x).tolist() == [0, 1, 2] and np.asarray(back.p).tolist() == [0, 1, 0]
