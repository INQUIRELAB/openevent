"""Talks to a running Studio over HTTP and the WebSocket, with the standard library only.

usage: python3 studio_api.py [HOST:PORT]   (default 127.0.0.1:8070)
"""
import base64
import json
import os
import socket
import struct
import sys
import urllib.error
import urllib.request

ADDR = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:8070"
BASE = "http://" + ADDR


def http(method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


# ---- HTTP ----
status, body = http("GET", "/healthz")
print("GET /healthz ->", status, body.decode())

status, body = http("GET", "/api/v1/state")
st = json.loads(body)
print("GET /api/v1/state ->", status, {k: st[k] for k in ("t", "proto", "server", "live")},
      "source:", st["source"]["kind"], st["source"]["state"], "transport:", st["transport"]["mode"])

for cmd in ({"op": "render.set", "args": {"mode": "count", "window_us": 20000}},
            {"op": "render.set", "args": {"window_us": 5}},
            {"op": "noise.learn"},
            {"op": "no.such"}):
    status, body = http("POST", "/api/v1/cmd", cmd)
    r = json.loads(body)
    shown = {"mode": r["result"]["mode"], "window_us": r["result"]["window_us"]} if r["ok"] else r["error"]
    print("POST /api/v1/cmd", cmd["op"], "->", status, "ok" if r["ok"] else "error", shown)

# ---- WebSocket ----
host, port = ADDR.rsplit(":", 1)
sock = socket.create_connection((host, int(port)), timeout=10)
key = base64.b64encode(os.urandom(16)).decode()
sock.sendall(("GET /ws/v1 HTTP/1.1\r\nHost: %s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
              "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n" % (ADDR, key)).encode())
head = b""
while not head.endswith(b"\r\n\r\n"):
    head += sock.recv(1)
print("upgrade ->", head.split(b"\r\n")[0].decode())


def read_exact(n):
    b = b""
    while len(b) < n:
        c = sock.recv(n - len(b))
        if not c:
            raise ConnectionError("closed")
        b += c
    return b


def recv():
    """One message: (opcode, payload). The server never masks and does not fragment."""
    b0, b1 = read_exact(2)
    n = b1 & 127
    if n == 126:
        n = struct.unpack(">H", read_exact(2))[0]
    elif n == 127:
        n = struct.unpack(">Q", read_exact(8))[0]
    return b0 & 15, read_exact(n)


def send(obj):
    data, mask = json.dumps(obj).encode(), os.urandom(4)
    hdr = bytes([0x81]) + (bytes([0x80 | len(data)]) if len(data) < 126 else bytes([0x80 | 126]) + struct.pack(">H", len(data)))
    sock.sendall(hdr + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(data)))


op, p = recv()
hello = json.loads(p)
print("first message:", hello["t"], "proto", hello["proto"], "live", hello["live"], "render.mode", hello["render"]["mode"])

send({"t": "caps", "deflate": False})
send({"t": "ping", "id": 7, "c_us": 123})
send({"t": "cmd", "id": 8, "op": "render.set", "args": {"mode": "polarity"}})
send({"t": "cmd", "id": 9, "op": "sensor.set", "args": {"stc": "trail"}})

want, frames = {7, 8, 9}, 0
while want or frames == 0:
    op, p = recv()
    if op == 2:
        kind, view, mode, enc, seq, t, arr, sent, w, h, flags, gen, pool, tile = struct.unpack("<BBBBIqQQHHBBBB", p[:40])
        if frames == 0:
            print("binary frame: kind", kind, "view", view, "mode", mode, "enc", enc, "size", w, "x", h,
                  "plane bytes", len(p) - 40, "flags", flags, "seq", seq > 0)
            send({"t": "ack", "seq": seq})
        frames += 1
        continue
    m = json.loads(p)
    if m["t"] == "pong" and m["id"] in want:
        print("pong:", {k: m[k] for k in ("id", "c_us")}, "s_mono_us present:", "s_mono_us" in m)
        want.discard(m["id"])
    elif m["t"] == "reply" and m["id"] in want:
        print("reply", m["id"], "ok" if m["ok"] else "error", m["result"]["mode"] if m["ok"] else m["error"])
        want.discard(m["id"])
sock.close()
