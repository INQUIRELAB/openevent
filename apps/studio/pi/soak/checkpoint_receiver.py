#!/usr/bin/env python3
"""Laptop-side receiver for the verdicts a soak controller pushes (stdlib only).

Accepts POST /soak/<run_id> for one declared run id, verifies the body hash,
and writes each verdict file once. A repeat of identical bytes is acknowledged
again (the controller retries); different bytes under a stored name are refused.
"""
import argparse
import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re

NAME = re.compile(r'rerun\.(checkpoint\.\d{5}|DONE)\.json')
LIMIT = 1 << 20


def make_server(host, port, run_id, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            try:
                if self.path != '/soak/' + run_id:
                    return self.reply(404, {'error': 'unknown path'})
                size = int(self.headers.get('Content-Length', ''))
                if not 0 < size <= LIMIT:
                    return self.reply(413, {'error': 'body size'})
                p = json.loads(self.rfile.read(size))
                content = p['content'].encode()
                if (p['run_id'] != run_id or not NAME.fullmatch(p['name']) or p['bytes'] != len(content)
                        or p['sha256'] != hashlib.sha256(content).hexdigest()):
                    return self.reply(400, {'error': 'identity or hash mismatch'})
                target = out / p['name']
                if target.exists():
                    if target.read_bytes() != content:
                        return self.reply(409, {'error': 'different bytes already stored'})
                else:
                    with target.open('xb') as f:
                        f.write(content)
                        f.flush()
                        os.fsync(f.fileno())
                self.reply(200, {k: p[k] for k in ('run_id', 'name', 'sha256', 'bytes')})
            except (KeyError, TypeError, ValueError, UnicodeError):
                self.reply(400, {'error': 'malformed request'})

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    make_server(a.host, a.port, a.run_id, a.out_dir).serve_forever()
