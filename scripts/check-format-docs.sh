#!/bin/sh
set -eu
RUSTDOCFLAGS='-D rustdoc::broken_intra_doc_links -D rustdoc::private_intra_doc_links' cargo doc --no-deps -p unievent-record -p unievent-stream
