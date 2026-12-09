#!/bin/bash
# Canonical live supervisor. Camera ownership, then timing ownership; no startup grace.
set -eu
exec python3 "$(dirname -- "${BASH_SOURCE[0]}")/studio_yield.py" "$@"
