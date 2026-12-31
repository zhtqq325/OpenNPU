#!/bin/sh
# POSIX wrapper for the OpenNPU pre-publish gate.
# Usage: publish_gate/prepublish_gate.sh [ROOT] [--strict] [--require-prototypes]
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON=${PYTHON:-python3}

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "error: $PYTHON not found (set PYTHON=... or install Python >= 3.10)" >&2
    exit 2
fi

exec "$PYTHON" -B "$HERE/prepublish_gate.py" "$@"
