#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -x "$ROOT_DIR/.venv/bin/python" ]; then
  echo "Missing repo venv at $ROOT_DIR/.venv" >&2
  echo "Create it first with: python3.12 -m venv .venv && ./.venv/bin/python -m pip install -r requirements.txt" >&2
  exit 1
fi

if [ $# -gt 0 ]; then
  export DFOD_QUERY_IMAGE="$1"
  shift
fi

exec "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/run_baseline.py" "$@"
