#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$project_dir/.env" ]]; then
  set -a
  source "$project_dir/.env"
  set +a
fi

backend_pid=""
frontend_pid=""
python_bin="${VENUS_PYTHON:-python}"

stop_children() {
  local exit_code=$?
  trap - EXIT INT TERM
  if [[ -n "$frontend_pid" ]] && kill -0 "$frontend_pid" 2>/dev/null; then
    kill "$frontend_pid" 2>/dev/null || true
  fi
  if [[ -n "$backend_pid" ]] && kill -0 "$backend_pid" 2>/dev/null; then
    kill "$backend_pid" 2>/dev/null || true
  fi
  wait "${frontend_pid:-}" 2>/dev/null || true
  wait "${backend_pid:-}" 2>/dev/null || true
  exit "$exit_code"
}

trap stop_children EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "Python was not found in PATH." >&2
  exit 1
fi
if ! command -v npm >/dev/null 2>&1; then
  echo "npm was not found in PATH." >&2
  exit 1
fi
if ! node -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 22 || (major === 22 && minor >= 12) ? 0 : 1)'; then
  echo "VenusSketch requires Node.js 22.12 or later." >&2
  exit 1
fi

if [[ ! -f "$project_dir/web/node_modules/vite/bin/vite.js" ]]; then
  echo "Installing frontend dependencies..."
  (cd "$project_dir/web" && npm ci)
fi

cd "$project_dir"
export VENUS_API_PORT="${VENUS_API_PORT:-8001}"
export VITE_API_ROOT="${VITE_API_ROOT:-http://127.0.0.1:$VENUS_API_PORT}"
echo "Starting VenusSketch API at http://127.0.0.1:$VENUS_API_PORT"
"$python_bin" -m service &
backend_pid=$!

echo "Starting VenusSketch UI at http://127.0.0.1:5174"
(cd "$project_dir/web" && exec node node_modules/vite/bin/vite.js --host 127.0.0.1) &
frontend_pid=$!

wait -n "$backend_pid" "$frontend_pid"
