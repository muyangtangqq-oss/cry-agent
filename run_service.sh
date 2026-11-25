#!/bin/zsh
set -euo pipefail
cd "/Users/mubao/cry-agent"
mkdir -p "/Users/mubao/Library/Logs/cry-agent"

if [[ -f "/Users/mubao/.config/cry-agent/env" ]]; then
  set -a
  source "/Users/mubao/.config/cry-agent/env"
  set +a
fi

cleanup() {
  for pid in "${UVICORN_PID:-}" "${TACHYONE_PID:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

"/Users/mubao/cry-agent/.venv/bin/python" "/Users/mubao/cry-agent/tachyone_server.py" "8901" \
  >> "/Users/mubao/Library/Logs/cry-agent/tachyone.log" 2>&1 &
TACHYONE_PID=$!

for _ in {1..30}; do
  if nc -z 127.0.0.1 "8901" 2>/dev/null; then
    break
  fi
  sleep 1
done

"/Users/mubao/cry-agent/.venv/bin/python" -m uvicorn api_server:app \
  --host 0.0.0.0 --port "8000" >> "/Users/mubao/Library/Logs/cry-agent/api.log" 2>&1 &
UVICORN_PID=$!
wait "$UVICORN_PID"
