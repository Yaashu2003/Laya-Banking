#!/usr/bin/env bash
# Usage: ./run.sh starts API and dashboard, trying Laya before fallback.
# Set DS_ADAPTER=mock for offline mode or DS_ADAPTER=laya to require live weights.
set -e
cd "$(dirname "$0")"
export DS_ADAPTER="${DS_ADAPTER:-auto}"
[ -f data/decisions_cache.json ] || python3 scripts/precompute.py
python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 &
API=$!; trap "kill $API" EXIT
sleep 3
python3 - <<'PY'
import requests
r = requests.post("http://127.0.0.1:8000/warmup", timeout=600)
r.raise_for_status()
status = r.json()
print("Decision model:", status.get("adapter"), status.get("status"))
if status.get("reason"):
    print(status["reason"])
PY
python3 -m streamlit run ui/Home.py --server.address 127.0.0.1 --server.port 8501
