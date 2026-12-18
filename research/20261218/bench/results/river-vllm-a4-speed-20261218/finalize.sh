#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../../.."
sha256sum -c --quiet bench/results/river-v2-intrabatch-20261126/assets.sha256
for item in "$d"/check-*/status "$d"/quality02/status; do grep -q '^0 ' "$item"; done
python -B "$d/stats.py"
python -B "$d/publish.py"
bash "$d/checkpage.sh"
