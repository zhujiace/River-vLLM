#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
python -B "$d/reduce.py"
python -B "$d/publish.py"
bash "$d/checkpage.sh"
