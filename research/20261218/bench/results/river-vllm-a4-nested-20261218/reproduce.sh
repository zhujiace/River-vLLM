#!/usr/bin/env bash
# Replay one frozen case under a unique sibling path. Do not rerun in place.
set -euo pipefail
orig=$(cd "$(dirname "$0")" && pwd)
cd "$orig/../../.."
name=${1:?choose an accepted case}
src="$orig/$name"
grep -q '^0 ' "$src/status"
sha256sum -c --quiet "$src/source.sha256"
test "$(git -C River-vLLM rev-parse HEAD)" = "$(tail -1 "$src/commits")"
test "$(git -C vllm-0320 rev-parse HEAD)" = "$(head -1 "$src/commits")"
case "$name" in
    scan01) set -- scan.py ;;
    quality-r*) r=${name#quality-}; set -- quality_native.py "${r%-*}" "${r#*-}" 64 ;;
    force2-*) set -- forced.py "${name#force2-}" ;;
    gate01) set -- bench.py ;;
    gate02) set -- bench.py remap ;;
    trace01) set -- replay.py '{"64":{"lib":"remap","code":4414},"128":{"lib":"remap","code":4414}}' ;;
    counters01) set -- ncu.py nested '{"64":[["nested",4414],["remap",4414],["remap",7412]],"128":[["nested",4414],["remap",4414],["remap",7414]]}' ;;
    vllm-*) arg=${name#vllm-}; set -- serve.py "${arg%-*}" "${arg#*-}" ;;
    *) exit 2 ;;
esac
dst=$(mktemp -d "$PWD/bench/results/nested-$name-XXXXXXXX")
cp -r "$src/source/." "$dst/"
script=$1
shift
echo "$dst"
bash "$dst/lean_launch.sh" repeat "$dst/$script" "$@"
