#!/usr/bin/env bash
# Use the case's own frozen executable and Python code, not later tuning sources.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root/../../.."
name=${1:?pass case name}
src="$root/$name"
test -f "$src/status"
grep -q '^0 ' "$src/status"
sha256sum -c --quiet "$src/source.sha256"
test "$(git -C River-vLLM rev-parse HEAD)" = "$(tail -1 "$src/commits")"
dst=$(mktemp -d "$PWD/bench/results/repeat-$name-XXXXXXXX")
cp -r "$src/source/." "$dst/"
case "$name" in
    pilot02|pilot04|fixed01|dedicated01) set -- bench.py ;;
    counters01) set -- ncu.py gate ;;
    replay01) set -- trajectory.py '{"64":{"joint":6414,"compact":7414},"128":{"joint":6424,"compact":7424}}' ;;
    other02) set -- other.py ;;
    codec-*) set -- bound.py "${name#codec-}" ;;
    full-*) set -- full.py "${name#full-}" ;;
    *) exit 2 ;;
esac
script=$1
shift
echo "$dst"
bash "$dst/lean_launch.sh" repeat "$dst/$script" "$@"
