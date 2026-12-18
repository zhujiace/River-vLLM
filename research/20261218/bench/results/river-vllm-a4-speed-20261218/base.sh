set -eu
d=$(dirname "$0")
for b in 64 128 1; do
    for mode in bf16 hetero; do
        if [[ $b = 1 && $mode = hetero ]]; then mode=latched; fi
        bash "$d/launch.sh" "$mode-$b-r1" "$d/speed.py" "$mode" "$b" 80 3
    done
done
