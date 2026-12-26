#!/usr/bin/env bash
# The optional AVX2 kernels against the safe ones, with the real model. Linux only.
# Usage: tools/simd/bench.sh MODEL.gguf
set -euo pipefail
model=$1
bin=target/release/examples/lean_head
prompts=tools/lean_head/prompts.tsv
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
report=simd_report.md
fail=0
run() { # name, args...
  local name=$1
  shift
  "$bin" "$model" "$prompts" --tokens "$tmp/$name" "$@" 2> "$tmp/err" | tee -a "$report"
}
same() { # reference, candidate
  cmp -s "$tmp/$1" "$tmp/$2" || { echo "tokens differ: $2" | tee -a "$report"; fail=1; }
}
table() {
  {
    echo
    echo "## $1"
    echo
    echo '| tables | kernel | draft | weights + index MiB | anonymous RSS MiB | peak RSS MiB | prefill ms/token | layers ms/token | head ms/token | decode ms/token | decode tok/s | tokens per pass | rows read: mean / p50 / p95 / max | full scans | disk MiB read | load / build s |'
    echo '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|'
  } | tee -a "$report"
}
{ echo "# AVX2 kernels, same tokens"; echo; grep -m1 "model name" /proc/cpuinfo || true; } | tee "$report"
"$bin" "$model" "$prompts" --head lean --k 64 --save-dirs "$tmp/dirs"
lean=(--head lean --k 8 --dirs "$tmp/dirs")

table "Every prompt, once"
run full-ram --head ram --kernel swar
run full-avx2 --head ram --kernel avx2
run full-avx2-lean "${lean[@]}" --kernel avx2
same full-ram full-avx2
same full-ram full-avx2-lean
[ "$fail" = 0 ] && { echo; echo "Same tokens on the $(wc -l < "$tmp/full-ram") prompts."; } | tee -a "$report"

table "Speed: 'The capital of France is' + 16 tokens, 4 threads, five rounds"
one() { run "one-$1" --every 1000000 --threads 4 "${@:2}"; }
for round in 1 2 3 4 5; do
  one "swar-$round" --head ram --kernel swar
  one "rows8-$round" --head ram --kernel rows8
  one "avx2-$round" --head ram --kernel avx2
  one "rows8-lean-$round" "${lean[@]}" --kernel rows8
  one "avx2-lean-$round" "${lean[@]}" --kernel avx2
done
for f in "$tmp"/one-*; do same one-swar-1 "$(basename "$f")"; done
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$report" >> "$GITHUB_STEP_SUMMARY"
exit "$fail"
