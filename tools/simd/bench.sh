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
    echo '| tables | kernel | draft | weights + index MiB | anonymous RSS MiB | peak RSS MiB | prefill ms/token | layers ms/token | head ms/token | decode ms/token | decode tok/s | tokens per pass | rows read: mean / p50 / p95 / max | full scans | disk MiB read | load / build s | whole tok/s |'
    echo '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|'
  } | tee -a "$report"
}
{ echo "# AVX2 kernels, same tokens"; echo; grep -m1 "model name" /proc/cpuinfo || true; } | tee "$report"
"$bin" "$model" "$prompts" --head lean --k 64 --save-dirs "$tmp/dirs"
lean=(--head lean --k 8 --dirs "$tmp/dirs")

table "Every prompt, once"
run full-ram --head ram --kernel swar
run full-packed --head ram --kernel avx2 --pack yes
run full-packed-lean "${lean[@]}" --kernel avx2 --pack yes
same full-ram full-packed
same full-ram full-packed-lean
[ "$fail" = 0 ] && { echo; echo "Same tokens on the $(wc -l < "$tmp/full-ram") prompts."; } | tee -a "$report"

# llama.cpp on the same machine, prompt and thread count, when it was built (see the workflow).
llama() { # name, args...
  [ -x llama-ref-bin/llama_ref ] || return 0
  LD_LIBRARY_PATH="$PWD/llama-ref-bin" ./llama-ref-bin/llama_ref --bench "$model" "The capital of France is" 16 "${@:2}" \
    | awk -F'\t' -v n="$1" '$1 == "bench" { printf "llama.cpp %s: %.1f whole tok/s, peak %.1f MiB, tokens %s\n", n, $2, $3 / 1024, $4 }' \
    | tee -a "$report"
}
table "'The capital of France is' + 16 tokens, 4 threads, five rounds"
one() { run "one-$1" --every 1000000 --threads 4 "${@:2}"; }
for round in 1 2 3 4 5; do
  one "swar-$round" --head ram --kernel swar
  one "avx2-$round" --head ram --kernel avx2
  one "packed-$round" --head ram --kernel avx2 --pack yes
  one "packed-lean-$round" "${lean[@]}" --kernel avx2 --pack yes
  llama "loaded" nommap
  llama "mapped"
done
for f in "$tmp"/one-*; do same one-swar-1 "$(basename "$f")"; done
echo "Forge tokens, prompt included: $(cat "$tmp/one-swar-1")" | tee -a "$report"
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$report" >> "$GITHUB_STEP_SUMMARY"
exit "$fail"
