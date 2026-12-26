#!/usr/bin/env bash
# Compares decoding with the LM head in RAM and on disk. Linux only (reads /proc).
# Usage: tools/lean_head/bench.sh MODEL.gguf
set -euo pipefail
model=$1
bin=target/release/examples/lean_head
prompts=tools/lean_head/prompts.tsv
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
report=lean_head_report.md
head_row='| head | kernel | weights + index MiB | anonymous RSS MiB | peak RSS MiB | layers ms | head ms | token ms | rows read: mean / p50 / p95 / max | full scans | disk MiB read | load / build s |'
rule='|---|---|---|---|---|---|---|---|---|---|---|---|'
{
  echo "# LM head on disk, same tokens"
  echo
  grep -m1 "model name" /proc/cpuinfo || true
  echo
} | tee "$report"

"$bin" "$model" "$prompts" --head lean --k 64 --save-dirs "$tmp/dirs"

run() { # name, args...
  local name=$1
  shift
  timeout 900 "$bin" "$model" "$prompts" --tokens "$tmp/$name" "$@" 2> "$tmp/err" | tee -a "$report"
  tail -1 "$tmp/err" > "$tmp/last"
}

table() { echo; echo "## $1"; echo; echo "$head_row"; echo "$rule"; }
fail=0
same() { # reference, candidate
  cmp -s "$tmp/$1" "$tmp/$2" || { echo "tokens differ: $2" | tee -a "$report"; fail=1; }
}

table "Every prompt, once" | tee -a "$report"
run full-ram --head ram --kernel swar
run full-lean --head lean --kernel wide --k 16 --dirs "$tmp/dirs"
same full-ram full-lean
n=$(wc -l < "$tmp/full-ram")
[ "$fail" = 0 ] && { echo; echo "Same tokens on the $n prompts."; cat "$tmp/last"; } | tee -a "$report"

# Timing: one prompt in five, configurations interleaved so that runner noise hits all of them.
table "Each switch alone and both together, three rounds" | tee -a "$report"
for round in 1 2 3; do
  run "ram-swar-$round" --every 5 --head ram --kernel swar
  run "ram-wide-$round" --every 5 --head ram --kernel wide
  run "lean-swar-$round" --every 5 --head lean --kernel swar --k 16 --dirs "$tmp/dirs"
  run "lean-wide-$round" --every 5 --head lean --kernel wide --k 16 --dirs "$tmp/dirs"
done
table "Number of directions" | tee -a "$report"
for k in 0 4 8 32 64; do
  run "lean-k$k" --every 5 --head lean --kernel wide --k "$k" --dirs "$tmp/dirs"
done
for f in "$tmp"/ram-* "$tmp"/lean-*; do same ram-swar-1 "$(basename "$f")"; done

# A memory ceiling for the whole process, page cache included and without swap: the honest test of
# whether the head really left RAM.
# Opt-in, because it drops the machine's page cache and needs sudo.
if [ "${LEAN_HEAD_CEILING:-0}" = 1 ] && command -v systemd-run > /dev/null && sudo -n true 2> /dev/null; then
  { echo; echo "## Under a memory ceiling (cgroup MemoryMax, page cache included, no swap)"; echo; echo "$head_row"; echo "$rule"; } | tee -a "$report"
  for mb in 460 400 340 300; do
    for h in ram lean; do
      echo "Ceiling $mb MiB, head $h:" | tee -a "$report"
      echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
      sudo systemd-run --quiet --pipe --wait --collect --uid="$(id -u)" --working-directory="$PWD" \
        -p MemoryMax="${mb}M" -p MemorySwapMax=0 \
        "$PWD/$bin" "$PWD/$model" "$PWD/$prompts" --head "$h" --every 5 --kernel wide --k 16 --dirs "$tmp/dirs" \
        --tokens "$tmp/cap-$h-$mb" 2> "$tmp/err" | tee -a "$report" \
        || echo "  killed or failed" | tee -a "$report"
      if [ -s "$tmp/cap-$h-$mb" ]; then
        cmp -s "$tmp/ram-swar-1" "$tmp/cap-$h-$mb" || { echo "tokens differ under $mb MiB"; fail=1; }
      fi
    done
  done
fi
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$report" >> "$GITHUB_STEP_SUMMARY"
exit "$fail"
