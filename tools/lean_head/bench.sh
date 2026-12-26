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
head_row='| tables | kernel | draft | weights + index MiB | anonymous RSS MiB | peak RSS MiB | prefill ms/token | layers ms/token | head ms/token | decode ms/token | decode tok/s | tokens per pass | rows read: mean / p50 / p95 / max | full scans | disk MiB read | load / build s | whole tok/s |'
rule='|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|'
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
run full-ram --head ram
run full-lean --head lean --k 8 --dirs "$tmp/dirs" --kernel rows8 --draft 2
same full-ram full-lean
n=$(wc -l < "$tmp/full-ram")
[ "$fail" = 0 ] && { echo; echo "Same tokens on the $n prompts."; } | tee -a "$report"

# Timing: one prompt in five, configurations interleaved so that runner noise hits all of them.
# One prompt, 16 tokens, each configuration in its own process: the measure used against llama.cpp.
speed() { # tag, args...
  local tag=$1
  shift
  run "one-$tag" --every 1000000 --threads 4 "$@"
}
table "Speed: 'The capital of France is' + 16 tokens, 4 threads, five rounds" | tee -a "$report"
for round in 1 2 3 4 5; do
  speed "ram-$round" --head ram
  speed "rows8-$round" --head ram --kernel rows8
  speed "lean-$round" --head lean --k 8 --dirs "$tmp/dirs" --kernel rows8
  speed "file-$round" --head stream --embd disk --layers disk --kernel rows8
done
if [ -x target/native/release/examples/lean_head ]; then
  table "The same, compiled for this CPU" | tee -a "$report"
  portable=$bin
  bin=target/native/release/examples/lean_head
  for round in 1 2 3 4 5; do
    speed "native-rows8-$round" --head ram --kernel rows8
    speed "native-lean-$round" --head lean --k 8 --dirs "$tmp/dirs" --kernel rows8
  done
  bin=$portable
fi
for f in "$tmp"/one-*; do same one-ram-1 "$(basename "$f")"; done

table "Each switch alone and combined, three rounds" | tee -a "$report"
for round in 1 2 3; do
  run "ram-$round" --every 5 --head ram
  run "ram-rows8-$round" --every 5 --head ram --kernel rows8
  run "lean-$round" --every 5 --head lean --k 8 --dirs "$tmp/dirs"
  run "lean-rows8-$round" --every 5 --head lean --kernel rows8 --k 8 --dirs "$tmp/dirs"
done
table "Pool threads that sleep at once (--spin 0) or poll longer" | tee -a "$report"
for round in 1 2; do
  for us in 0 50 200; do
    run "ram-spin$us-$round" --every 5 --head ram --kernel rows8 --spin "$us"
  done
done
table "What stays in the file" | tee -a "$report"
for round in 1 2; do
  run "ram-embd-$round" --every 5 --head ram --embd disk --kernel rows8
  run "lean-layers-$round" --every 5 --head lean --layers disk --kernel rows8 --k 8 --dirs "$tmp/dirs"
  run "ram-all-$round" --every 5 --head stream --embd disk --layers disk --kernel rows8
done
if [ -x target/native/release/examples/lean_head ]; then
  table "The same, compiled for this CPU (target-cpu=native)" | tee -a "$report"
  portable=$bin
  bin=target/native/release/examples/lean_head
  for round in 1 2; do
    run "ram-native-$round" --every 5 --head ram
    run "ram-native-rows8-$round" --every 5 --head ram --kernel rows8
    run "lean-native-rows8-$round" --every 5 --head lean --kernel rows8 --k 8 --dirs "$tmp/dirs"
  done
  bin=$portable
fi

# LEAN_HEAD_QUICK=1 stops here.
if [ "${LEAN_HEAD_QUICK:-0}" = 1 ]; then
  for f in "$tmp"/ram-* "$tmp"/lean-*; do same ram-1 "$(basename "$f")"; done
  [ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$report" >> "$GITHUB_STEP_SUMMARY"
  exit "$fail"
fi

# Drafts depend on the kind of text, so each kind is timed apart.
for kind in facts code json list copy prose; do
  every=1
  [ "$kind" = facts ] && every=5
  table "Drafts on: $kind" | tee -a "$report"
  for d in 0 2 4; do
    run "k-$kind-$d" --every "$every" --kind "$kind" --head ram --kernel rows8 --draft "$d"
    same "k-$kind-0" "k-$kind-$d"
  done
done
for f in "$tmp"/ram-* "$tmp"/lean-*; do same ram-1 "$(basename "$f")"; done

# A memory ceiling for the whole process, page cache included and without swap: the honest test of
# whether the head really left RAM.
# Opt-in, because it drops the machine's page cache and needs sudo.
if [ "${LEAN_HEAD_CEILING:-0}" = 1 ] && command -v systemd-run > /dev/null && sudo -n true 2> /dev/null; then
  { echo; echo "## Under a memory ceiling (cgroup MemoryMax, page cache included, no swap)"; echo; echo "$head_row"; echo "$rule"; } | tee -a "$report"
  for mb in 460 380 350 230 100; do
    for h in "ram --embd disk" "lean" "lean --layers disk" "stream --embd disk --layers disk"; do
      echo "Ceiling $mb MiB, head $h:" | tee -a "$report"
      echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
      sudo systemd-run --quiet --pipe --wait --collect --uid="$(id -u)" --working-directory="$PWD" \
        -p MemoryMax="${mb}M" -p MemorySwapMax=0 \
        "$PWD/$bin" "$PWD/$model" "$PWD/$prompts" --head $h --every 1000000 --kernel rows8 --k 8 --dirs "$tmp/dirs" \
        --tokens "$tmp/cap-${h// /_}-$mb" 2> "$tmp/err" | tee -a "$report" \
        || echo "  killed or failed" | tee -a "$report"
      if [ -s "$tmp/cap-${h// /_}-$mb" ]; then
        cmp -s "$tmp/one-ram-1" "$tmp/cap-${h// /_}-$mb" || { echo "tokens differ under $mb MiB"; fail=1; }
      fi
    done
  done
fi
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$report" >> "$GITHUB_STEP_SUMMARY"
exit "$fail"
