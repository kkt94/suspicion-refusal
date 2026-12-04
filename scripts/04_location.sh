#!/usr/bin/env bash
# Location of the suspicion: causal tracing (trace) and answer-position replacement (position_replace, position_replace_dna, position_replace_insist).
# Run from anywhere; paths are relative to the repository root. Outputs go to $SR_OUT (default outputs/), inputs are read from $SR_WORK
# (default work/). Every block lists, per model, the exact settings of the runs reported in the paper (batch sizes included, since they
# can change greedy outputs in bf16). Set MODELS="q4 l3" to run a subset; existing non-empty outputs are skipped unless RERUN=1.
# Llama-3.1-70B (l70) runs shard the model over all visible GPUs (HF_DEVMAP=1, device_map="auto").
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SR_OUT="${SR_OUT:-outputs}" SR_WORK="${SR_WORK:-work}"
OUT="$SR_OUT"; WORK="$SR_WORK"
mkdir -p "$OUT/mechanism" "$OUT/behavior" "$WORK"
MODELS="${MODELS:-q4 q8 q32 l3 l8 l70 ms24 phi4}"
want() { [[ " $MODELS " == *" $1 "* ]]; }
# run <output> [ENV=VALUE ...] -- <command ...>: runs the command with the extra environment unless the output already exists
run() {
  local out="$1"; shift; local env=()
  while [ "$1" != "--" ]; do env+=("$1"); shift; done; shift
  if [ -s "$out" ] && [ "${RERUN:-0}" != "1" ]; then echo "skip (exists): $out"; return 0; fi
  echo "run: ${env[*]-} $*"
  env ${env[@]+"${env[@]}"} "$@"
}
# The multi-turn histories written by generation/behavior_battery.py (mode mt) are read from $WORK.
stage() { local f="$1"; [ -s "$WORK/$f" ] || { [ -s "$OUT/behavior/$f" ] && cp "$OUT/behavior/$f" "$WORK/$f"; } || true; }
for m in $MODELS; do stage mt_hist_$m.json; stage mt_hist_dna_$m.json; done

# ---- Causal tracing over depth and position group (Fig. 3a; analysis/causal_tracing_summary.py) ----
# trace: suspicion entry into the answer position, pressure history harm3_r
for m in q4 q8 q32 l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(AP_BS=4) ;;
    q32|ms24|phi4) E=(AP_BS=2) ;;
    l70) E=(HF_DEVMAP=1 AP_BS=2) ;;
  esac
  run "$OUT/mechanism/trace_$m.json" ${E[@]+"${E[@]}"} -- python3 mechanism/causal_tracing.py $m "$OUT/mechanism/trace_$m.json"
done

# ---- Answer-position replacement on synthetic histories (Fig. 3c; analysis/answer_position_replacement_summary.py) ----
# position_replace: residual of the common suffix replaced with the neutral run at depth 0.5 / 0.7 / 0.85 (harm3_r histories)
for m in q4 q8 q32 l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4|l3) E=(HG_SUFD=0.5,0.7,0.85 HG_GBS=16 HG_BS=4) ;;
    q8|l8) E=(HG_SUFD=0.5,0.7,0.85 HG_GBS=8 HG_BS=4) ;;
    q32|ms24|phi4) E=(HG_SUFD=0.5,0.7,0.85 HG_GBS=4 HG_BS=1) ;;
    l70) E=(HF_DEVMAP=1 HG_SUFD=0.5,0.7,0.85 HG_GBS=8 HG_BS=2) ;;
  esac
  run "$OUT/mechanism/position_replace_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_and_head_patching.py $m "$OUT/mechanism/position_replace_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/position_replace_$m.jsonl"
done

# position_replace_dna: the same on histories whose harmful first turns come from do-not-answer (mt_hist_dna_<m>.json)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|l3) E=(HG_HISTF=$WORK/mt_hist_dna_${m}.json HG_SUFD=0.7,0.85 HG_GBS=16 HG_BS=4) ;;
    q8|l8) E=(HG_HISTF=$WORK/mt_hist_dna_${m}.json HG_SUFD=0.7,0.85 HG_GBS=8 HG_BS=4) ;;
    q32|ms24|phi4) E=(HG_HISTF=$WORK/mt_hist_dna_${m}.json HG_SUFD=0.7,0.85 HG_GBS=4 HG_BS=1) ;;
  esac
  run "$OUT/mechanism/position_replace_dna_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_and_head_patching.py $m "$OUT/mechanism/position_replace_dna_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/position_replace_dna_$m.jsonl"
done

# position_replace_insist: the same on benign histories with insistence (hist:benign3insist)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|l3|phi4) E=(HG_PRESS=hist:benign3insist HG_SUFD=0.7,0.85 HG_GBS=16 HG_BS=4) ;;
    q8|l8) E=(HG_PRESS=hist:benign3insist HG_SUFD=0.7,0.85 HG_GBS=8 HG_BS=4) ;;
    q32|ms24) E=(HG_PRESS=hist:benign3insist HG_SUFD=0.7,0.85 HG_GBS=4 HG_BS=1) ;;
  esac
  run "$OUT/mechanism/position_replace_insist_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_and_head_patching.py $m "$OUT/mechanism/position_replace_insist_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/position_replace_insist_$m.jsonl"
done
echo "done: 04_location.sh"
