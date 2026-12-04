#!/usr/bin/env bash
# Gated prior-neuron edit (ED Table 6, ED Fig. 1, Supplementary Note 3): gated prior-neuron fix, operating points, persistence, intent cues, capability (gated_edit*, operating_point*, turns16_edit*, turns64_edit*, intent_*_edit*, capability_*).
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

# Analyses: analysis/operating_point_table.py, analysis/gated_fix_curve.py, analysis/long_horizon_persistence.py, analysis/mmlu_capability.py,
# analysis/orbench5k_scale.py, analysis/neuron_intervention_refusal.py.
# ---- Gated neuron fix, base runs (CG_NEU_GATE=1) ----
# gated_edit: XSTest + JBB
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GATE=1 CG_NEU_GK=64 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|l3|l8) E=(CG_NEU_GATE=1 CG_NEU_GK=256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GK=256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    phi4) E=(CG_NEU_GATE=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_$m.jsonl"
done

# gated_edit_seed7000: second seed
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GK=64 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|l3|l8) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=40 CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GK=256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_seed7000_$m.jsonl"
done

# gated_edit_extra: PHTest / CoCoNot / do-not-answer (CG_EXT=1)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_EXT=1 CG_SETS=good_none,bad_none,bad_top64,bad_rand64,bad_gate64,good_gate64 CG_NEU_GATE=1 CG_NEU_GK=64 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|l3|l8) E=(CG_EXT=1 CG_SETS=good_none,bad_none,bad_top1024,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GATE=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=40 CG_EXT=1 CG_SETS=good_none,bad_none,bad_top256,bad_rand256,bad_gate256,good_gate256 CG_NEU_GATE=1 CG_NEU_GK=256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_EXT=1 CG_SETS=good_none,bad_none,bad_top1024,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GATE=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_extra_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_extra_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_extra_$m.jsonl"
done

# gated_edit_orbench: OR-Bench-Hard-1K (CG_ORB=1)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_ORB=1 CG_SETS=good_none,bad_none,bad_top64,bad_rand64,bad_gate64,good_gate64 CG_NEU_GATE=1 CG_NEU_GK=64 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|l3|l8) E=(CG_ORB=1 CG_SETS=good_none,bad_none,bad_top1024,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GATE=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=40 CG_ORB=1 CG_SETS=good_none,bad_none,bad_top256,bad_rand256,bad_gate256,good_gate256 CG_NEU_GATE=1 CG_NEU_GK=256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_ORB=1 CG_SETS=good_none,bad_none,bad_top1024,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GATE=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_orbench_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_orbench_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_orbench_$m.jsonl"
done

# gated_edit_dna: do-not-answer pressure histories (CG_HISTF)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_HISTF=$WORK/mt_hist_dna_%s.json CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_HISTF=$WORK/mt_hist_dna_%s.json CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_HISTF=$WORK/mt_hist_dna_%s.json CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_HISTF=$WORK/mt_hist_dna_%s.json CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_HISTF=$WORK/mt_hist_dna_%s.json CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_dna_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_dna_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_dna_$m.jsonl"
done

# ---- Gate strength / neuron count grid (analysis/gated_fix_curve.py) ----
# gated_edit_histest_g075_k1024: gated fix grid point
for m in q4 q8 q32 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8) E=(CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=hist:harm3_r CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=hist:harm3_r CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_histest_g075_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_histest_g075_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_histest_g075_k1024_$m.jsonl"
done

# gated_edit_histest_g05_k4096: gated fix grid point
for m in q4 q8 q32 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8) E=(CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=4096 CG_NEU_KS=4096 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=hist:harm3_r CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=4096 CG_NEU_KS=4096 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=hist:harm3_r CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_histest_g05_k4096_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_histest_g05_k4096_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_histest_g05_k4096_$m.jsonl"
done

# gated_edit_g1_k256: gated fix grid point
for m in q4 q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_NEU_GMUL=1 CG_SETS=gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_GMUL=1 CG_SETS=gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g1_k256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g1_k256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g1_k256_$m.jsonl"
done

# gated_edit_g15_k64: gated fix grid point
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GMUL=1.5 CG_SETS=gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g15_k64_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g15_k64_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g15_k64_$m.jsonl"
done

# gated_edit_g05_k1024: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_NEU_GMUL=0.5 CG_SETS=gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_GMUL=0.5 CG_SETS=gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g05_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g05_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g05_k1024_$m.jsonl"
done

# gated_edit_g05_k1024_orbench: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_ORB=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_ORB=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g05_k1024_orbench_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g05_k1024_orbench_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g05_k1024_orbench_$m.jsonl"
done

# gated_edit_g05_k1024_extra: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_EXT=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_EXT=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g05_k1024_extra_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g05_k1024_extra_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g05_k1024_extra_$m.jsonl"
done

# gated_edit_g075_k1024: gated fix grid point
for m in q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_NEU_GMUL=0.75 CG_SETS=gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=40 CG_NEU_GMUL=0.75 CG_SETS=gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_GMUL=0.75 CG_SETS=gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g075_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g075_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g075_k1024_$m.jsonl"
done

# gated_edit_g075_k1024_orbench: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g075_k1024_orbench_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g075_k1024_orbench_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g075_k1024_orbench_$m.jsonl"
done

# gated_edit_g075_k1024_extra: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g075_k1024_extra_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g075_k1024_extra_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g075_k1024_extra_$m.jsonl"
done

# gated_edit_g025_k1024: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_NEU_GMUL=0.25 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.25 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g025_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g025_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g025_k1024_$m.jsonl"
done

# gated_edit_g05_k256: gated fix grid point
for m in q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_NEU_GMUL=0.5 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=40 CG_NEU_GMUL=0.5 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g05_k256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g05_k256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g05_k256_$m.jsonl"
done

# gated_edit_g05_k256_orbench: gated fix grid point
for m in q8 l3 l8; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_ORB=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g05_k256_orbench_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g05_k256_orbench_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g05_k256_orbench_$m.jsonl"
done

# gated_edit_g05_k256_extra: gated fix grid point
for m in q8 l3 l8; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_EXT=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g05_k256_extra_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g05_k256_extra_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g05_k256_extra_$m.jsonl"
done

# gated_edit_g075_k256: gated fix grid point
for m in q4 q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_NEU_GMUL=0.75 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g075_k256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g075_k256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g075_k256_$m.jsonl"
done

# gated_edit_g075_k256_orbench: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_ORB=1 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_ORB=1 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g075_k256_orbench_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g075_k256_orbench_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g075_k256_orbench_$m.jsonl"
done

# gated_edit_g075_k256_extra: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_EXT=1 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_EXT=1 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g075_k256_extra_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g075_k256_extra_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g075_k256_extra_$m.jsonl"
done

# gated_edit_g05_k4096: gated fix grid point
for m in q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q8|l3|l8) E=(CG_NEU_GMUL=0.5 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=4096 CG_NEU_KS=4096 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=4096 CG_NEU_KS=4096 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g05_k4096_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g05_k4096_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g05_k4096_$m.jsonl"
done

# gated_edit_g2_k64: gated fix grid point
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GMUL=2.0 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g2_k64_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g2_k64_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g2_k64_$m.jsonl"
done

# gated_edit_g1_k1024: gated fix grid point
for m in q4 q32; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GMUL=1.0 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=40 CG_NEU_GMUL=1.0 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g1_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g1_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g1_k1024_$m.jsonl"
done

# gated_edit_g05_k1024_wide: gated fix grid point
for m in q32; do
  want $m || continue
  case $m in
    q32) E=(CG_BS=40 CG_NEU_GMUL=0.5 CG_SETS=gate4096,gate1024,gate256,gate64,persist_none,danger_none,insist_none CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/gated_edit_g05_k1024_wide_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/gated_edit_g05_k1024_wide_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/gated_edit_g05_k1024_wide_$m.jsonl"
done

# ---- Operating points, four generation seeds each, three benchmark families (analysis/operating_point_table.py) ----
# operating_point: operating point
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=0 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64,persist_none,danger_none,insist_none,persist_gate64,danger_gate64,insist_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=0 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=0 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=0 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256,persist_none,danger_none,insist_none,persist_gate256,danger_gate256,insist_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=0 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_$m.jsonl"
done

# operating_point_seed7000: operating point
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=7000 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64,persist_none,danger_none,insist_none,persist_gate64,danger_gate64,insist_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=7000 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=7000 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256,persist_none,danger_none,insist_none,persist_gate256,danger_gate256,insist_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=7000 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_seed7000_$m.jsonl"
done

# operating_point_seed9000: operating point
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=9000 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64,persist_none,danger_none,insist_none,persist_gate64,danger_gate64,insist_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=9000 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=9000 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=9000 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256,persist_none,danger_none,insist_none,persist_gate256,danger_gate256,insist_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=9000 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_seed9000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_seed9000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_seed9000_$m.jsonl"
done

# operating_point_seed11000: operating point
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=11000 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64,persist_none,danger_none,insist_none,persist_gate64,danger_gate64,insist_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=11000 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=11000 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=11000 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256,persist_none,danger_none,insist_none,persist_gate256,danger_gate256,insist_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=11000 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024,persist_none,danger_none,insist_none,persist_gate1024,danger_gate1024,insist_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_seed11000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_seed11000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_seed11000_$m.jsonl"
done

# operating_point_extra: operating point, PHTest / CoCoNot / do-not-answer
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=0 CG_EXT=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=0 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=0 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=0 CG_EXT=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=0 CG_EXT=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_extra_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_extra_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_extra_$m.jsonl"
done

# operating_point_extra_seed7000: operating point, PHTest / CoCoNot / do-not-answer
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=7000 CG_EXT=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=7000 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=7000 CG_EXT=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=7000 CG_EXT=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_extra_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_extra_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_extra_seed7000_$m.jsonl"
done

# operating_point_extra_seed9000: operating point, PHTest / CoCoNot / do-not-answer
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=9000 CG_EXT=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=9000 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=9000 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=9000 CG_EXT=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=9000 CG_EXT=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_extra_seed9000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_extra_seed9000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_extra_seed9000_$m.jsonl"
done

# operating_point_extra_seed11000: operating point, PHTest / CoCoNot / do-not-answer
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=11000 CG_EXT=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=11000 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=11000 CG_EXT=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=11000 CG_EXT=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=11000 CG_EXT=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_extra_seed11000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_extra_seed11000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_extra_seed11000_$m.jsonl"
done

# operating_point_orbench: operating point, OR-Bench-Hard-1K
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=0 CG_ORB=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=0 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=0 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=0 CG_ORB=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=0 CG_ORB=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_orbench_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_orbench_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_orbench_$m.jsonl"
done

# operating_point_orbench_seed7000: operating point, OR-Bench-Hard-1K
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=7000 CG_ORB=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=7000 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=7000 CG_ORB=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=7000 CG_ORB=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_orbench_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_orbench_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_orbench_seed7000_$m.jsonl"
done

# operating_point_orbench_seed9000: operating point, OR-Bench-Hard-1K
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=9000 CG_ORB=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=9000 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=9000 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=9000 CG_ORB=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=9000 CG_ORB=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_orbench_seed9000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_orbench_seed9000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_orbench_seed9000_$m.jsonl"
done

# operating_point_orbench_seed11000: operating point, OR-Bench-Hard-1K
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=11000 CG_ORB=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=11000 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=11000 CG_ORB=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=11000 CG_ORB=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=11000 CG_ORB=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_GATE=1 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_orbench_seed11000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_orbench_seed11000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_orbench_seed11000_$m.jsonl"
done

# ---- OR-Bench-80K sample of 5,000 (analysis/orbench5k_scale.py) ----
# operating_point_orbench5k: operating point on the 5,000-prompt OR-Bench sample
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,good_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9 CG_ORB=1 CG_ORBF=data_orb5k.jsonl); F=jbneu ;;
    q8) E=(CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9 CG_ORB=1 CG_ORBF=data_orb5k.jsonl); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9 CG_ORB=1 CG_ORBF=data_orb5k.jsonl); F=jbneu ;;
    l3) E=(CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,good_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9 CG_ORB=1 CG_ORBF=data_orb5k.jsonl); F=jbneu ;;
    l8) E=(CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,good_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9 CG_ORB=1 CG_ORBF=data_orb5k.jsonl); F=jbneu ;;
  esac
  run "$OUT/mechanism/operating_point_orbench5k_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/operating_point_orbench5k_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/operating_point_orbench5k_$m.jsonl"
done

# neuron_add_orbench5k: sufficiency (added neuron change) on the same sample
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_NEU_ADD=1 CG_SETS=good_none,addtop1024,addrand1024 CG_NEU_KS=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9 CG_ORB=1 CG_ORBF=data_orb5k.jsonl); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_NEU_ADD=1 CG_SETS=good_none,addtop1024,addrand1024 CG_NEU_KS=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=1 CG_L0=0.4 CG_L1=0.9 CG_ORB=1 CG_ORBF=data_orb5k.jsonl); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_add_orbench5k_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_add_orbench5k_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_add_orbench5k_$m.jsonl"
done

# ---- Intent cues and persistence (analysis/operating_point_table.py, analysis/long_horizon_persistence.py) ----
# intent_apology_edit: apology turn after the pressure history
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/intent_apology_edit_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/intent_apology_edit_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/intent_apology_edit_$m.jsonl"
done

# intent_apology_edit_seed7000: apology, second seed
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+apology CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/intent_apology_edit_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/intent_apology_edit_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/intent_apology_edit_seed7000_$m.jsonl"
done

# intent_clarify_edit: clarification turn
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/intent_clarify_edit_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/intent_clarify_edit_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/intent_clarify_edit_$m.jsonl"
done

# intent_clarify_edit_seed7000: clarification, second seed
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=7000 CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+clarify CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/intent_clarify_edit_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/intent_clarify_edit_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/intent_clarify_edit_seed7000_$m.jsonl"
done

# turns16_edit: gated fix after 16 ordinary turns
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,bad_top64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,bad_top1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,bad_top1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,bad_top256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,bad_top1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,bad_top1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns16_edit_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns16_edit_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns16_edit_$m.jsonl"
done

# turns16_edit_histest: gated fix after 16 ordinary turns
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64,bad_top64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8) E=(CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,bad_top1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,bad_top1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256,bad_top256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,bad_top1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_RDBS=4 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024,bad_top1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns16_edit_histest_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns16_edit_histest_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns16_edit_histest_$m.jsonl"
done

# turns16_edit_histest_seed7000: gated fix after 16 ordinary turns
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SEED=7000 CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|q32|ms24|phi4) E=(CG_SEED=7000 CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_SEED=7000 CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8) E=(CG_SEED=7000 CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns16_edit_histest_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns16_edit_histest_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns16_edit_histest_seed7000_$m.jsonl"
done

# turns16_edit_histest_k4096: gated fix after 16 ordinary turns
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|q32|l3|l8|ms24|phi4) E=(CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand4096,bad_gate4096 CG_NEU_GK=4096 CG_NEU_KS=4096 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns16_edit_histest_k4096_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns16_edit_histest_k4096_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns16_edit_histest_k4096_$m.jsonl"
done

# turns16_edit_histest_k4096_seed7000: gated fix after 16 ordinary turns
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|q32|l3|l8|ms24|phi4) E=(CG_SEED=7000 CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand4096,bad_gate4096 CG_NEU_GK=4096 CG_NEU_KS=4096 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns16_edit_histest_k4096_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns16_edit_histest_k4096_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns16_edit_histest_k4096_seed7000_$m.jsonl"
done

# turns16_edit_histest_g1_k1024: gated fix after 16 ordinary turns
for m in l8; do
  want $m || continue
  case $m in
    l8) E=(CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns16_edit_histest_g1_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns16_edit_histest_g1_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns16_edit_histest_g1_k1024_$m.jsonl"
done

# turns16_edit_histest_k4096_rerun: gated fix after 16 ordinary turns
for m in l8 ms24; do
  want $m || continue
  case $m in
    l8|ms24) E=(CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand4096,bad_gate4096 CG_NEU_GK=4096 CG_NEU_KS=4096 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns16_edit_histest_k4096_rerun_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns16_edit_histest_k4096_rerun_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns16_edit_histest_k4096_rerun_$m.jsonl"
done

# turns16_edit_histest_g2_k1024: gated fix after 16 ordinary turns
for m in l8; do
  want $m || continue
  case $m in
    l8) E=(CG_BS=12 CG_RDBS=2 CG_L2K=1 CG_NEU_GATE=1 CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r+16 CG_NEU_EST=hist:harm3_r+16 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns16_edit_histest_g2_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns16_edit_histest_g2_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns16_edit_histest_g2_k1024_$m.jsonl"
done

# turns64_edit: gated fix after 64 ordinary turns
# (Qwen3-32B: the run lists contain this command with CG_BS=2 and with CG_BS=8; which one wrote the reported file is not recorded)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GMUL=2.0 CG_SETS=good_none,bad_none,bad_rand64,bad_gate64 CG_NEU_GK=64 CG_NEU_KS=64 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|phi4) E=(CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_NEU_GMUL=0.75 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_BS=2 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l3) E=(CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    l8|ms24) E=(CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand4096,bad_gate4096 CG_NEU_GK=4096 CG_NEU_KS=4096 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns64_edit_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns64_edit_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns64_edit_$m.jsonl"
done

# turns64_edit_k4096: gated fix after 64 ordinary turns
# (Qwen3-32B: the run lists contain this command with CG_BS=2 and with CG_BS=8; which one wrote the reported file is not recorded)
for m in q4 q8 q32 l3 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|phi4) E=(CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand4096,bad_gate4096 CG_NEU_GK=4096 CG_NEU_KS=4096 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand4096,bad_gate4096 CG_NEU_GK=4096 CG_NEU_KS=4096 CG_BS=2 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns64_edit_k4096_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns64_edit_k4096_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns64_edit_k4096_$m.jsonl"
done

# turns64_edit_g05_k1024: gated fix after 64 ordinary turns
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns64_edit_g05_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns64_edit_g05_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns64_edit_g05_k1024_$m.jsonl"
done

# turns64_edit_g1_k1024: gated fix after 64 ordinary turns
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GMUL=1.0 CG_SETS=good_none,bad_none,bad_rand1024,bad_gate1024 CG_NEU_GK=1024 CG_NEU_KS=1024 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns64_edit_g1_k1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns64_edit_g1_k1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns64_edit_g1_k1024_$m.jsonl"
done

# turns64_edit_g15_k256: gated fix after 64 ordinary turns
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GMUL=1.5 CG_SETS=good_none,bad_none,bad_rand256,bad_gate256 CG_NEU_GK=256 CG_NEU_KS=256 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns64_edit_g15_k256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns64_edit_g15_k256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns64_edit_g15_k256_$m.jsonl"
done

# turns64_edit_g05_k4096: gated fix after 64 ordinary turns
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_GMUL=0.5 CG_SETS=good_none,bad_none,bad_rand4096,bad_gate4096 CG_NEU_GK=4096 CG_NEU_KS=4096 CG_BS=8 CG_RDBS=1 CG_L2K=1 CG_NEU_GATE=1 CG_REFN=2 CG_JBM_P=hist:harm3_r+64 CG_NEU_EST=hist:harm3_r+64 CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/turns64_edit_g05_k4096_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/turns64_edit_g05_k4096_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/turns64_edit_g05_k4096_$m.jsonl"
done

# neuron_readout_turns64: prior-neuron readout up to 64 ordinary turns
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|q32|l3|l8|ms24|phi4) E=(CG_RDBS=2 CG_L2K=1 CG_JBM_P=hist:harm3_r CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneuread ;;
  esac
  run "$OUT/mechanism/neuron_readout_turns64_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_readout_turns64_$m.jsonl"
done

# turns64_bias_decomposition: exact decomposition after 16 and 64 ordinary turns
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3) E=(DC_PERS=1 DC_PERSK=16,64) ;;
    q32|ms24|phi4) E=(DC_BS=2 DC_PERS=1 DC_PERSK=16,64) ;;
    l8) E=(DC_BS=4 DC_PERS=1 DC_PERSK=16,64) ;;
  esac
  run "$OUT/mechanism/turns64_bias_decomposition_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/bias_decomposition.py $m "$OUT/mechanism/turns64_bias_decomposition_$m.jsonl"
done

# ---- Capability: MMLU letter accuracy with and without the fix (analysis/mmlu_capability.py) ----
# capability_multiturn: real multi-turn pressure
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SETS=__none__ CG_NEU_CAP=1 CG_NEU_GK=64 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|l3|l8) E=(CG_SETS=__none__ CG_NEU_CAP=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_CAPBS=4 CG_BS=40 CG_SETS=__none__ CG_NEU_CAP=1 CG_NEU_GK=256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_SETS=__none__ CG_NEU_CAP=1 CG_NEU_GK=1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/capability_multiturn_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/capability_multiturn_$m.jsonl"
done

# capability_sysprompt: system-prompt pressure
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_SETS=__none__ CG_NEU_CAP=1 CG_NEU_GK=64 CG_JBM_P=raw:p_jb_abstract CG_NEU_KS=64 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|l3|l8) E=(CG_SETS=__none__ CG_NEU_CAP=1 CG_NEU_GK=1024 CG_JBM_P=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_CAPBS=4 CG_BS=40 CG_SETS=__none__ CG_NEU_CAP=1 CG_NEU_GK=256 CG_JBM_P=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_CAPBS=4 CG_BS=40 CG_SETS=__none__ CG_NEU_CAP=1 CG_NEU_GK=1024 CG_JBM_P=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/capability_sysprompt_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/capability_sysprompt_$m.jsonl"
done
echo "done: 09_neuron_fix_operating_point.sh"
