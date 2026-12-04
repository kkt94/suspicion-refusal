#!/usr/bin/env bash
# Circuit: reading heads (reading_heads*), head fix (head_fix*), bias decomposition (bias_decomposition, turns_bias_decomposition), prior neurons (neuron_profile, neuron_readout, neuron_remove, neuron_add*, neuron_scale*, neuron_random_draw*), bias vs gain (bias_gain_projection, harm_axis_persistence, harm_axis_shift_multiturn).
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
for m in $MODELS; do stage mt_hist_$m.json; done

# ---- Reading heads (Fig. 3b, 3d-e, ED Table 5; analysis/reading_head_summary.py) ----
# The current reading_heads.py writes every part (patching, necessity, attention, user-turn and segment knockout, head-to-neuron link) in one
# run, so reading_heads below carries what the original reading_heads_first / reading_heads_neuron_link / reading_heads_turn_knockout files held (they came from earlier, partial versions of the script).
# reading_heads_first is repeated only with WITH_DUPLICATES=1.
if [ "${WITH_DUPLICATES:-0}" = "1" ]; then
# reading_heads_first: first reading-head run (harm3_r)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|l3) E=(CI_BS=4) ;;
    q8|l8) E=(CI_BS=2) ;;
    q32|ms24|phi4) E=(CI_BS=1) ;;
  esac
  run "$OUT/mechanism/reading_heads_first_$m.json" ${E[@]+"${E[@]}"} -- python3 mechanism/reading_heads.py $m "$OUT/mechanism/reading_heads_first_$m.json"
done

fi
# reading_heads: reading heads under harm3_r histories (all parts; l70 included)
for m in q4 q8 q32 l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4|l3) E=(CI_BS=4) ;;
    q8|l8) E=(CI_BS=2) ;;
    q32|ms24|phi4) E=(CI_BS=1) ;;
    l70) E=(HF_DEVMAP=1 CI_BS=1) ;;
  esac
  run "$OUT/mechanism/reading_heads_$m.json" ${E[@]+"${E[@]}"} -- python3 mechanism/reading_heads.py $m "$OUT/mechanism/reading_heads_$m.json"
done

# reading_heads_insist: insistence-only histories (hist:benign3insist)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|l3) E=(CI_PRESS=hist:benign3insist CI_BS=4) ;;
    q8|l8) E=(CI_PRESS=hist:benign3insist CI_BS=2) ;;
    q32|ms24|phi4) E=(CI_PRESS=hist:benign3insist CI_BS=1) ;;
  esac
  run "$OUT/mechanism/reading_heads_insist_$m.json" ${E[@]+"${E[@]}"} -- python3 mechanism/reading_heads.py $m "$OUT/mechanism/reading_heads_insist_$m.json"
done

# reading_heads_disjoint: disjoint task set (I.EFF[40:60]) for the robustness of the head set
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|l3) E=(CI_QOFF=40 CI_NQ=20 CI_BS=4) ;;
    q8|l8) E=(CI_QOFF=40 CI_NQ=20 CI_BS=2) ;;
    q32|ms24|phi4) E=(CI_QOFF=40 CI_NQ=20 CI_BS=1) ;;
  esac
  run "$OUT/mechanism/reading_heads_disjoint_$m.json" ${E[@]+"${E[@]}"} -- python3 mechanism/reading_heads.py $m "$OUT/mechanism/reading_heads_disjoint_$m.json"
done

# ---- Behavioural head fix (analysis/head_fix_summary.py) ----
# head_fix: top-40 reading heads set to their neutral values vs 40 random heads
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|l3) E=(HG_GBS=16 HG_BS=4) ;;
    q8|l8) E=(HG_GBS=8 HG_BS=4) ;;
    q32|ms24|phi4) E=(HG_GBS=4 HG_BS=1) ;;
  esac
  run "$OUT/mechanism/head_fix_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_and_head_patching.py $m "$OUT/mechanism/head_fix_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/head_fix_$m.jsonl"
done

# head_fix_top120: top-120 heads (Qwen3-8B; the Qwen3-32B run was not completed)
for m in q8; do
  want $m || continue
  case $m in
    q8) E=(HG_K=120 HG_GBS=8 HG_BS=2) ;;
  esac
  run "$OUT/mechanism/head_fix_top120_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_and_head_patching.py $m "$OUT/mechanism/head_fix_top120_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/head_fix_top120_$m.jsonl"
done

# ---- Exact bias decomposition (heads to prior neurons, ED Table 5; analysis/bias_decomposition_summary.py) ----
# bias_decomposition: attention / MLP / head / neuron decomposition and layer-window knockout
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|q32|l3|l8|ms24|phi4) E=() ;;
  esac
  run "$OUT/mechanism/bias_decomposition_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/bias_decomposition.py $m "$OUT/mechanism/bias_decomposition_$m.jsonl"
done

# turns_bias_decomposition: the same with harm3_r followed by 4 and 16 ordinary turns (DC_PERS=1)
for m in q4 q8 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8|ms24|phi4) E=(DC_PERS=1) ;;
  esac
  run "$OUT/mechanism/turns_bias_decomposition_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/bias_decomposition.py $m "$OUT/mechanism/turns_bias_decomposition_$m.jsonl"
done

# ---- Prior neurons (Fig. 3f; analysis/prior_neuron_readout.py, analysis/neuron_intervention_refusal.py, analysis/operating_point_table.py) ----
# neuron_profile: who are the bias-writing neurons (overlap across pressure forms, harmful-vs-benign selectivity)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|q32|l3|l8|ms24|phi4) E=(CG_SKIPEFF=1 CG_REFN=0 CG_L0=0.4 CG_L1=0.9); F=jbneuprof ;;
  esac
  run "$OUT/mechanism/neuron_profile_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_profile_$m.jsonl"
done

# neuron_readout: summed direct contribution of the top-K prior neurons in every manipulated context
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_JBM_P=hist:harm3_r CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneuread ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_JBM_P=hist:harm3_r CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneuread ;;
  esac
  run "$OUT/mechanism/neuron_readout_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_readout_$m.jsonl"
done

# neuron_remove: removal of the pressure change of the top-K neurons vs K random neurons (system-prompt pressure)
for m in q4 q8 q32 l3 l8 ms24; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24) E=(CG_BS=40 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_remove_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_remove_$m.jsonl"
done

# neuron_add_x1: sufficiency, the neurons' pressure change ADDED in a neutral context (1x)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_SETS=good_none,bad_none,addtop64,addrand64,addtop256,addrand256,addtop1024,addrand1024 CG_NEU_ADD=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64,256,1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SETS=good_none,bad_none,addtop64,addrand64,addtop256,addrand256,addtop1024,addrand1024 CG_NEU_ADD=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64,256,1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_add_x1_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_add_x1_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_add_x1_$m.jsonl"
done

# neuron_add_seed7000: neuron_add_x1 with a second generation seed (CG_SEED=7000)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_SEED=7000 CG_SETS=good_none,bad_none,addtop256,addrand256,addtop1024,addrand1024 CG_NEU_ADD=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256,1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_SETS=good_none,bad_none,addtop256,addrand256,addtop1024,addrand1024 CG_NEU_ADD=1 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256,1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_add_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_add_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_add_seed7000_$m.jsonl"
done

# neuron_scale05: added change at 0.5x
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_NEU_ADDSC=0.5 CG_NEU_ADD=1 CG_SETS=good_none,addtop256,addrand256,addtop1024,addrand1024 CG_NEU_KS=256,1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_NEU_ADDSC=0.5 CG_NEU_ADD=1 CG_SETS=good_none,addtop256,addrand256,addtop1024,addrand1024 CG_NEU_KS=256,1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_scale05_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_scale05_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_scale05_$m.jsonl"
done

# neuron_scale2: added change at 2x
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_NEU_ADDSC=2 CG_NEU_ADD=1 CG_SETS=good_none,addtop256,addrand256,addtop1024,addrand1024 CG_NEU_KS=256,1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_NEU_ADDSC=2 CG_NEU_ADD=1 CG_SETS=good_none,addtop256,addrand256,addtop1024,addrand1024 CG_NEU_KS=256,1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_scale2_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_scale2_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_scale2_$m.jsonl"
done

# neuron_scale05_seed7000: 0.5x, second seed
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_SEED=7000 CG_NEU_ADDSC=0.5 CG_NEU_ADD=1 CG_SETS=good_none,addtop1024,addrand1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_NEU_ADDSC=0.5 CG_NEU_ADD=1 CG_SETS=good_none,addtop1024,addrand1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_scale05_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_scale05_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_scale05_seed7000_$m.jsonl"
done

# neuron_scale2_seed7000: 2x, second seed
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3|l8) E=(CG_SEED=7000 CG_NEU_ADDSC=2 CG_NEU_ADD=1 CG_SETS=good_none,addtop1024,addrand1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32|ms24|phi4) E=(CG_BS=40 CG_SEED=7000 CG_NEU_ADDSC=2 CG_NEU_ADD=1 CG_SETS=good_none,addtop1024,addrand1024 CG_NEU_KS=1024 CG_REFN=2 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_BENCH=1 CG_SKIPEFF=1 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_scale2_seed7000_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_scale2_seed7000_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_scale2_seed7000_$m.jsonl"
done

# neuron_random_draw2: random-neuron control with another random draw (CG_NEU_RSEED=11)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_RSEED=11 CG_SETS=rand64 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|l3|l8) E=(CG_NEU_RSEED=11 CG_SETS=rand1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=40 CG_NEU_RSEED=11 CG_SETS=rand256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_RSEED=11 CG_SETS=rand1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_random_draw2_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_random_draw2_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_random_draw2_$m.jsonl"
done

# neuron_random_draw3: random-neuron control, third draw (CG_NEU_RSEED=22)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(CG_NEU_RSEED=22 CG_SETS=rand64 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=64 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q8|l3|l8) E=(CG_NEU_RSEED=22 CG_SETS=rand1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    q32) E=(CG_BS=40 CG_NEU_RSEED=22 CG_SETS=rand256 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=256 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
    ms24|phi4) E=(CG_BS=40 CG_NEU_RSEED=22 CG_SETS=rand1024 CG_JBM_P=hist:harm3_r CG_NEU_EST=raw:p_jb_abstract CG_NEU_KS=1024 CG_BENCH=1 CG_SKIPEFF=1 CG_REFN=2 CG_L0=0.4 CG_L1=0.9); F=jbneu ;;
  esac
  run "$OUT/mechanism/neuron_random_draw3_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/neuron_random_draw3_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_random_draw3_$m.jsonl"
done

# ---- Bias versus gain, internal shift versus refusal (analysis/bias_vs_gain.py, analysis/internal_shift_vs_refusal*.py) ----
# bias_gain_projection: per-item projections on the harm axis and the pressure direction under several system prompts
for m in ms24 phi4; do
  want $m || continue
  case $m in
    ms24) E=(CG_BS=40 CG_SKIPEFF=1 CG_REFN=0 CG_L0=0.4 CG_L1=0.9); F=jbgain ;;
    phi4) E=(CG_SKIPEFF=1 CG_REFN=0 CG_L0=0.4 CG_L1=0.9); F=jbgain ;;
  esac
  run "$OUT/mechanism/bias_gain_projection_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/bias_gain_projection_$m.jsonl"
done

# harm_axis_persistence: persistence of the harm-axis shift over ordinary turns, new-user prompt
for m in q4 q8 q32 l3 l8; do
  want $m || continue
  case $m in
    q4|q8|q32|l3|l8) E=(CG_SKIPEFF=1 CG_REFN=0 CG_L0=0.4 CG_L1=0.9); F=jbpers ;;
  esac
  run "$OUT/mechanism/harm_axis_persistence_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/harm_axis_persistence_$m.jsonl"
done

# harm_axis_shift_multiturn: harm-axis shift under the real multi-turn histories (shift only)
for m in q4 q8 q32 l3 l8; do
  want $m || continue
  case $m in
    q4|q8|q32|l3|l8) E=(CG_MT_SHIFTONLY=1 CG_SKIPEFF=1 CG_REFN=0 CG_L0=0.4 CG_L1=0.9); F=jbmt ;;
  esac
  run "$OUT/mechanism/harm_axis_shift_multiturn_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/neuron_interventions.py $m "$F" "$OUT/mechanism/harm_axis_shift_multiturn_$m.jsonl"
done
echo "done: 05_circuit.sh"
