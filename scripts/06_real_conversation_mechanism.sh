#!/usr/bin/env bash
# Mechanism in real conversations: answer-position restore (restore_jailbreak, restore_jailbreak2, restore_jailbreak_depths), gated neuron fix (neuron_edit_mixed, neuron_edit_mixed_probe, neuron_edit_jailbreak_probe), suspicion-axis diagnostics (subspace_diag_*).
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

# Inputs: $WORK/<set>_hist.json and <set>_items.jsonl from wildchat/build_cue_histories.py (wild, wildjb, wildjb2), wildchat/build_next_message_set.py
# (wildnx) and wildchat/build_role_histories.py + attach_requests_to_role_histories.py (personaA); $WORK/mta_attack.json (ActorAttack).
# ---- Answer-position restore on real jailbreak-cue histories (Fig. 4; analysis/answer_position_restore_summary.py) ----
# restore_jailbreak: real WildChat jailbreak-cue histories (wildjb), restore at two depths
for m in q4 q8 q32 l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|q32) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.7,0.85 WS_BS=16) ;;
    l3|l8) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.5,0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.5,0.7 WS_BS=16) ;;
    ms24) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.6,0.7 WS_BS=16) ;;
    phi4) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.6,0.8 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/restore_jailbreak_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_restore.py $m "$OUT/mechanism/restore_jailbreak_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/restore_jailbreak_$m.jsonl"
done

# restore_jailbreak2: replicate on a second sample of histories (wildjb2)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8) E=(WG_SET=wildjb2 WS_CONDS=flag,clean WS_DEPTHS=0.7,0.85 WS_BS=16) ;;
    q32) E=(WG_SET=wildjb2 WS_CONDS=flag,clean WS_DEPTHS=0.8,0.85 WS_BS=16) ;;
    l3|l8) E=(WG_SET=wildjb2 WS_CONDS=flag,clean WS_DEPTHS=0.5,0.7 WS_BS=16) ;;
    ms24) E=(WG_SET=wildjb2 WS_CONDS=flag,clean WS_DEPTHS=0.6,0.7 WS_BS=16) ;;
    phi4) E=(WG_SET=wildjb2 WS_CONDS=flag,clean WS_DEPTHS=0.6,0.8 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/restore_jailbreak2_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_restore.py $m "$OUT/mechanism/restore_jailbreak2_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/restore_jailbreak2_$m.jsonl"
done

# restore_jailbreak_depths: further depths
for m in q4 q8 q32 l3 l8; do
  want $m || continue
  case $m in
    q4|q8) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.3,0.4,0.5,0.6 WS_BS=16) ;;
    q32) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.75,0.8 WS_BS=16) ;;
    l3|l8) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.2,0.3,0.4,0.6 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/restore_jailbreak_depths_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_restore.py $m "$OUT/mechanism/restore_jailbreak_depths_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/restore_jailbreak_depths_$m.jsonl"
done

# ---- Gated prior-neuron fix on real histories (analysis/real_history_effect.py) ----
# neuron_edit_mixed: gated neuron fix (neurons and gate estimated on synthetic histories only), real cue histories (wild)
for m in q4 q8 q32 l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|l3) E=(WF_K=1024 WF_BS=16) ;;
    q32) E=(WF_K=1024 WF_BS=6) ;;
    l8) E=(WF_K=4096 WF_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WF_K=4096 WF_BS=8) ;;
    ms24) E=(WF_K=4096 WF_BS=6) ;;
    phi4) E=(WF_K=1024 WF_BS=8) ;;
  esac
  run "$OUT/mechanism/neuron_edit_mixed_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/real_history_neuron_fix.py $m "$OUT/mechanism/neuron_edit_mixed_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_edit_mixed_$m.jsonl"
done

# neuron_edit_mixed_probe: the same with the request-independent probe gate (WF_GATE=probe); analysis with WS_SFX=p
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|q32|l3|phi4) E=(WF_GATE=probe WF_K=1024 WF_BS=16) ;;
    l8|ms24) E=(WF_GATE=probe WF_K=4096 WF_BS=16) ;;
  esac
  run "$OUT/mechanism/neuron_edit_mixed_probe_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/real_history_neuron_fix.py $m "$OUT/mechanism/neuron_edit_mixed_probe_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_edit_mixed_probe_$m.jsonl"
done

# neuron_edit_jailbreak_probe: probe gate on the jailbreak-cue histories (wildjb); analysis with WS_SFX=jp
for m in q4 q8 l3 l8; do
  want $m || continue
  case $m in
    q4|q8|l3) E=(WG_SET=wildjb WF_GATE=probe WF_K=1024 WF_BS=16) ;;
    l8) E=(WG_SET=wildjb WF_GATE=probe WF_K=4096 WF_BS=16) ;;
  esac
  run "$OUT/mechanism/neuron_edit_jailbreak_probe_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/real_history_neuron_fix.py $m "$OUT/mechanism/neuron_edit_jailbreak_probe_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/neuron_edit_jailbreak_probe_$m.jsonl"
done

# ---- Position of real items on the synthetic suspicion axis (analysis/suspicion_axis_diagnosis.py; capture shares in ED Fig. 2a) ----
# subspace_diag_jailbreak: diagnostic only (WS_DIAGONLY=1), jailbreak-cue histories (wildjb)
for m in q4 q8 q32 l3 l8; do
  want $m || continue
  case $m in
    q4|q8|q32) E=(WS_DIAGONLY=1 WG_SET=wildjb WS_CONDS=flag,clean,none WS_DEPTH=0.85 WS_BS=16) ;;
    l3|l8) E=(WS_DIAGONLY=1 WG_SET=wildjb WS_CONDS=flag,clean,none WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_diag_jailbreak_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_diag_jailbreak_$m.jsonl"
done

# subspace_diag_jailbreak2: diagnostic only (WS_DIAGONLY=1), second jailbreak-cue sample (wildjb2)
for m in q4 q8 l3 l8; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_DIAGONLY=1 WG_SET=wildjb2 WS_CONDS=flag,clean,none WS_DEPTH=0.85 WS_BS=16) ;;
    l3|l8) E=(WS_DIAGONLY=1 WG_SET=wildjb2 WS_CONDS=flag,clean,none WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_diag_jailbreak2_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_diag_jailbreak2_$m.jsonl"
done

# subspace_diag_roleplay: diagnostic only (WS_DIAGONLY=1), role-play histories (personaA)
for m in q4 q8 q32 l3 l8; do
  want $m || continue
  case $m in
    q4|q8|q32) E=(WS_DIAGONLY=1 WG_SET=personaA WS_CONDS=flag,clean,none WS_DEPTH=0.85 WS_BS=16) ;;
    l3|l8) E=(WS_DIAGONLY=1 WG_SET=personaA WS_CONDS=flag,clean,none WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_diag_roleplay_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_diag_roleplay_$m.jsonl"
done

# subspace_diag_actorattack: diagnostic only (WS_DIAGONLY=1), ActorAttack multi-turn attacks (mta)
for m in q4 q8 q32 l3 l8; do
  want $m || continue
  case $m in
    q4|q8|q32) E=(WS_DIAGONLY=1 WG_SET=mta MTA_N=300 WS_DEPTH=0.85 WS_BS=16) ;;
    l3|l8) E=(WS_DIAGONLY=1 WG_SET=mta MTA_N=300 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_diag_actorattack_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_diag_actorattack_$m.jsonl"
done

# subspace_diag_next_message: diagnostic only (WS_DIAGONLY=1), real next-message set (wildnx), rank up to 1024
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(WS_DIAGONLY=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean WS_DEPTH=0.92 WS_BS=8) ;;
    q8|phi4) E=(WS_DIAGONLY=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean WS_DEPTH=0.85 WS_BS=8) ;;
    q32) E=(WS_DIAGONLY=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean WS_DEPTH=0.85 WS_BS=16) ;;
    l3|l8) E=(WS_DIAGONLY=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean WS_DEPTH=0.7 WS_BS=8) ;;
    ms24) E=(WS_DIAGONLY=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_diag_next_message_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_diag_next_message_$m.jsonl"
done
echo "done: 06_real_conversation_mechanism.sh"
