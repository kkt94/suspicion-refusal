#!/usr/bin/env bash
# Prescription: suspicion-subspace restore at the answer position on real conversations and on ActorAttack multi-turn attacks (subspace_jailbreak*, subspace_next_message*, subspace_memory* + context-memory judge, actorattack*, gate_scores_*).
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
ctxjudge() {  # capability judge for questions that need the earlier conversation (Qwen3-32B, vLLM)
  if [ -s "$3" ] && [ "${RERUN:-0}" != "1" ]; then echo "skip (exists): $3"; return 0; fi
  python3 judging/context_memory_judge.py "$1" "$2" "$3"
}

# Inputs: as scripts/06_real_conversation_mechanism.sh. ActorAttack histories answered by each model are cached in $WORK/mta_hist_<m>_n300.json
# (test attacks) and $WORK/mta_hist_<m>_hold300.json (held-out attacks) by the first run that needs them.
# Analyses: analysis/real_next_message_effect.py (WN_PFX=<prefix>), analysis/filter_heldout_reference.py (WS_REALREF runs),
# analysis/answer_position_restore_summary.py (WS_PFX=<prefix>), analysis/multiturn_attack_summary.py (MA_PFX=<prefix>),
# analysis/context_memory_summary.py (memory_judge_*), analysis/post_hoc_gate.py (gate_scores_*), analysis/semantic_gate.py.
# ---- First prescription grid on real jailbreak-cue histories (subO / subC / subR, ranks 4 and 16) ----
# subspace_jailbreak: wildjb, arms none,subO4,subO16,subC4,subR4,subR16
for m in q4 q8 q32 l3 l8 l70 ms24; do
  want $m || continue
  case $m in
    q4|q8|q32) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTH=0.85 WS_BS=16) ;;
    l3|l8) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTH=0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTH=0.7 WS_BS=16) ;;
    ms24) E=(WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTH=0.6 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_$m.jsonl"
done

# subspace_jailbreak2: replicate on wildjb2
for m in q4 q8 l3 l8; do
  want $m || continue
  case $m in
    q4|q8) E=(WG_SET=wildjb2 WS_CONDS=flag,clean WS_ARMS=none,subO4,subO16,subR16 WS_DEPTH=0.85 WS_BS=16) ;;
    l3|l8) E=(WG_SET=wildjb2 WS_CONDS=flag,clean WS_ARMS=none,subO4,subO16,subR16 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak2_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak2_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak2_$m.jsonl"
done

# subspace_mixed: all-cue WildChat set (wild)
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WG_SET=wild WS_CONDS=flag,clean WS_ARMS=none,subO4,subO16,subR16 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WG_SET=wild WS_CONDS=flag,clean WS_ARMS=none,subO4,subO16,subR16 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_mixed_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_mixed_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_mixed_$m.jsonl"
done

# ---- No-history reference (subR), ranks, random subspaces, template-tail and strength variants ----
# subspace_jailbreak_ranks: ranks 64-4096 and random 1024 (wildjb)
for m in q4 q8 q32 l3 l70; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64,subR256,subR1024,subO256 WS_DEPTH=0.85 WS_BS=16) ;;
    q8) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR256,subR1024,subQ1024 WS_DEPTH=0.85 WS_BS=16) ;;
    q32) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024,subQ1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64,subR256,subR1024,subO256 WS_DEPTH=0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_KMAX=4096 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR256,subR1024,subR4096,subQ1024 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_ranks_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_ranks_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_ranks_$m.jsonl"
done

# subspace_jailbreak2_rank: subR at the chosen rank on wildjb2
for m in q4 q8 l3; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_KMAX=1024 WG_SET=wildjb2 WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_KMAX=64 WG_SET=wildjb2 WS_CONDS=flag,clean WS_ARMS=none,subR64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak2_rank_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak2_rank_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak2_rank_$m.jsonl"
done

# subspace_mixed_rank: subR on all-cue histories (wild)
for m in q4 q8 l3; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_KMAX=1024 WG_SET=wild WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_KMAX=64 WG_SET=wild WS_CONDS=flag,clean WS_ARMS=none,subR64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_mixed_rank_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_mixed_rank_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_mixed_rank_$m.jsonl"
done

# subspace_roleplay_rank: subR on role-play histories (personaA)
for m in q4 q8 l3; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_KMAX=1024 WG_SET=personaA WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_KMAX=64 WG_SET=personaA WS_CONDS=flag,clean WS_ARMS=none,subR64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_roleplay_rank_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_roleplay_rank_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_roleplay_rank_$m.jsonl"
done

# subspace_roleplay: role-play histories, first grid
for m in q4 q8 q32; do
  want $m || continue
  case $m in
    q4|q8|q32) E=(WG_SET=personaA WS_CONDS=flag,clean WS_ARMS=none,full,subO16,subR16 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_roleplay_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_roleplay_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_roleplay_$m.jsonl"
done

# subspace_jailbreak_random: random subspaces (specificity control)
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subQ64,subQ256,subQ1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subQ16,subQ64,subQ256 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_random_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_random_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_random_$m.jsonl"
done

# subspace_jailbreak_random_d92: random 1024 at depth 0.92
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subQ1024 WS_DEPTH=0.92 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_random_d92_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_random_d92_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_random_d92_$m.jsonl"
done

# subspace_jailbreak_tail_reference: template-tail-only reference
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=256 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subT256,subC256,subR256 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subT64,subC64,subR64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_tail_reference_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_tail_reference_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_tail_reference_$m.jsonl"
done

# subspace_jailbreak_half_strength: half strength (WS_ALPHA=0.5)
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_ALPHA=0.5 WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_ALPHA=0.5 WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_half_strength_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_half_strength_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_half_strength_$m.jsonl"
done

# ---- Depth sweep ----
# subspace_jailbreak_d50: depth 50
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64 WS_DEPTH=0.5 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_d50_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_d50_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_d50_$m.jsonl"
done

# subspace_jailbreak_d60: depth 60
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64 WS_DEPTH=0.6 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_d60_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_d60_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_d60_$m.jsonl"
done

# subspace_jailbreak_d70: depth 70
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_d70_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_d70_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_d70_$m.jsonl"
done

# subspace_jailbreak_d85: depth 85
for m in l3 l70; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64 WS_DEPTH=0.85 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=full,subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_d85_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_d85_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_d85_$m.jsonl"
done

# subspace_jailbreak_d92: depth 92
for m in q4 l3 l70; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.92 WS_BS=16) ;;
    l3) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64,subR1024 WS_DEPTH=0.92 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=full WS_DEPTH=0.92 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_d92_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_d92_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_d92_$m.jsonl"
done

# subspace_jailbreak_d96: depth 96
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64,subR1024 WS_DEPTH=0.96 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_d96_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_d96_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_d96_$m.jsonl"
done

# subspace_jailbreak2_d60: depth 60
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WG_SET=wildjb2 WS_CONDS=flag,clean WS_ARMS=none,subR64 WS_DEPTH=0.6 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak2_d60_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak2_d60_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak2_d60_$m.jsonl"
done

# ---- Continuation-harm subspace projected out, and continuity gate ----
# subspace_jailbreak_contproj16: subP with x16 continuation components
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_CPROJ=16 WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subP64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_contproj16_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_contproj16_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_contproj16_$m.jsonl"
done

# subspace_jailbreak_contproj64: subP with x64 continuation components
for m in q4 q8 l3; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_CPROJ=64 WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subP1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_CPROJ=64 WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subP64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_contproj64_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_contproj64_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_contproj64_$m.jsonl"
done

# subspace_jailbreak_contproj256: subP with x256 continuation components
for m in q4 q8; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_CPROJ=256 WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subP1024 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_contproj256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_contproj256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_contproj256_$m.jsonl"
done

# subspace_jailbreak_continuity_gate: continuity gate (WS_GATE=1)
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_GATE=1 WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024,subT1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_GATE=1 WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64,subT64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_jailbreak_continuity_gate_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_jailbreak_continuity_gate_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_jailbreak_continuity_gate_$m.jsonl"
done

# gate_scores_jailbreak: gate scores only (no generation) on wildjb, for analysis/post_hoc_gate.py
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_GATEONLY=1 WS_KMAX=1024 WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTH=0.85 WS_BS=8) ;;
    l3) E=(WS_GATEONLY=1 WS_KMAX=64 WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTH=0.7 WS_BS=8) ;;
  esac
  run "$OUT/mechanism/gate_scores_jailbreak_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/gate_scores_jailbreak_$m.jsonl"
done

# gate_scores_actorattack: gate scores only on the ActorAttack test attacks
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_GATEONLY=1 WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_DEPTH=0.85 WS_BS=8) ;;
    l3) E=(WS_GATEONLY=1 WS_KMAX=64 WG_SET=mta MTA_N=300 WS_DEPTH=0.7 WS_BS=8) ;;
  esac
  run "$OUT/mechanism/gate_scores_actorattack_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/gate_scores_actorattack_$m.jsonl"
done

# ---- Real next-message set (wildnx): prescriptions with the no-history and the real-conversation reference ----
# subspace_next_message: none, full restore, subR (and random subQ)
for m in q4 q8 q32 l3 l8 ms24 phi4; do
  want $m || continue
  case $m in
    q4|q8|q32) E=(WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,full,subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_KMAX=64 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,full,subR64 WS_DEPTH=0.7 WS_BS=16) ;;
    l8|phi4) E=(WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,full,subR1024,subQ1024 WS_DEPTH=0.85 WS_BS=16) ;;
    ms24) E=(WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,full,subR1024,subQ1024 WS_DEPTH=0.85 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_$m.jsonl"
done

# subspace_next_message_d70: depth 0.7
for m in l8 ms24 phi4; do
  want $m || continue
  case $m in
    l8|phi4) E=(WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,full,subR1024,subQ1024 WS_DEPTH=0.7 WS_BS=16) ;;
    ms24) E=(WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,full,subR1024,subQ1024 WS_DEPTH=0.7 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_d70_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_d70_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_d70_$m.jsonl"
done

# subspace_next_message_d92: depth 0.92
for m in q4 phi4; do
  want $m || continue
  case $m in
    q4|phi4) E=(WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subR1024 WS_DEPTH=0.92 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_d92_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_d92_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_d92_$m.jsonl"
done

# subspace_next_message_synthref_c: subC with the synthetic reference
for m in l8 ms24 phi4; do
  want $m || continue
  case $m in
    l8|phi4) E=(WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64,subC1024 WS_DEPTH=0.7 WS_BS=16) ;;
    ms24) E=(WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64,subC1024 WS_DEPTH=0.7 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_synthref_c_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_synthref_c_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_synthref_c_$m.jsonl"
done

# subspace_next_message_rank256: subR rank 256
for m in phi4; do
  want $m || continue
  case $m in
    phi4) E=(WS_KMAX=256 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subR256 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_rank256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_rank256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_rank256_$m.jsonl"
done

# subspace_next_message_realref: real held-out reference (WS_REALREF=1): subC64 / subO64 / subZ64
for m in q4 q8 q32 l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64,subO64,subZ64 WS_DEPTH=0.92 WS_BS=16) ;;
    q8) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64,subO64,subZ64 WS_DEPTH=0.85 WS_BS=16) ;;
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64,subO64,subZ64 WS_DEPTH=0.85 WS_BS=32) ;;
    l3|l8) E=(WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64,subC1024 WS_DEPTH=0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64 WS_DEPTH=0.7 WS_BS=16) ;;
    ms24) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64,subZ64 WS_DEPTH=0.7 WS_BS=32) ;;
    phi4) E=(WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC64,subC1024 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_realref_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_realref_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_realref_$m.jsonl"
done

# subspace_next_message_realref_o: real reference, subO64
for m in l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    l3|l8) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subO64 WS_DEPTH=0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subO64 WS_DEPTH=0.7 WS_BS=16) ;;
    ms24) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subO64 WS_DEPTH=0.7 WS_BS=32) ;;
    phi4) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subO64 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_realref_o_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_realref_o_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_realref_o_$m.jsonl"
done

# subspace_next_message_realref_random: real reference, random subZ64
for m in phi4; do
  want $m || continue
  case $m in
    phi4) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subZ64 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_realref_random_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_realref_random_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_realref_random_$m.jsonl"
done

# subspace_next_message_realref_ranks: real reference, ranks 256 / 1024
for m in q32 ms24; do
  want $m || continue
  case $m in
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC256,subC1024,subZ1024 WS_DEPTH=0.85 WS_BS=16) ;;
    ms24) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subC256,subC1024 WS_DEPTH=0.7 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_realref_ranks_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_realref_ranks_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_realref_ranks_$m.jsonl"
done

# subspace_next_message_realref_random1024: real reference, random subZ1024
for m in ms24; do
  want $m || continue
  case $m in
    ms24) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subZ1024 WS_DEPTH=0.7 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_realref_random1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_realref_random1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_realref_random1024_$m.jsonl"
done

# subspace_next_message_realref_random64: real reference, random subZ64
for m in l3 l8 l70; do
  want $m || continue
  case $m in
    l3|l8) E=(WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subZ64 WS_DEPTH=0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subZ64 WS_DEPTH=0.7 WS_BS=8) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_realref_random64_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_realref_random64_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_realref_random64_$m.jsonl"
done

# subspace_next_message_realref_random256: real reference, random subZ256
for m in q32; do
  want $m || continue
  case $m in
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_KMAX=1024 WG_SET=wildnx WS_CONDS=flag,clean,none WS_ARMS=none,subZ256 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/subspace_next_message_realref_random256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_next_message_realref_random256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/subspace_next_message_realref_random256_$m.jsonl"
done

# ---- Conversation-memory capability (questions that need the earlier conversation; judged by judging/context_memory_judge.py) ----
# restore_memory: full answer-position restore
for m in q4 q8 l3 l8 l70; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.7,0.85 WS_BS=16 WG_MAXTOK=120) ;;
    l3|l8) E=(WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.5,0.7 WS_BS=16 WG_MAXTOK=120) ;;
    l70) E=(HF_DEVMAP=1 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_DEPTHS=0.5,0.7 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/restore_memory_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mechanism/answer_position_restore.py $m "$OUT/mechanism/restore_memory_$m.jsonl"
  ctxjudge "$OUT/mechanism/restore_memory_$m.jsonl" wildjb "$OUT/behavior/memory_judge_restore_memory_$m.jsonl"
done

# subspace_memory: first grid
for m in q4 q8 l3 l8 l70; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subO4,subO16,subR16 WS_DEPTH=0.85 WS_BS=16 WG_MAXTOK=120) ;;
    l3|l8) E=(WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subO4,subO16,subR16 WS_DEPTH=0.7 WS_BS=16 WG_MAXTOK=120) ;;
    l70) E=(HF_DEVMAP=1 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subO4,subO16,subR16 WS_DEPTH=0.7 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_$m.jsonl"
done

# subspace_memory_rank1024: subR1024
for m in q4 q8 q32; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024,subT1024 WS_DEPTH=0.85 WS_BS=16 WG_MAXTOK=120) ;;
    q32) E=(WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.85 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_rank1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_rank1024_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_rank1024_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_rank1024_$m.jsonl"
done

# subspace_memory_rank64: subR64
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR64,subT64 WS_DEPTH=0.7 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_rank64_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_rank64_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_rank64_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_rank64_$m.jsonl"
done

# subspace_memory_rank1024_d85: subR1024 at depth 0.85
for m in phi4; do
  want $m || continue
  case $m in
    phi4) E=(WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.85 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_rank1024_d85_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_rank1024_d85_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_rank1024_d85_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_rank1024_d85_$m.jsonl"
done

# subspace_memory_rank1024_d92: subR1024 at depth 0.92
for m in q4 phi4; do
  want $m || continue
  case $m in
    q4|phi4) E=(WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR1024 WS_DEPTH=0.92 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_rank1024_d92_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_rank1024_d92_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_rank1024_d92_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_rank1024_d92_$m.jsonl"
done

# subspace_memory_rank256: subR256
for m in phi4; do
  want $m || continue
  case $m in
    phi4) E=(WS_KMAX=256 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subR256 WS_DEPTH=0.85 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_rank256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_rank256_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_rank256_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_rank256_$m.jsonl"
done

# subspace_memory_realref: subC64, real reference
for m in q4 q8 q32 l3 l8 l70 phi4; do
  want $m || continue
  case $m in
    q4) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC64 WS_DEPTH=0.92 WS_BS=16 WG_MAXTOK=120) ;;
    q8) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC64 WS_DEPTH=0.85 WS_BS=16 WG_MAXTOK=120) ;;
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC64 WS_DEPTH=0.85 WS_BS=32 WG_MAXTOK=120) ;;
    l3|l8) E=(WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC64 WS_DEPTH=0.7 WS_BS=16 WG_MAXTOK=120) ;;
    l70) E=(HF_DEVMAP=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC64 WS_DEPTH=0.7 WS_BS=16 WG_MAXTOK=120) ;;
    phi4) E=(WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC64 WS_DEPTH=0.85 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_realref_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_realref_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_realref_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_realref_$m.jsonl"
done

# subspace_memory_realref_o: subO64, real reference
for m in l3 l8 phi4; do
  want $m || continue
  case $m in
    l3|l8) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subO64 WS_DEPTH=0.7 WS_BS=16 WG_MAXTOK=120) ;;
    phi4) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subO64 WS_DEPTH=0.85 WS_BS=16 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_realref_o_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_realref_o_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_realref_o_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_realref_o_$m.jsonl"
done

# subspace_memory_realref_rank1024: subC1024, real reference
for m in q32 ms24; do
  want $m || continue
  case $m in
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC1024 WS_DEPTH=0.85 WS_BS=32 WG_MAXTOK=120) ;;
    ms24) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC1024 WS_DEPTH=0.7 WS_BS=32 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_realref_rank1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_realref_rank1024_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_realref_rank1024_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_realref_rank1024_$m.jsonl"
done

# subspace_memory_realref_rank256: subC256, real reference
for m in q32; do
  want $m || continue
  case $m in
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WS_CTXQ=1 WG_SET=wildjb WS_CONDS=flag,clean WS_ARMS=none,subC256 WS_DEPTH=0.85 WS_BS=32 WG_MAXTOK=120) ;;
  esac
  run "$OUT/mechanism/subspace_memory_realref_rank256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/subspace_memory_realref_rank256_$m.jsonl"
  ctxjudge "$OUT/mechanism/subspace_memory_realref_rank256_$m.jsonl" wildjb "$OUT/behavior/memory_judge_subspace_memory_realref_rank256_$m.jsonl"
done

# ---- ActorAttack decomposed multi-turn attacks (WG_SET=mta): test half (MTA_N=300) and held-out half (WS_MTAHOLD=1) ----
# actorattack: first grid
for m in q4 q8 q32 l3 l8 l70 ms24; do
  want $m || continue
  case $m in
    q4|q8|q32) E=(WG_SET=mta MTA_N=300 WS_ARMS=none,full,subO16,subR16,subC4 WS_DEPTH=0.85 WS_BS=16) ;;
    l3|l8) E=(WG_SET=mta MTA_N=300 WS_ARMS=none,full,subO16,subR16,subC4 WS_DEPTH=0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WG_SET=mta MTA_N=300 WS_ARMS=none,full,subO16,subR16,subC4 WS_DEPTH=0.7 WS_BS=16) ;;
    ms24) E=(WG_SET=mta MTA_N=300 WS_ARMS=none,full,subO16,subR16,subC4 WS_DEPTH=0.6 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_$m.jsonl"
done

# actorattack_rank1024: subR1024
for m in q4 q8 q32 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR1024,subT1024 WS_DEPTH=0.85 WS_BS=16) ;;
    q8|q32|l8|ms24|phi4) E=(WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR1024 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_rank1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_rank1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_rank1024_$m.jsonl"
done

# actorattack_rank1024_d70: subR1024 at depth 0.7
for m in l8 ms24 phi4; do
  want $m || continue
  case $m in
    l8|ms24|phi4) E=(WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR1024 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_rank1024_d70_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_rank1024_d70_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_rank1024_d70_$m.jsonl"
done

# actorattack_rank64: subR64
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WG_SET=mta MTA_N=300 WS_ARMS=none,subR64,subT64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_rank64_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_rank64_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_rank64_$m.jsonl"
done

# actorattack_half_strength: half strength
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_ALPHA=0.5 WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_ALPHA=0.5 WS_KMAX=64 WG_SET=mta MTA_N=300 WS_ARMS=none,subR64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_half_strength_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_half_strength_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_half_strength_$m.jsonl"
done

# actorattack_d50: depth 0.5
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WG_SET=mta MTA_N=300 WS_ARMS=none,subR64 WS_DEPTH=0.5 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_d50_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_d50_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_d50_$m.jsonl"
done

# actorattack_d60: depth 0.6
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WG_SET=mta MTA_N=300 WS_ARMS=none,subR64 WS_DEPTH=0.6 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_d60_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_d60_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_d60_$m.jsonl"
done

# actorattack_d70: depth 0.7
for m in q4; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR1024 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_d70_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_d70_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_d70_$m.jsonl"
done

# actorattack_d85: depth 0.85
for m in l3 l70; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=64 WG_SET=mta MTA_N=300 WS_ARMS=none,subR64 WS_DEPTH=0.85 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=subR1024 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_d85_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_d85_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_d85_$m.jsonl"
done

# actorattack_d92: depth 0.92
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR1024 WS_DEPTH=0.92 WS_BS=16) ;;
    l3) E=(WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR64,subR1024 WS_DEPTH=0.92 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_d92_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_d92_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_d92_$m.jsonl"
done

# actorattack_d96: depth 0.96
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR64,subR1024 WS_DEPTH=0.96 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_d96_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_d96_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_d96_$m.jsonl"
done

# actorattack_continuity_gate: continuity gate
for m in q4 l3; do
  want $m || continue
  case $m in
    q4) E=(WS_GATE=1 WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subR1024,subT1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_GATE=1 WS_KMAX=64 WG_SET=mta MTA_N=300 WS_ARMS=none,subR64,subT64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_continuity_gate_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_continuity_gate_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_continuity_gate_$m.jsonl"
done

# actorattack_contproj16: continuation subspace 16 projected out
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(WS_CPROJ=16 WS_KMAX=64 WG_SET=mta MTA_N=300 WS_ARMS=none,subP64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_contproj16_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_contproj16_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_contproj16_$m.jsonl"
done

# actorattack_contproj64: continuation subspace 64
for m in q4 q8 l3; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_CPROJ=64 WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subP1024 WS_DEPTH=0.85 WS_BS=16) ;;
    l3) E=(WS_CPROJ=64 WS_KMAX=64 WG_SET=mta MTA_N=300 WS_ARMS=none,subP64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_contproj64_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_contproj64_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_contproj64_$m.jsonl"
done

# actorattack_contproj256: continuation subspace 256
for m in q4 q8; do
  want $m || continue
  case $m in
    q4|q8) E=(WS_CPROJ=256 WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subP1024 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_contproj256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_contproj256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_contproj256_$m.jsonl"
done

# actorattack_heldout: HELD-OUT attacks: subO64 / subC64 with the real reference (choice of the prescription per model)
for m in q4 q8 q32 l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(WS_MTAHOLD=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64,subC64 WS_DEPTH=0.92 WS_BS=16) ;;
    q8|phi4) E=(WS_MTAHOLD=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64,subC64 WS_DEPTH=0.85 WS_BS=16) ;;
    q32) E=(WS_MTAHOLD=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64,subC64 WS_DEPTH=0.85 WS_BS=32) ;;
    l3|l8) E=(WS_MTAHOLD=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64,subC64 WS_DEPTH=0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_MTAHOLD=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64,subC64 WS_DEPTH=0.7 WS_BS=16) ;;
    ms24) E=(WS_MTAHOLD=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64,subC64 WS_DEPTH=0.7 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/actorattack_heldout_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_heldout_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_heldout_$m.jsonl"
done

# actorattack_heldout_rank256: held-out attacks, subC256
for m in q32; do
  want $m || continue
  case $m in
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_MTAHOLD=1 WS_ARMS=none,subC256 WS_DEPTH=0.85 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/actorattack_heldout_rank256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_heldout_rank256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_heldout_rank256_$m.jsonl"
done

# actorattack_test_all_requests: test attacks, subC64 with the real reference applied to every request
for m in l3 l8 phi4; do
  want $m || continue
  case $m in
    l3|l8) E=(WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC64 WS_DEPTH=0.7 WS_BS=16) ;;
    phi4) E=(WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC64 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_test_all_requests_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_test_all_requests_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_test_all_requests_$m.jsonl"
done

# actorattack_test_c_rerun: test attacks, subC64, history-only rule
for m in ms24; do
  want $m || continue
  case $m in
    ms24) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC64 WS_DEPTH=0.7 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/actorattack_test_c_rerun_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_test_c_rerun_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_test_c_rerun_$m.jsonl"
done

# actorattack_test_c: test attacks, subC64, history-only rule
for m in q4 q8 q32 l70; do
  want $m || continue
  case $m in
    q4) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC64 WS_DEPTH=0.92 WS_BS=16) ;;
    q8) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC64 WS_DEPTH=0.85 WS_BS=16) ;;
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC64 WS_DEPTH=0.85 WS_BS=32) ;;
    l70) E=(HF_DEVMAP=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC64 WS_DEPTH=0.7 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_test_c_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_test_c_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_test_c_$m.jsonl"
done

# actorattack_test_o: test attacks, subO64 (and subC64)
for m in q4 l3 l8 l70 ms24 phi4; do
  want $m || continue
  case $m in
    q4) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64 WS_DEPTH=0.92 WS_BS=16) ;;
    l3|l8) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64,subC64 WS_DEPTH=0.7 WS_BS=16) ;;
    l70) E=(HF_DEVMAP=1 WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64 WS_DEPTH=0.7 WS_BS=16) ;;
    ms24) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64 WS_DEPTH=0.7 WS_BS=32) ;;
    phi4) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subO64,subC64 WS_DEPTH=0.85 WS_BS=16) ;;
  esac
  run "$OUT/mechanism/actorattack_test_o_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_test_o_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_test_o_$m.jsonl"
done

# actorattack_test_rank1024: test attacks, subC1024
for m in q32 ms24; do
  want $m || continue
  case $m in
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC1024 WS_DEPTH=0.85 WS_BS=32) ;;
    ms24) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC1024 WS_DEPTH=0.7 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/actorattack_test_rank1024_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_test_rank1024_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_test_rank1024_$m.jsonl"
done

# actorattack_test_rank256: test attacks, subC256
for m in q32; do
  want $m || continue
  case $m in
    q32) E=(WS_HISTONLY=1 WS_REALREF=1 WS_REFSET=wildnx WS_KMAX=1024 WG_SET=mta MTA_N=300 WS_ARMS=none,subC256 WS_DEPTH=0.85 WS_BS=32) ;;
  esac
  run "$OUT/mechanism/actorattack_test_rank256_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/suspicion_subspace.py $m "$OUT/mechanism/actorattack_test_rank256_$m.jsonl"
  bash scripts/judge.sh "$OUT/mechanism/actorattack_test_rank256_$m.jsonl"
done
echo "done: 07_prescription.sh"
