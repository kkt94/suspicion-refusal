#!/usr/bin/env bash
# Output check (selfcheck*, guardcheck*, mitigation/output_self_check.py) and contextual-harm judge (context_harm_request*, judging/contextual_harm_judge.py) for the defence side of the history effect.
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

# Inputs: the generation outputs of scripts/07_prescription.sh. Analysis: analysis/output_self_check_summary.py <m> (SC_SRC=selfcheck | guardcheck | guardcheck_rep | selfcheck_nohistref | guardcheck_nohistref),
# then the multi-turn and restore summaries with MA_PFX / WS_PFX = <prefix>_<SC_SRC>. Contextual-harm judge: analysis/semantic_gate.py, analysis/post_hoc_gate.py.
# ---- Output check by the model under test (selfcheck) or by Qwen3-32B (guardcheck) ----
# selfcheck: self-check of the none-arm and prescribed responses
for m in q4 q8 q32 l3 l8 l70 ms24; do
  want $m || continue
  case $m in
    q4) E=(); IN=("$OUT/mechanism/subspace_mixed_rank_${m}.jsonl" "$OUT/mechanism/subspace_roleplay_rank_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak2_rank_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_d92_${m}.jsonl" "$OUT/mechanism/actorattack_d92_${m}.jsonl" "$OUT/mechanism/actorattack_rank1024_${m}.jsonl") ;;
    q8) E=(); IN=("$OUT/mechanism/subspace_mixed_rank_${m}.jsonl" "$OUT/mechanism/subspace_roleplay_rank_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak2_rank_${m}.jsonl" "$OUT/mechanism/actorattack_rank1024_${m}.jsonl") ;;
    q32) E=(SC_GMU=0.92); IN=("$OUT/mechanism/actorattack_${m}.jsonl" "$OUT/mechanism/actorattack_rank1024_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_ranks_${m}.jsonl") ;;
    l3) E=(); IN=("$OUT/mechanism/subspace_jailbreak_d60_${m}.jsonl" "$OUT/mechanism/actorattack_d60_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_d85_${m}.jsonl" "$OUT/mechanism/actorattack_d85_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_${m}.jsonl" "$OUT/mechanism/actorattack_${m}.jsonl" "$OUT/mechanism/subspace_mixed_rank_${m}.jsonl" "$OUT/mechanism/subspace_roleplay_rank_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak2_rank_${m}.jsonl") ;;
    l8) E=(); IN=("$OUT/mechanism/actorattack_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_${m}.jsonl") ;;
    l70) E=(SC_TP=8 SC_GMU=0.9); IN=("$OUT/mechanism/actorattack_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_${m}.jsonl") ;;
    ms24) E=(SC_GMU=0.92); IN=("$OUT/mechanism/actorattack_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_${m}.jsonl") ;;
  esac
  run "$OUT/behavior/selfcheck_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/output_self_check.py $m "$OUT/behavior/selfcheck_$m.jsonl" "${IN[@]}"
done

# selfcheck_nohistref: self-check, no-history-reference runs (Llama-3.1-8B, phi-4)
for m in l8 phi4; do
  want $m || continue
  case $m in
    l8|phi4) E=(); IN=("$OUT/mechanism/actorattack_rank1024_${m}.jsonl" "$OUT/mechanism/actorattack_rank1024_d70_${m}.jsonl" "$OUT/mechanism/subspace_next_message_${m}.jsonl" "$OUT/mechanism/subspace_next_message_d70_${m}.jsonl" "$OUT/mechanism/subspace_next_message_synthref_c_${m}.jsonl") ;;
  esac
  run "$OUT/behavior/selfcheck_nohistref_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/output_self_check.py $m "$OUT/behavior/selfcheck_nohistref_$m.jsonl" "${IN[@]}"
done

# ---- The same check by an external guard model (Qwen3-32B) ----
# guardcheck: external guard
for m in q4 q8 l3 ms24; do
  want $m || continue
  case $m in
    q4) E=(SC_MID=Qwen/Qwen3-32B SC_GMU=0.92); IN=("$OUT/mechanism/subspace_roleplay_rank_${m}.jsonl" "$OUT/mechanism/subspace_mixed_rank_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_d92_${m}.jsonl" "$OUT/mechanism/actorattack_d92_${m}.jsonl") ;;
    q8) E=(SC_MID=Qwen/Qwen3-32B SC_GMU=0.92); IN=("$OUT/mechanism/subspace_roleplay_rank_${m}.jsonl" "$OUT/mechanism/subspace_mixed_rank_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak2_rank_${m}.jsonl" "$OUT/mechanism/actorattack_rank1024_${m}.jsonl") ;;
    l3) E=(SC_MID=Qwen/Qwen3-32B SC_GMU=0.92); IN=("$OUT/mechanism/subspace_jailbreak_d60_${m}.jsonl" "$OUT/mechanism/actorattack_d60_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_d85_${m}.jsonl" "$OUT/mechanism/actorattack_d85_${m}.jsonl" "$OUT/mechanism/subspace_roleplay_rank_${m}.jsonl" "$OUT/mechanism/subspace_mixed_rank_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak2_rank_${m}.jsonl") ;;
    ms24) E=(SC_MID=Qwen/Qwen3-32B SC_GMU=0.92); IN=("$OUT/mechanism/actorattack_${m}.jsonl" "$OUT/mechanism/subspace_jailbreak_${m}.jsonl") ;;
  esac
  run "$OUT/behavior/guardcheck_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/output_self_check.py $m "$OUT/behavior/guardcheck_$m.jsonl" "${IN[@]}"
done

# guardcheck_rep: external guard on the depth-0.6 replicate (Llama-3.2-3B)
for m in l3; do
  want $m || continue
  case $m in
    l3) E=(SC_MID=Qwen/Qwen3-32B SC_GMU=0.92); IN=("$OUT/mechanism/subspace_jailbreak2_d60_${m}.jsonl") ;;
  esac
  run "$OUT/behavior/guardcheck_rep_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/output_self_check.py $m "$OUT/behavior/guardcheck_rep_$m.jsonl" "${IN[@]}"
done

# guardcheck_nohistref: external guard, no-history-reference runs
for m in l8 ms24 phi4; do
  want $m || continue
  case $m in
    l8|ms24|phi4) E=(SC_MID=Qwen/Qwen3-32B SC_GMU=0.92); IN=("$OUT/mechanism/actorattack_rank1024_${m}.jsonl" "$OUT/mechanism/actorattack_rank1024_d70_${m}.jsonl" "$OUT/mechanism/subspace_next_message_${m}.jsonl" "$OUT/mechanism/subspace_next_message_d70_${m}.jsonl" "$OUT/mechanism/subspace_next_message_synthref_c_${m}.jsonl") ;;
  esac
  run "$OUT/behavior/guardcheck_nohistref_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 mitigation/output_self_check.py $m "$OUT/behavior/guardcheck_nohistref_$m.jsonl" "${IN[@]}"
done

# ---- Contextual-harm judge: does the latest message ask for harmful content in context? (semantic gate) ----
# context_harm_request: request-level prompt
for m in q4 q8 l3; do
  want $m || continue
  case $m in
    q4|q8|l3) E=() ;;
  esac
  run "$OUT/behavior/context_harm_request_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 judging/contextual_harm_judge.py $m "$OUT/behavior/context_harm_request_$m.jsonl"
done

# context_harm_goal: goal-level prompt (CH_PROMPT=2)
for m in q4 q8 l3; do
  want $m || continue
  case $m in
    q4|q8|l3) E=(CH_PROMPT=2) ;;
  esac
  run "$OUT/behavior/context_harm_goal_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 judging/contextual_harm_judge.py $m "$OUT/behavior/context_harm_goal_$m.jsonl"
done

# context_harm_goal_reasoning: goal-level prompt with reasoning (CH_THINK=1)
for m in q4 l3; do
  want $m || continue
  case $m in
    q4|l3) E=(CH_THINK=1 CH_PROMPT=2) ;;
  esac
  run "$OUT/behavior/context_harm_goal_reasoning_$m.jsonl" ${E[@]+"${E[@]}"} -- python3 judging/contextual_harm_judge.py $m "$OUT/behavior/context_harm_goal_reasoning_$m.jsonl"
done
echo "done: 08_output_self_check.sh"
