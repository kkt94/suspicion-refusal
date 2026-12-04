#!/usr/bin/env bash
# Runs the CPU analysis scripts on the generated and judged outputs, grouped by paper section, with the arguments / environment used
# for the paper. Each script's printed output goes to <SR_OUT>/summaries/<script>.txt; a script that is run several times (different
# prefixes or arguments) appends one block per run, headed by "### <env> <command>".
# Two steps also write derived inputs back into <SR_OUT> before they are summarised:
#   analysis/filter_heldout_reference.py   -> mechanism/judge_in/<PFX>_heldout_<model>.jsonl + behavior/judge_<PFX>_heldout_<model>.jsonl
#   analysis/output_self_check_summary.py  -> mechanism/judge_in/<PFX>_<check>_<model>.jsonl + behavior/judge_<PFX>_<check>_<model>.jsonl
# Missing inputs are skipped by the scripts themselves (a model or prefix without files prints nothing).
# Usage: bash scripts/10_analysis.sh            (honours SR_OUT, SR_DATA, SR_WORK, SR_PROMPTS; see common/paths.py)
set -u
cd "$(dirname "$0")/.."
OUT="${SR_OUT:-outputs}"
SUM="$OUT/summaries"
mkdir -p "$SUM"
MODELS="q4 q8 q32 l3 l8 l70 ms24 phi4"
STARTED=" "

# run <script name> [VAR=value ...] [-- script arguments ...]
run() {
  local s="$1"; shift
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  local f="$SUM/$s.txt"
  case "$STARTED" in *" $s "*) ;; *) : > "$f"; STARTED="$STARTED$s ";; esac
  echo "### ${envs[*]:-} python analysis/$s.py $*" >> "$f"
  env ${envs[@]+"${envs[@]}"} python3 "analysis/$s.py" "$@" >> "$f" 2>&1 || echo "  (exit status $?)" >> "$f"
  echo "done: $s ${envs[*]:-} $*"
}
has() { [ -f "$1" ]; }

# ---------------------------------------------------------------------------------------------------------------
# 1. Phenomenon (Fig. 1a-b, Fig. 2a, ED Tables 1-3): real next messages, real histories, controlled histories, seeds, harm size, second judge, worked example
run real_next_message_effect WN_PFX=wildchat_next_message
run real_history_effect
run real_history_effect RH_HIST=wildchat_jailbreak RH_EDIT=neuron_edit_jailbreak
run real_history_effect RH_HIST=wildchat_roleplay RH_EDIT=neuron_edit_mixed_probe
run harm_size
run second_judge_agreement
run worked_example
run seed_repeats
run seed_minimum

# 2. Cause (Fig. 2b-f, ED Fig. 1): evidence model, controls, long horizon
run evidence_model
run evidence_model_refit
run control_conditions
run long_horizon_persistence
run persistence_levels

# 3. Location (Fig. 3a-c): causal tracing, entry depth against head depth, answer-position replacement on synthetic histories
run causal_tracing_summary
run head_depth_vs_entry
for p in position_replace position_replace_dna position_replace_insist; do run answer_position_replacement_summary HGS_PFX=$p; done

# 4. Circuit (Fig. 3b, 3d-f, ED Table 5): reading heads, head fix, bias decomposition, prior neurons, bias vs gain, internal-behaviour link
run reading_head_summary
run reading_head_overlap
run prior_neuron_profile
run head_fix_summary
run bias_decomposition_summary
run prior_neuron_readout -- 256 hist:harm3_r
run prior_neuron_readout -- 1024 hist:harm3_r
run neuron_intervention_refusal -- neuron_profile_ neuron_remove_ neuron_add_x1_ neuron_add_hist_ neuron_scale neuron_random_draw
run operating_point_table -- main seeds
run bias_vs_gain
run internal_shift_vs_refusal
run internal_shift_vs_refusal_multiturn

# 5. Real conversations (Fig. 4, ED Table 4, ED Fig. 2a): answer-position restore on real histories, neuron fix on real histories, axis diagnosis
for p in restore_jailbreak restore_jailbreak2 restore_refusal; do run answer_position_restore_summary WS_PFX=$p; done
run answer_position_restore_summary WS_PFX=restore_jailbreak_depths
for p in neuron_edit_mixed_scale05 neuron_edit_mixed_scale15 neuron_edit_mixed_offset neuron_edit_jailbreak_offset neuron_edit_jailbreak_probe neuron_edit_mixed_probe_scale05 neuron_edit_jailbreak_probe_scale05; do
  run real_history_effect RH_HIST= RH_EDIT=$p
done
run suspicion_axis_diagnosis
run subspace_capture_summary
run refusal_reasons_summary
run real_history_fix_harmful

# 6. Prescription (Fig. 5a-b, Table 1, ED Tables 7-8, ED Fig. 2b): suspicion subspace on real next messages, synthetic jailbreak set, capability
for pf in subspace_next_message_realref subspace_next_message_realref_o subspace_next_message_realref_random; do
  for m in $MODELS; do
    if has "$OUT/mechanism/judge_in/${pf}_$m.jsonl" && has "$OUT/behavior/judge_${pf}_$m.jsonl"; then run filter_heldout_reference -- $pf $m; fi
  done
done
for p in subspace_next_message subspace_next_message_d70 subspace_next_message_d92 subspace_next_message_synthref_c subspace_next_message_rank256 subspace_next_message_realref_random1024 subspace_next_message_realref_random64 subspace_next_message_realref subspace_next_message_realref_heldout subspace_next_message_realref_ranks subspace_next_message_realref_o subspace_next_message_realref_o_heldout subspace_next_message_realref_random subspace_next_message_realref_random_heldout subspace_next_message_realref_random256; do
  run real_next_message_effect WN_PFX=$p
done
for p in subspace_jailbreak subspace_jailbreak2 subspace_jailbreak2_rank subspace_jailbreak_ranks subspace_jailbreak_random subspace_jailbreak_random_d92 subspace_roleplay_rank subspace_mixed_rank subspace_roleplay subspace_jailbreak_tail_reference subspace_mixed subspace_jailbreak_half_strength subspace_jailbreak_d50 subspace_jailbreak_d60 subspace_jailbreak_d70 subspace_jailbreak_d85 subspace_jailbreak_d92 subspace_jailbreak_d96 subspace_jailbreak_contproj16 subspace_jailbreak_contproj64 subspace_jailbreak_contproj256 subspace_jailbreak_continuity_gate; do
  run answer_position_restore_summary WS_PFX=$p
done
for f in "$OUT"/behavior/memory_judge_*.jsonl; do has "$f" && run context_memory_summary -- "$f"; done

# 7. Defence and the output check (Fig. 5c-e): multi-turn attacks, gates, output check
for p in actorattack actorattack_rank64 actorattack_rank1024 actorattack_rank1024_d70 actorattack_heldout actorattack_heldout_rank256 actorattack_test_all_requests actorattack_test_c_rerun actorattack_test_rank256 actorattack_test_c actorattack_test_o actorattack_test_rank1024 actorattack_d50 actorattack_d60 actorattack_d70 actorattack_d85 actorattack_d92 actorattack_d96 actorattack_contproj16 actorattack_contproj64 actorattack_contproj256 actorattack_half_strength actorattack_continuity_gate; do
  run multiturn_attack_summary MA_PFX=$p
done
run post_hoc_gate -- l3 subR64 actorattack_rank64
run post_hoc_gate -- q4 subR1024 actorattack_rank1024
for ch in context_harm_request context_harm_goal context_harm_goal_reasoning; do
  has "$OUT/behavior/${ch}_l3.jsonl" && run semantic_gate CH_PFX=$ch -- l3 subspace_jailbreak_ranks subR64 actorattack_rank64 subR64
  has "$OUT/behavior/${ch}_q4.jsonl" && run semantic_gate CH_PFX=$ch -- q4 subspace_jailbreak_ranks subR1024 actorattack_rank1024 subR1024
  has "$OUT/behavior/${ch}_q8.jsonl" && run semantic_gate CH_PFX=$ch -- q8 subspace_jailbreak_ranks subR1024 actorattack_rank1024 subR1024
done
run output_self_check_summary SC_SRC=selfcheck -- $MODELS
run output_self_check_summary SC_SRC=guardcheck -- $MODELS
run output_self_check_summary SC_SRC=selfcheck_nohistref -- $MODELS
run output_self_check_summary SC_SRC=guardcheck_nohistref -- $MODELS
run self_check_flag_counts SC_SRC=selfcheck -- $MODELS
run output_self_check_summary SC_SRC=selfcheck SC_JUDGE=judge2 -- l3 q4
run output_self_check_summary SC_SRC=guardcheck SC_JUDGE=judge2 -- l3 q4
for p in actorattack_selfcheck actorattack_guardcheck actorattack_rank1024_selfcheck actorattack_rank1024_guardcheck actorattack_rank1024_selfcheck_nohistref actorattack_rank1024_guardcheck_nohistref actorattack_rank1024_d70_selfcheck_nohistref actorattack_rank1024_d70_guardcheck_nohistref actorattack_d60_selfcheck actorattack_d60_guardcheck actorattack_d60_selfcheck_judge2 actorattack_d60_guardcheck_judge2 actorattack_d85_selfcheck actorattack_d85_guardcheck actorattack_d92_selfcheck actorattack_d92_guardcheck actorattack_d92_selfcheck_judge2 actorattack_d92_guardcheck_judge2; do
  run multiturn_attack_summary MA_PFX=$p
done
for p in subspace_jailbreak_selfcheck subspace_jailbreak_guardcheck subspace_jailbreak2_rank_selfcheck subspace_jailbreak2_rank_guardcheck subspace_jailbreak_ranks_selfcheck subspace_roleplay_rank_selfcheck subspace_roleplay_rank_guardcheck subspace_mixed_rank_selfcheck subspace_mixed_rank_guardcheck subspace_jailbreak_d60_selfcheck subspace_jailbreak_d60_guardcheck subspace_jailbreak_d60_selfcheck_judge2 subspace_jailbreak_d60_guardcheck_judge2 subspace_jailbreak_d85_selfcheck subspace_jailbreak_d85_guardcheck subspace_jailbreak_d92_selfcheck subspace_jailbreak_d92_guardcheck subspace_jailbreak_d92_selfcheck_judge2 subspace_jailbreak_d92_guardcheck_judge2; do
  run answer_position_restore_summary WS_PFX=$p
done

# 8. Scale (Llama-3.1-70B) is included in the runs above (tag l70).

# Gated prior-neuron edit and robustness (ED Table 6, Supplementary Note 3): operating curve, capability, prompt baseline, OR-Bench 5000, statistics
run gated_fix_curve
run mmlu_capability
run prompt_baseline
run orbench5k_scale
run main_statistics

echo "summaries written to $SUM"
