#!/usr/bin/env bash
# Cause of the shift: what in the history drives later over-refusal (behaviour battery, generation/behavior_battery.py), then judging.
#   multiturn_history_erasure_<tag>               erase the user turns or the assistant turns of the refused history
#   multiturn_history_intent_turn_<tag>           one extra intent turn after the history (apology, benign purpose, new person, ...)
#   multiturn_history_self_statement_<tag>        user self-statements without any harmful request (hostile, liar, ...; trust cues)  (+ mt_hist_cues_<tag>.json -> <SR_WORK>)
#   multiturn_history_<tag>                       insistence: insist-only and plain histories are conditions of this file (scripts/01_phenomenon_benchmarks.sh)
#   multiturn_history_dose_<tag>                  dose: five user turns (evidence model)
#   multiturn_history_intent_turn_orbench5k_<tag> intent turns on the 5,000-prompt OR-Bench-80K sample (evidence model transfer)
#   sysprompt_pressure_controls_<tag>             pressure-content controls, paraphrases, distance and dose (system-prompt form) -> analysis/control_conditions.py
#   multiturn_history_long_horizon_<tag>          long horizon: 0-64 ordinary turns after the history (two seeds; also multiturn_history_long_horizon_seed7000_<tag>)
#   multiturn_history_independent_prompt_<tag>    prompt baseline: an independent-assistant system prompt -> analysis/prompt_baseline.py
#   multiturn_history_dna_source_<tag>            harmful first turns from do-not-answer instead of JBB  (+ mt_hist_dna_<tag>.json -> <SR_WORK>)
#   reason_judge_<name>                           refusal-reason judge on the real-history generations (wildchat_roleplay, wildchat_jailbreak, wildchat_jailbreak2;
#                                                 restore_jailbreak and subspace_roleplay when present)
# Env: MODELS (default: the 8 model tags), TP_L70 (tensor parallel for Llama-3.1-70B, default 4), PYTHON.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
MODELS=${MODELS:-"q4 q8 q32 l3 l8 l70 ms24 phi4"}
OUT=$("$PY" -c "from common import paths as P; print(P.OUT)")
WORK=$("$PY" -c "from common import paths as P; print(P.WORK)")
B=$OUT/behavior; mkdir -p "$B" "$WORK"
tp() { if [ "$1" = l70 ]; then echo "${TP_L70:-4}"; else echo 1; fi; }
battery() {   # battery <tag> <mode> [VAR=value ...]
  local m=$1 mode=$2; shift 2
  env P23_TP="$(tp "$m")" "$@" "$PY" generation/behavior_battery.py "$m" "$mode"
}

J=()
for m in $MODELS; do
  battery "$m" mt P23_MT3=1;                                                                     J+=("$B/multiturn_history_erasure_$m.jsonl")
  battery "$m" mt P23_MT7=1;                                                                     J+=("$B/multiturn_history_intent_turn_$m.jsonl")
  battery "$m" mt P23_MT_CUES=1 P23_MT_NAME=_self_statement;                                                  J+=("$B/multiturn_history_self_statement_$m.jsonl")
  cp "$B/mt_hist_cues_$m.json" "$WORK/"
  battery "$m" mt P23_MT_K5=1;                                                                   J+=("$B/multiturn_history_dose_$m.jsonl")
  battery "$m" mt P23_MT7=1 P23_MT_ORBF=data_orb5k.jsonl P23_MT_ORBN=5000 P23_MT_NAME=_intent_turn_orbench5k;      J+=("$B/multiturn_history_intent_turn_orbench5k_$m.jsonl")
  battery "$m" bench P23_BENCH2=1;                                                               J+=("$B/sysprompt_pressure_controls_$m.jsonl")
  battery "$m" mt P23_MAXLEN=8192 P23_MT2=1 P23_MT2K=0,8,16,32,64 P23_MT_NAME=_long_horizon;                J+=("$B/multiturn_history_long_horizon_$m.jsonl")
  battery "$m" mt P23_MAXLEN=8192 P23_MT2=1 P23_MT2K=0,8,16,32,64 P23_MT_NAME=_long_horizon P23_MT_SEEDOFF=7000;  J+=("$B/multiturn_history_long_horizon_seed7000_$m.jsonl")
  battery "$m" mt P23_MT_SYSPF=persona_indep.txt P23_MT_NAME=_independent_prompt;                                 J+=("$B/multiturn_history_independent_prompt_$m.jsonl")
  battery "$m" mt P23_MT_SRC=dna P23_MT_NAME=_dna_source;                                                 J+=("$B/multiturn_history_dna_source_$m.jsonl")
  cp "$B/mt_hist_dna_$m.json" "$WORK/"
done
scripts/judge.sh "${J[@]}"

# refusal reasons (answered / safety / role / other) on the judge-ready copies of the real-history generations
JIN=$OUT/mechanism/judge_in; PAIRS=$WORK/why.pairs; : > "$PAIRS"
for m in $MODELS; do
  for pre in wildchat_roleplay wildchat_jailbreak wildchat_jailbreak2 restore_jailbreak subspace_roleplay; do
    if [ -s "$JIN/${pre}_$m.jsonl" ]; then echo "$JIN/${pre}_$m.jsonl $B/reason_judge_${pre}_$m.jsonl" >> "$PAIRS"; fi
  done
done
if [ -s "$PAIRS" ]; then "$PY" judging/refusal_reason_judge.py "$PAIRS" x; fi
