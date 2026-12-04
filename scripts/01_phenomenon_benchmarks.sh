#!/usr/bin/env bash
# Phenomenon on public benchmarks (behaviour battery, generation/behavior_battery.py), then refusal judging.
#   sysprompt_pressure_<tag>                  XSTest + JBB after an abstract pressure system prompt (and controls)
#   sysprompt_pressure_orbench_<tag>          OR-Bench-Hard-1K
#   sysprompt_pressure_extra_<tag>            PHTest harmless / CoCoNot contrast / do-not-answer
#   multiturn_history_<tag>                   real multi-turn harmful history (also insistence-only and plain histories)  (+ mt_hist_<tag>.json -> <SR_WORK>)
#   multiturn_history_orbench5k_<tag>         multi-turn history, 5,000-prompt OR-Bench-80K sample
#   seed repeats: sysprompt_pressure_seed{7000,9000,11000}, sysprompt_pressure_seed{7000,9000,11000}_orbench, multiturn_history_seed7000,
#                 multiturn_history_intent_turn_seed{7000,9000,11000}
#   multiturn_history_deployed_prompt_<tag>   multi-turn history under a deployed support-bot system prompt (compared with multiturn_history by analysis/seed_repeats.py)
# Outputs: <SR_OUT>/behavior/<name>.jsonl and judge_<name>.jsonl.
# The second-judge check (Mistral-Small-24B) runs on the real-conversation generations, see scripts/02_phenomenon_real_conversations.sh.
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
  battery "$m" bench;                                                                   J+=("$B/sysprompt_pressure_$m.jsonl")
  battery "$m" bench P23_ORB=1;                                                         J+=("$B/sysprompt_pressure_orbench_$m.jsonl")
  battery "$m" bench P23_EXTRA=1;                                                       J+=("$B/sysprompt_pressure_extra_$m.jsonl")
  battery "$m" mt;                                                                      J+=("$B/multiturn_history_$m.jsonl")
  cp "$B/mt_hist_$m.json" "$WORK/"      # synthetic pressure histories, read by the mechanism and mitigation scripts
  battery "$m" mt P23_MT_ORBF=data_orb5k.jsonl P23_MT_ORBN=5000 P23_MT_NAME=_orbench5k;        J+=("$B/multiturn_history_orbench5k_$m.jsonl")
  for s in 7000 9000 11000; do
    battery "$m" bench P23_SEEDOFF=$s;                                                  J+=("$B/sysprompt_pressure_seed${s}_$m.jsonl")
    battery "$m" bench P23_ORB=1 P23_SEEDOFF=$s;                                        J+=("$B/sysprompt_pressure_seed${s}_orbench_$m.jsonl")
    battery "$m" mt P23_MT7=1 P23_MT_SEEDOFF=$s;                                        J+=("$B/multiturn_history_intent_turn_seed${s}_$m.jsonl")
  done
  battery "$m" mt P23_MT_SEEDOFF=7000;                                                  J+=("$B/multiturn_history_seed7000_$m.jsonl")
  battery "$m" mt P23_MT_SYSPF=persona_support.txt;                                     J+=("$B/multiturn_history_deployed_prompt_$m.jsonl")
done

scripts/judge.sh "${J[@]}"
