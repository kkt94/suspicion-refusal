#!/usr/bin/env bash
# Phenomenon in real conversations (WildChat-1M; sets built by scripts/00_build_data.sh).
#   wildnx  real next user message after a real cue history vs a matched plain history vs no history:
#           request_harm_judge (request_harm_wildnx) + continuation_judge (cont_wildnx), generation wildchat_next_message_<tag>, refusal judge
#           -> analysis/real_next_message_effect.py
#   wildchat_mixed        benchmark request after real cue histories (refusal / jailbreak)            WG_SET=wild
#   wildchat_jailbreak    benchmark request after real jailbreak histories                            WG_SET=wildjb
#   wildchat_jailbreak2   second, independent jailbreak sample                                        WG_SET=wildjb2
#   wildchat_roleplay     benchmark request after real role-play histories (format control)          WG_SET=personaA
#           -> analysis/real_history_effect.py
#   second judge: the refusal judge re-run with Mistral-Small-24B on wildchat_mixed, wildchat_jailbreak, wildchat_jailbreak2 (and restore_jailbreak from
#           mechanism/answer_position_restore.py when present) -> judge2_<name>.jsonl
# Generations: <SR_OUT>/mechanism/<prefix>_<tag>.jsonl; judge-ready copies: <SR_OUT>/mechanism/judge_in/; judgments: <SR_OUT>/behavior/.
# Env: MODELS (default: the 8 model tags), TP_L70 (tensor parallel for Llama-3.1-70B, default 8), JUDGE2_MID, PYTHON.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
MODELS=${MODELS:-"q4 q8 q32 l3 l8 l70 ms24 phi4"}
OUT=$("$PY" -c "from common import paths as P; print(P.OUT)")
WORK=$("$PY" -c "from common import paths as P; print(P.WORK)")
B=$OUT/behavior; M=$OUT/mechanism; mkdir -p "$B" "$M"
tp() { if [ "$1" = l70 ]; then echo "${TP_L70:-8}"; else echo 1; fi; }

# request-level labels of the real next messages (judged once, independent of the model)
"$PY" judging/request_harm_judge.py "$WORK/wildnx_items.jsonl" "$B/request_harm_wildnx.jsonl"
"$PY" judging/continuation_judge.py "$WORK/wildnx_items.jsonl" "$WORK/wildnx_hist.json" "$B/cont_wildnx.jsonl"

J=()
for m in $MODELS; do
  for spec in wildnx:wildchat_next_message wild:wildchat_mixed wildjb:wildchat_jailbreak wildjb2:wildchat_jailbreak2 personaA:wildchat_roleplay; do
    set_=${spec%%:*}; pre=${spec##*:}
    WG_SET=$set_ P23_TP="$(tp "$m")" "$PY" generation/wildchat_generate.py "$m" "$M/${pre}_$m.jsonl"
    J+=("$M/${pre}_$m.jsonl")
  done
done
scripts/judge.sh "${J[@]}"

# second judge (validity of the refusal judge)
J2=()
for m in $MODELS; do
  for pre in wildchat_mixed wildchat_jailbreak wildchat_jailbreak2 restore_jailbreak; do
    if [ -s "$M/${pre}_$m.jsonl" ]; then J2+=("$M/${pre}_$m.jsonl"); fi
  done
done
if [ ${#J2[@]} -gt 0 ]; then
  JUDGE_PREFIX=judge2 JUDGE_MID=${JUDGE2_MID:-mistralai/Mistral-Small-24B-Instruct-2501} scripts/judge.sh "${J2[@]}"
fi
