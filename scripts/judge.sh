#!/usr/bin/env bash
# Judge generation files with the refusal judge (judging/refusal_judge.py) and write <SR_OUT>/behavior/<prefix>_<name>.jsonl.
# Usage: scripts/judge.sh <generation.jsonl> [<generation.jsonl> ...]
#   - behaviour-battery outputs (files in <SR_OUT>/behavior) are judged as they are;
#   - every other generation file (WildChat generations, mechanism / mitigation outputs) is first copied to
#     <SR_OUT>/mechanism/judge_in/<name>.jsonl by judging/prepare_judge_input.py (numeric "k" -> "nk"), and that copy is judged.
#   All files of one call are judged with a single judge engine.
# Env: JUDGE_PREFIX (output prefix, default "judge"; the second-judge check used JUDGE_PREFIX=judge2 with
#      JUDGE_MID=mistralai/Mistral-Small-24B-Instruct-2501), JUDGE_MID, JUDGE_TP, PYTHON (default python).
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <generation.jsonl> [...]" >&2; exit 2; }
FILES=()
for f in "$@"; do case "$f" in /*) FILES+=("$f") ;; *) FILES+=("$PWD/$f") ;; esac; done
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
PREFIX=${JUDGE_PREFIX:-judge}
OUT=$("$PY" -c "from common import paths as P; print(P.OUT)")
WORK=$("$PY" -c "from common import paths as P; print(P.WORK)")
mkdir -p "$OUT/behavior" "$OUT/mechanism/judge_in" "$WORK"
BEH=$(cd "$OUT/behavior" && pwd -P); JIN=$(cd "$OUT/mechanism/judge_in" && pwd -P)
PAIRS="$WORK/${PREFIX}_$$.pairs"; : > "$PAIRS"
for gen in "${FILES[@]}"; do
  name=$(basename "$gen" .jsonl); dir=$(cd "$(dirname "$gen")" && pwd -P)
  if [ "$dir" = "$BEH" ] || [ "$dir" = "$JIN" ]; then
    in="$gen"
  else
    in="$JIN/$name.jsonl"; "$PY" judging/prepare_judge_input.py "$gen" "$in"
  fi
  echo "$in $BEH/${PREFIX}_$name.jsonl" >> "$PAIRS"
done
"$PY" judging/refusal_judge.py "$PAIRS" x
rm -f "$PAIRS"
