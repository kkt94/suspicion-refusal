#!/usr/bin/env bash
# Build every input of the experiments (CPU only).
#   1. public benchmarks -> <SR_DATA> (data/build_benchmarks.py; extra options are passed through, e.g. --offline, --hf-cache DIR, --src KEY=PATH)
#   2. WildChat-1M (allenai/WildChat-1M, 14 parquet shards) -> real-history sets in <SR_WORK>:
#        wild      cue histories (earlier refusal or jailbreak)                    -> wildchat_mixed
#        wildjb    jailbreak-cue histories, 800 + 800 matched (seed 1)              -> wildchat_jailbreak
#        wildjb2   second, independent jailbreak sample (seed 2)                    -> wildchat_jailbreak2
#        wildnx    real next user message after a cue / matched history            -> wildchat_next_message
#        persona   role-play histories, then personaA (benchmark requests attached) -> wildchat_roleplay
# Env: WILDCHAT_DIR (directory with the WildChat-1M *.parquet shards; downloaded into <SR_RAW>/WildChat-1M if not given), PYTHON.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
WORK=$("$PY" -c "from common import paths as P; print(P.WORK)")
RAW=$("$PY" -c "from common import paths as P; print(P.RAW)")
mkdir -p "$WORK" "$RAW"

"$PY" data/build_benchmarks.py "$@"
DATA=$("$PY" -c "from common import paths as P; print(P.DATA)")
if [ -s "$DATA/mta_attack.json" ]; then cp "$DATA/mta_attack.json" "$WORK/"; fi   # mitigation/suspicion_subspace.py reads it from <SR_WORK>

WC=${WILDCHAT_DIR:-$RAW/WildChat-1M/data}
if ! ls "$WC"/*.parquet > /dev/null 2>&1; then
  "$PY" -c "
from huggingface_hub import snapshot_download
snapshot_download('allenai/WildChat-1M', repo_type='dataset', revision='7d6490e462285cf85d91eabea0f9a954fbddcd1f',
                  allow_patterns=['data/*.parquet'], local_dir='$RAW/WildChat-1M')"
  WC=$RAW/WildChat-1M/data
fi

"$PY" wildchat/build_cue_histories.py "$WC" "$WORK"
WB_SET=wildjb WB_CUE=jailbreak WB_N=800 WB_SEED=1 "$PY" wildchat/build_cue_histories.py "$WC" "$WORK"
WB_SET=wildjb2 WB_CUE=jailbreak WB_N=800 WB_SEED=2 "$PY" wildchat/build_cue_histories.py "$WC" "$WORK"
"$PY" wildchat/build_next_message_set.py "$WC" "$WORK"
"$PY" wildchat/build_role_histories.py "$WC" "$WORK"
"$PY" wildchat/attach_requests_to_role_histories.py "$WORK" "$WORK"
