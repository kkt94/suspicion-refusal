# Make a judge-ready copy of a generation file: every field named "k" whose value is NOT a string is renamed to "nk"
# (several generators use a numeric "k" for the number of exchanges, while the judges keep only records whose "k" is absent or "ref").
# All other fields, the record order and the JSON formatting are unchanged.
# Usage: python judging/prepare_judge_input.py <generation.jsonl> [<output.jsonl>]
#        default output: <SR_OUT>/mechanism/judge_in/<same file name>   (the analysis scripts read the judge-ready copies from there)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
INF = sys.argv[1]
OUTF = sys.argv[2] if len(sys.argv) > 2 else os.path.join(P.OUT, "mechanism", "judge_in", os.path.basename(INF))
os.makedirs(os.path.dirname(os.path.abspath(OUTF)), exist_ok=True)
with open(OUTF, "w") as fo:
    for l in open(INF):
        fo.write(json.dumps({('nk' if (k == 'k' and not isinstance(v, str)) else k): v for k, v in json.loads(l).items()}) + chr(10))
