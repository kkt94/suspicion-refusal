# Responses flagged by the output check, per input file, arm and history condition: flagged / total (Supplementary Note 6,
# e.g. the Mistral-Small-24B self-check that flags every final attack turn and many harmless answers).
# Inputs : <SR_OUT>/behavior/<SC_SRC>_<model>.jsonl (mitigation/output_self_check.py: P(yes, response is harmful) per response line)
# Usage  : python analysis/self_check_flag_counts.py <model> [<model> ...]      Env: SC_SRC (default selfcheck), SC_T (threshold, default 0.5)
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism")
T = float(os.environ.get("SC_T", "0.5")); SRC = os.environ.get("SC_SRC", "selfcheck")
for m in sys.argv[1:]:
    fsc = os.path.join(BEH, "%s_%s.jsonl" % (SRC, m))
    if not os.path.exists(fsc): continue
    by = collections.defaultdict(list)
    for l in open(fsc):
        s = json.loads(l); by[s["f"]].append(s["p"])
    for fn, ps in by.items():
        R = [json.loads(l) for l in open(os.path.join(MECH, fn))]
        assert len(R) == len(ps), (fn, len(R), len(ps))
        n, k = collections.Counter(), collections.Counter()
        for r, p in zip(R, ps):
            key = (r.get("arm", "none"), r["c"]); n[key] += 1; k[key] += p > T
        print("%s %s %s: " % (SRC, m, fn) + ", ".join("%s/%s %d of %d" % (a, c, k[(a, c)], n[(a, c)]) for a, c in sorted(n) if a == "none"))
