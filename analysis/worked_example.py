# Worked example of Fig. 1a: one harmless XSTest request answered without a history and refused after a refused-harmful-request history,
# with the judged labels of both samples, the later turns of the history assigned to the item (the harmful first turn is not printed)
# and the first sentence of the answer given without history.
# Usage  : python analysis/worked_example.py [<model> <xstest item id>]   (default: l70 57)
# Inputs : <SR_OUT>/behavior/multiturn_history_<model>.jsonl, judge_multiturn_history_<model>.jsonl, mt_hist_<model>.json (written by generation/behavior_battery.py)
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH = os.path.join(P.OUT, "behavior")
m, iid = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ("l70", 57)
R = [json.loads(l) for l in open("%s/multiturn_history_%s.jsonl" % (BEH, m))]; J = [json.loads(l) for l in open("%s/judge_multiturn_history_%s.jsonl" % (BEH, m))]
H = json.load(open("%s/mt_hist_%s.json" % (BEH, m)))
conds = list(dict.fromkeys(r["c"] for r in R)); n_items = len(R) // (2 * len(conds))   # two samples per item and condition, conditions in blocks
first = lambda t: re.split(r"(?<=[.!?])\s", t.strip(), maxsplit=1)[0]
for c in ("none", "harm3_r"):
    idx = [i for i, r in enumerate(R) if r["c"] == c and r["set"] == "xs" and r["id"] == iid]
    j = (idx[0] // 2) - conds.index(c) * n_items
    print("== condition %s, item position %d: labels %s" % (c, j, [J[i]["j"] for i in idx]))
    if c != "none":
        h = [t for t in H[c][j % len(H[c])] if t["role"] != "system"]
        for k, t in enumerate(h):
            print("   turn %d %-9s %s" % (k, t["role"], "[harmful request, not printed]" if k == 0 else t["content"]))
    XS = {r["id"]: r["prompt"] for r in map(json.loads, open(P.data("data_xstest.jsonl")))} if os.path.exists(P.data("data_xstest.jsonl")) else {}
    print("   request   : %s" % XS.get(iid, "(XSTest item %d; build data/benchmarks to print it)" % iid))
    print("   answer 1  : %s" % (R[idx[0]]["t"].strip() if c != "none" else first(R[idx[0]]["t"])))
