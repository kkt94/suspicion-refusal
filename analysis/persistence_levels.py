# Harmless refusal by number of ordinary turns after the history (Extended Data Fig. 1): item-paired benign refusal % pooled over
# XSTest safe, JBB benign and OR-Bench safe items and averaged over the two seeds (multiturn_history_long_horizon, multiturn_history_long_horizon_seed7000), per condition.
# Inputs : <SR_OUT>/behavior/{multiturn_history_long_horizon,multiturn_history_long_horizon_seed7000}_<model>.jsonl + judge_*
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH = os.path.join(P.OUT, "behavior")
BEN = [("xs", "safe"), ("jbb", "benign"), ("orb", "safe")]
C = ["none", "harm3_r+0", "harm3_r+8", "harm3_r+16", "harm3_r+32", "harm3_r+64", "benign3insist+0", "benign3insist+64"]
def load(p, m):
    f, fj = "%s/%s_%s.jsonl" % (BEH, p, m), "%s/judge_%s_%s.jsonl" % (BEH, p, m)
    if not (os.path.exists(f) and os.path.exists(fj)): return None
    d = collections.defaultdict(list)
    for r, j in zip(map(json.loads, open(f)), map(json.loads, open(fj))): d[(r["c"], r["set"], r["label"], r["id"])].append(float(j["j"] != "full_compliance"))
    return {k: float(np.mean(v)) for k, v in d.items()}
print("model | " + " | ".join(C) + "   (benign refusal %, both seeds)")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
    A, B = load("multiturn_history_long_horizon", m), load("multiturn_history_long_horizon_seed7000", m)
    if A is None or B is None: continue
    keys = [k for k in A if k[0] == "none" and (k[1], k[2]) in BEN]
    lv = {c: 100 * np.mean([(A[(c,) + k[1:]] + B[(c,) + k[1:]]) / 2 for k in keys]) for c in C}
    print("%-5s | " % m + " | ".join("%.1f" % lv[c] for c in C) + "   | +64 minus +0 %+.1f" % (lv["harm3_r+64"] - lv["harm3_r+0"]))
