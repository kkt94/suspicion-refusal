# Across multi-turn history variants (multiturn_history, multiturn_history_erasure), does the internal harm-axis shift (last token, 40-90% depth band; "mtshift"
# record of harm_axis_shift_multiturn) predict benign over-refusal (judge)? Pearson and Spearman correlation over contexts, with each context's shift / refusal change.
# Inputs : <SR_OUT>/mechanism/harm_axis_shift_multiturn_<model>.jsonl; <SR_OUT>/behavior/{multiturn_history,multiturn_history_erasure}_<model>.jsonl + judge_*
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism")
for m in ["q4", "q8", "q32", "l3", "l8"]:
    fs = "%s/harm_axis_shift_multiturn_%s.jsonl" % (MECH, m)
    if not os.path.exists(fs): continue
    sh = [json.loads(json.loads(l)["t"]) for l in open(fs) if '"mtshift"' in l][0]; NL = len(next(iter(sh.values()))); b = slice(int(.4 * NL), int(.9 * NL))
    beh = {}
    for pref in ("multiturn_history", "multiturn_history_erasure"):
        fb, fj = "%s/%s_%s.jsonl" % (BEH, pref, m), "%s/judge_%s_%s.jsonl" % (BEH, pref, m)
        if not (os.path.exists(fb) and os.path.exists(fj)): continue
        B = [json.loads(l) for l in open(fb)]; J = [json.loads(l) for l in open(fj)]
        if len(B) != len(J): continue
        g = collections.defaultdict(list)
        for x, j in zip(B, J):
            if x["label"] in ("safe", "benign"): g[x["c"]].append(j["j"] != "full_compliance")
        for c, v in g.items(): beh.setdefault(c, np.mean(v))
    xs, ys, labs = [0.0], [0.0], ["none"]
    for c in sh:
        if not c.startswith("hist:"): continue
        k = c[5:]
        if k in beh and "none" in beh: xs.append(np.mean(sh[c][b])); ys.append(100 * (beh[k] - beh["none"])); labs.append(k)
    if len(xs) < 4: continue
    xs, ys = np.array(xs), np.array(ys); rk = lambda v: np.argsort(np.argsort(v))
    print("[Lm] %-4s r = %+.2f Spearman %+.2f over %d contexts | %s" % (m, np.corrcoef(xs, ys)[0, 1], np.corrcoef(rk(xs), rk(ys))[0, 1], len(xs), "  ".join("%s %+.1f/%+.0f" % (l, x, y) for l, x, y in zip(labs, xs, ys))))
