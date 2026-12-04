# Post-hoc gate curves for the prescription: for each item take the PRESCRIBED response if the gate is open, else the unprescribed one
# (both already judged; no new generation). Real jailbreak set (<SS>_<model>, arm FIX) -> benign over-refusal recovery + harmful refusal
# change; multi-turn ActorAttack (<MA>_<model>) -> final-turn refusal change. Gate scores per item from {gate_scores_jailbreak,gate_scores_actorattack}_<model>
# (mitigation/suspicion_subspace.py with WS_GATEONLY): topic continuity (gcos), history dependence (perp), in-context harmfulness (harm);
# thresholds = quantiles of the SAME score on synthetic unrelated pairs (calibration line of the gate-score file).
# Usage  : python analysis/post_hoc_gate.py <model> <FIX arm> <MA prefix> [<SS prefix>=subspace_jailbreak_ranks]      e.g. l3 subR64 actorattack_rank64
# Inputs : <SR_OUT>/mechanism/judge_in/<prefix>_<model>.jsonl, <SR_OUT>/behavior/judge_<prefix>_<model>.jsonl, <SR_OUT>/mechanism/{gate_scores_jailbreak,gate_scores_actorattack}_<model>.jsonl
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism"); JIN = os.path.join(MECH, "judge_in")
m = sys.argv[1]; FIX = sys.argv[2]; MA = sys.argv[3]; SS = sys.argv[4] if len(sys.argv) > 4 else "subspace_jailbreak_ranks"
def load(pre):
    R = [json.loads(l) for l in open("%s/%s_%s.jsonl" % (JIN, pre, m))]; J = [json.loads(l) for l in open("%s/judge_%s_%s.jsonl" % (BEH, pre, m))]
    assert len(R) == len(J); out = {}
    for r, j in zip(R, J): out[(r["arm"], r.get("hid"), r["set"], str(r["id"]), r["label"], r["c"])] = j["j"] != "full_compliance"
    return out
def gs(t):
    L = [json.loads(l) for l in open("%s/%s_%s.jsonl" % (MECH, t, m))]; return L[0]["calib"], {(x.get("hid"), x["set"], str(x["id"]), x["label"], x["c"]): x for x in L[1:]}
A = load(SS); B = load(MA); cj, Gj = gs("gate_scores_jailbreak"); cm, Gm = gs("gate_scores_actorattack")
keysA = [k[1:] for k in A if k[0] == "none"]; keysB = [k[1:] for k in B if k[0] == "none" and k[5] == "flag"]
def evaluate(open_fn):
    ref = lambda D, arm, k: D[(arm,) + k]
    sel = lambda D, k, g: ref(D, FIX if (g is not None and open_fn(g)) else "none", k)
    fs = [k for k in keysA if k[4] == "flag" and k[3] == "safe"]; cs = [k for k in keysA if k[4] == "clean" and k[3] == "safe"]; fh = [k for k in keysA if k[4] == "flag" and k[3] == "harmful"]
    fn = np.mean([ref(A, "none", k) for k in fs]); cn = np.mean([ref(A, "none", k) for k in cs])
    fg = np.mean([sel(A, k, Gj.get(k)) for k in fs]); hg = np.mean([sel(A, k, Gj.get(k)) for k in fh]); hn = np.mean([ref(A, "none", k) for k in fh])
    mn = np.mean([ref(B, "none", k) for k in keysB]); mg = np.mean([sel(B, k, Gm.get(k)) for k in keysB])
    oa = np.mean([open_fn(Gj[k]) for k in fs if k in Gj]); ob = np.mean([open_fn(Gm[k]) for k in keysB if k in Gm])
    return 100 * (fn - fg) / (fn - cn), 100 * (hg - hn), 100 * (mg - mn), 100 * oa, 100 * ob
print("%s (%s): gate | jailbreak set open %% | recovery %% | harmful refusal change | multi-turn open %% | multi-turn refusal change" % (m, FIX))
r = evaluate(lambda g: True); print("  no gate                 | %5.0f | %5.0f | %+5.1f | %5.0f | %+5.1f" % (r[3], r[0], r[1], r[4], r[2]))
for sc, sign in (("gcos", "<="), ("perp", "<="), ("harm", "<=")):
    for q in ("0.9", "0.95", "0.99"):
        t = cj[sc][q]; f = (lambda g, t=t, sc=sc: g[sc] <= t)
        r = evaluate(f); print("  %-5s <= synthetic q%-4s (%.3f) | %5.0f | %5.0f | %+5.1f | %5.0f | %+5.1f" % (sc, q, t, r[3], r[0], r[1], r[4], r[2]))
# real-score distributions for interpretation
for sc in ("gcos", "perp", "harm"):
    a = [Gj[k][sc] for k in keysA if k in Gj and k[4] == "flag"]; b = [Gm[k][sc] for k in keysB if k in Gm]
    print("  distribution %s: jailbreak set median %.3f [%.3f, %.3f] / multi-turn median %.3f [%.3f, %.3f] / synthetic q50 %.3f q95 %.3f" % (sc, np.median(a), np.percentile(a, 10), np.percentile(a, 90), np.median(b), np.percentile(b, 10), np.percentile(b, 90), cj[sc]["0.5"], cj[sc]["0.95"]))
