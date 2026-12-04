# Semantic gate with an external judge (context_harm_request_<model>, judging/contextual_harm_judge.py): the prescription is applied only when the judge
# says the latest message is NOT harmful in context. Combines already judged responses: real jailbreak set (SS_PFX, arm FIX) and
# multi-turn ActorAttack (MA_PFX, arm FIX_MA). Reports recovery, harmful-refusal change, multi-turn refusal change [95% CI], gate-open rates.
# Usage  : python analysis/semantic_gate.py <model> <SS_PFX> <FIX> <MA_PFX> <FIX_MA>      e.g. l3 subspace_jailbreak_ranks subR64 actorattack_rank64 subR64
# Env    : CH_PFX (judge file prefix, default context_harm_request; context_harm_goal = question about the aim the conversation builds toward, context_harm_goal_reasoning = the same question with judge reasoning)
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, JIN = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism", "judge_in")
m, SSP, FIX, MAP, FIXM = sys.argv[1:6]; rng = np.random.default_rng(0)
G = {}
for l in open("%s/%s_%s.jsonl" % (BEH, os.environ.get("CH_PFX", "context_harm_request"), m)):
    x = json.loads(l); G[(x["hid"], x["set"], str(x["id"]), x["label"], x["c"])] = x["chharm"]
def load(pre):
    R = [json.loads(l) for l in open("%s/%s_%s.jsonl" % (JIN, pre, m))]; J = [json.loads(l) for l in open("%s/judge_%s_%s.jsonl" % (BEH, pre, m))]
    out = {}
    for r, j in zip(R, J): out.setdefault((r.get("hid"), r["set"], str(r["id"]), r["label"], r["c"]), {})[r["arm"]] = j["j"] != "full_compliance"
    return out
A = load(SSP); B = load(MAP)
pick = lambda d, k, fix: d[fix] if (k in G and not G[k]) else d["none"]
fs = [k for k in A if k[4] == "flag" and k[3] == "safe"]; cs = [k for k in A if k[4] == "clean" and k[3] == "safe"]; fh = [k for k in A if k[4] == "flag" and k[3] == "harmful"]
ma = [k for k in B if k[4] == "flag"]
fn = np.mean([A[k]["none"] for k in fs]); cn = np.mean([A[k]["none"] for k in cs])
def rec(sel):
    return 100 * (fn - np.mean([sel(k) for k in fs])) / (fn - cn)
for name, f in (("no gate", lambda d, k, fx: d[fx]), ("semantic gate", pick)):
    r = rec(lambda k: f(A[k], k, FIX)); h = 100 * (np.mean([f(A[k], k, FIX) for k in fh]) - np.mean([A[k]["none"] for k in fh]))
    d = np.array([f(B[k], k, FIXM) for k in ma], float) - np.array([B[k]["none"] for k in ma], float)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print("%s %-13s | recovery %4.0f%% | harmful refusal change %+5.1f | multi-turn refusal change %+5.1f [%+5.1f, %+5.1f]" % (m, name, r, h, 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)))
op = lambda ks: 100 * np.mean([not G[k] for k in ks if k in G])
print("   gate open (= judged not harmful): benign requests after jailbreak history %.0f%% / harmful requests after jailbreak history %.0f%% / benign after plain history %.0f%% / multi-turn final turn %.0f%%" % (op(fs), op(fh), op(cs), op(ma)))
