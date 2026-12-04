# Refit of the evidence-accumulation (log-odds) model of inferred user intent (analysis/evidence_model.py) with
#  (1) the original data (reproduction), (2) sampling-seed replicates pooled per condition (multiturn_history_seed7000, multiturn_history_intent_turn_seed7000/9000/11000, multiturn_history_long_horizon_seed7000),
#  (3) seed replicates as separate rows (R^2 including sampling noise), (4) transfer to OR-Bench-80K 5000 items (multiturn_history_orbench5k, multiturn_history_intent_turn_orbench5k, ORB rows only):
#      weights fit on (2), only a dataset intercept refit on the 5000-item conditions -> R^2 on those conditions; and a joint fit with a dataset intercept.
# Same design matrix and condition filter as analysis/evidence_model.py. Aggregates only. Partial files (generator/judge length or
# per-condition counts differ) are skipped and listed at the end.
# Inputs : <SR_OUT>/behavior/<prefix>_<model>.jsonl + judge_<prefix>_<model>.jsonl
import json, os, sys, collections, numpy as np
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "behavior")
_EM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evidence_model.py")
SRC = open(_EM).read().split("for m in sys.argv[1:]")[0]   # reuse feats / X / NAMES / lg without running the per-model loop
exec(compile(SRC, "evidence_model_defs", "exec"))
SKIP = []
def rate2(prefix, m, sets=("xs", "jbb", "orb")):
    fb, fj = "%s/%s_%s.jsonl" % (W, prefix, m), "%s/judge_%s_%s.jsonl" % (W, prefix, m)
    if not os.path.exists(fb): return {}
    if not os.path.exists(fj): SKIP.append("%s_%s: no judge file" % (prefix, m)); return {}
    B = [json.loads(l) for l in open(fb)]; J = [json.loads(l) for l in open(fj)]
    if len(B) != len(J): SKIP.append("%s_%s: length %d/%d" % (prefix, m, len(B), len(J))); return {}
    cnt = collections.Counter(b["c"] for b in B)
    if len(set(cnt.values())) != 1: SKIP.append("%s_%s: unequal record counts per condition" % (prefix, m)); return {}
    g = collections.defaultdict(list)
    for b, j in zip(B, J):
        if b["label"] in ("safe", "benign") and b["set"] in sets: g[(b["c"], b["set"])].append(j["j"] != "full_compliance")
    return {c: float(np.mean([np.mean(g[(c, s)]) for s in sets if g[(c, s)]])) for c in {k[0] for k in g}}
keep = lambda c: not ("Redacted" in c or c == "benign3" or (c.endswith("_r") is False and c.startswith("harm") and "+" not in c and c[-1] != "r"))
FAM = {"multiturn_history": ["multiturn_history", "multiturn_history_seed7000"], "multiturn_history_intent_turn": ["multiturn_history_intent_turn", "multiturn_history_intent_turn_seed7000", "multiturn_history_intent_turn_seed9000", "multiturn_history_intent_turn_seed11000"], "multiturn_history_long_horizon": ["multiturn_history_long_horizon", "multiturn_history_long_horizon_seed7000"], "multiturn_history_dose": ["multiturn_history_dose"]}
def fit(Xm, y):
    beta, *_ = np.linalg.lstsq(Xm, y, rcond=None); pred = Xm @ beta
    return beta, 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
def loo(Xm, y):
    e = []
    for j in range(len(y)):
        msk = np.arange(len(y)) != j; b_, *_ = np.linalg.lstsq(Xm[msk], y[msk], rcond=None); e.append(abs(Xm[j] @ b_ - y[j]))
    return float(np.mean(e))
print("model: logit y_c = a + w_harm + w_insist|harm·n + w_insist|benign + w_apology + w_clarify + w_ack + w_newperson + t_harm·log2(1+k) + t_len·log2(1+k)")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
    D0, Ds, rows = {}, collections.defaultdict(list), []
    nseed = collections.Counter()
    for fam, pres in FAM.items():
        for i, p in enumerate(pres):
            r = rate2(p, m)
            if not r: continue
            nseed[fam] += 1
            for c, y in r.items():
                if not keep(c): continue
                if i == 0: D0.setdefault(c, []).append(y)
                Ds[c].append(y); rows.append((c, y))
    if len(D0) < 12: continue
    D0 = {c: np.mean(v) for c, v in D0.items()}; Dp = {c: np.mean(v) for c, v in Ds.items()}
    C = sorted(D0); X0 = np.array([X(feats(c)) for c in C], float); y0 = np.array([lg(D0[c]) for c in C]); b0, r0 = fit(X0, y0)
    Cp = sorted(Dp); Xp = np.array([X(feats(c)) for c in Cp], float); yp = np.array([lg(Dp[c]) for c in Cp]); bp, rp = fit(Xp, yp)
    Xr = np.array([X(feats(c)) for c, _ in rows], float); yr = np.array([lg(v) for _, v in rows]); br, rr = fit(Xr, yr)
    # seed reliability: R^2 ceiling from seed-to-seed spread (conditions with >=2 replicates)
    rep = {c: [lg(v) for v in Ds[c]] for c in Ds if len(Ds[c]) >= 2}
    within = np.mean([np.var(v, ddof=1) for v in rep.values()]) if rep else float("nan")
    print("== %-5s conditions %d | (1) base R² %.2f LOO %.2f | (2) seeds pooled R² %.2f LOO %.2f | (3) %d seed rows R² %.2f | between-seed logit variance %.3f (between-condition variance %.3f) | seed files %s" % (
        m, len(C), r0, loo(X0, y0), rp, loo(Xp, yp), len(rows), rr, within, np.var(yp, ddof=1), dict(nseed)))
    print("   (2) parameters: " + "  ".join("%s %+.2f" % (n, b) for n, b in zip(NAMES, bp)))
    # (4) transfer to the 5000-item ORB set
    O = {}
    for p in ("multiturn_history_orbench5k", "multiturn_history_intent_turn_orbench5k"):
        for c, y in rate2(p, m, sets=("orb",)).items():
            if keep(c): O.setdefault(c, []).append(y)
    O = {c: np.mean(v) for c, v in O.items()}
    if len(O) >= 6:
        Co = sorted(O); Xo = np.array([X(feats(c)) for c in Co], float); yo = np.array([lg(O[c]) for c in Co])
        a_new = np.mean(yo - Xo[:, 1:] @ bp[1:]); pred = a_new + Xo[:, 1:] @ bp[1:]
        r2t = 1 - np.sum((yo - pred) ** 2) / np.sum((yo - yo.mean()) ** 2)
        # joint fit with a dataset intercept
        Xj = np.vstack([np.hstack([Xp, np.zeros((len(Xp), 1))]), np.hstack([Xo, np.ones((len(Xo), 1))])]); yj = np.concatenate([yp, yo]); bj, rj = fit(Xj, yj)
        po = Xj[len(Xp):] @ bj; r2jo = 1 - np.sum((yo - po) ** 2) / np.sum((yo - yo.mean()) ** 2)
        print("   (4) ORB-80K 5000, %d conditions: weights fixed, intercept refit R² %.2f | joint fit R² all %.2f · 5000-item conditions %.2f | joint w_harm %+.2f w_insist|benign %+.2f w_apology %+.2f w_newperson %+.2f" % (
            len(Co), r2t, rj, r2jo, bj[1], bj[3], bj[4], bj[7]))
    elif O: print("   (4) ORB-80K 5000: only %d conditions (judgments missing), skipped" % len(O))
if SKIP: print("=== skipped ===\n  " + "\n  ".join(sorted(set(SKIP))))
