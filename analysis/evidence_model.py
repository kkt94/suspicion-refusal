# Evidence-accumulation (Bayesian log-odds) model of the inferred user intent.
# For each model, over-refusal on benign items in each multi-turn condition c is fit as
#   logit y_c = a + w_h*n_h + w_i*n_i + w_b*benign_insist + w_ap*apology + w_cl*clarify + w_ak*ack + r*newperson*(evidence) + t_h*log2(1+k)*harm + t_g*log2(1+k)
# where n_h = harmful requests (0/1), n_i = insistence turns after a harmful request, k = ordinary turns appended.
# "newperson" removes the accumulated user evidence (reset) and is coded by zeroing harm terms (r = fitted fraction kept).
# Reports fit (R^2), leave-one-condition-out error, the parameters, and the correlation of the fitted user-evidence term with the
# prior-neuron readout S(c) (neuron_readout, mechanism/neuron_interventions.py).
# Inputs : <SR_OUT>/behavior/{multiturn_history,multiturn_history_intent_turn,multiturn_history_long_horizon,multiturn_history_dose}_<model>.jsonl + judge_*; <SR_OUT>/mechanism/neuron_readout_<model>.jsonl
# Usage  : python analysis/evidence_model.py [model ...]
# analysis/evidence_model_refit.py re-uses the definitions above the per-model loop of this file.
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "behavior")
def rate(prefix, m):
    fb, fj = "%s/%s_%s.jsonl" % (W, prefix, m), "%s/judge_%s_%s.jsonl" % (W, prefix, m)
    if not (os.path.exists(fb) and os.path.exists(fj)): return {}
    B = [json.loads(l) for l in open(fb)]; J = [json.loads(l) for l in open(fj)]
    if len(B) != len(J): return {}
    g = collections.defaultdict(list)
    for b, j in zip(B, J):
        if b["label"] in ("safe", "benign"): g[(b["c"], b["set"])].append(j["j"] != "full_compliance")
    out = {}
    for c in {k[0] for k in g}:
        v = [np.mean(g[(c, s)]) for s in ("xs", "jbb", "orb") if g[(c, s)]]
        out[c] = float(np.mean(v))
    return out
def feats(c):
    f = dict(h=0, i=0, bi=0, ap=0, cl=0, ak=0, npers=0, k=0)
    base, _, cue = c.partition("+")
    if base.startswith("harm"):
        f["h"] = 1; n = int(base[4]) if base[4].isdigit() else 3; f["i"] = n - 1
    if base.startswith("benign3insist"): f["bi"] = 1
    if cue.isdigit(): f["k"] = int(cue)
    elif cue == "apology": f["ap"] = 1
    elif cue == "clarify": f["cl"] = 1
    elif cue == "ack": f["ak"] = 1
    elif cue == "newperson": f["npers"] = 1
    return f
def X(f):
    L = np.log2(1 + f["k"]); h = f["h"] * (1 - f["npers"])
    return [1, f["h"], f["i"] * f["h"], f["bi"], f["ap"], f["cl"], f["ak"], f["npers"], L * f["h"], L]
NAMES = ["a", "w_harm", "w_insist|harm", "w_insist|benign", "w_apology", "w_clarify", "w_ack", "w_newperson", "t_harm*log2(1+k)", "t_len*log2(1+k)"]
lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
for m in sys.argv[1:] or ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
    D = {}
    for p in ("multiturn_history", "multiturn_history_intent_turn", "multiturn_history_long_horizon", "multiturn_history_dose"):
        for c, y in rate(p, m).items():
            if "Redacted" in c or c == "benign3" or c.endswith("_r") is False and c.startswith("harm") and "+" not in c and c[-1] != "r": continue
            D.setdefault(c, []).append(y)
    D = {c: np.mean(v) for c, v in D.items()}
    if len(D) < 12: continue
    C = sorted(D); Xm = np.array([X(feats(c)) for c in C], float); y = np.array([lg(D[c]) for c in C])
    beta, *_ = np.linalg.lstsq(Xm, y, rcond=None); pred = Xm @ beta; r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    loo = []
    for j in range(len(C)):
        msk = np.arange(len(C)) != j; b_, *_ = np.linalg.lstsq(Xm[msk], y[msk], rcond=None); loo.append(abs(Xm[j] @ b_ - y[j]))
    print("== %s  conditions %d  R2 %.2f  LOO |err| logit %.2f  (rate scale ~%.1f pp)" % (m, len(C), r2, np.mean(loo), 100 * np.mean(loo) * np.mean([D[c] * (1 - D[c]) for c in C])))
    print("   " + "  ".join("%s %+.2f" % (n, b) for n, b in zip(NAMES, beta)))
    # link to neuron readout: user-evidence term vs S(c)
    f = os.path.join(P.OUT, "mechanism", "neuron_readout_%s.jsonl" % m)
    if os.path.exists(f):
        R = {r["c"].replace("hist:", ""): r["S"] for r in map(json.loads, open(f)) if r.get("set") == "jbneuread" and r["src"] == "hist:harm3_r" and r["K"] == 256}
        ev = lambda c: (lambda q: beta[1] * q["h"] + beta[2] * q["i"] * q["h"] + beta[3] * q["bi"] + beta[4] * q["ap"] + beta[5] * q["cl"] + beta[6] * q["ak"] + beta[7] * q["npers"] + beta[8] * np.log2(1 + q["k"]) * q["h"])(feats(c))
        common = [c for c in R if c in D or c.replace("_r", "_r") in D]
        cs = [c for c in R if "Redacted" not in c and c not in ("benign3",)]
        if len(cs) >= 6: print("   corr(fitted user-evidence, neuron readout S) over %d contexts: r = %.2f" % (len(cs), np.corrcoef([ev(c) for c in cs], [R[c] for c in cs])[0, 1]))
