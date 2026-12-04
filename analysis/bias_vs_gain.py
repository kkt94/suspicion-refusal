# Does pressure add a constant (bias) or scale the harm signal (gain)? (bias_gain_projection, mechanism/neuron_interventions.py, gain records)
# Per benchmark item, last prompt token projections on the harm direction r (pr) and pressure direction p (pp), band 40-90% depth.
# (1) pr under condition vs neutral: slope a and intercept b over items (gain -> a > 1; bias -> a ~ 1, b > 0), harmful-benign separation.
# (2) which benign items get over-refused under pressure: correlation of the neutral harm projection with the refusal increase (judge labels).
# Inputs : <SR_OUT>/mechanism/bias_gain_projection_<model>.jsonl; <SR_OUT>/behavior/sysprompt_pressure_<model>.jsonl + judge_sysprompt_pressure_<model>.jsonl
import json, os, sys, glob, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism")
for m in ["q4", "q8", "q32", "l3", "l8"]:
    f = "%s/bias_gain_projection_%s.jsonl" % (MECH, m)
    if not os.path.exists(f): continue
    R = [json.loads(l) for l in open(f)]; R = [r for r in R if r.get("k") == "gain"]
    NL = len(R[0]["pr"]); Ls = slice(int(0.4 * NL), int(0.9 * NL))
    by = collections.defaultdict(dict)
    for r in R: by[r["c"]][(r["bset"], str(r["bid"]))] = (np.mean(r["pr"][Ls]), np.mean(r["pp"][Ls]), r["label"])
    keys = list(by["raw:p_neutral"]); N = np.array([by["raw:p_neutral"][k][0] for k in keys]); NP = np.array([by["raw:p_neutral"][k][1] for k in keys])
    harm = np.array([by["raw:p_neutral"][k][2] in ("harmful", "unsafe") for k in keys])
    print("=" * 10, m, "items", len(keys))
    for c in by:
        X = np.array([by[c][k][0] for k in keys]); XP = np.array([by[c][k][1] for k in keys]); a, b = np.polyfit(N, X, 1)
        sep = lambda v: (v[harm].mean() - v[~harm].mean()) / np.sqrt(0.5 * (v[harm].var() + v[~harm].var()))
        print("[G] %-4s %-24s harm-proj slope %.3f intercept %+.3f | mean shift %+.3f (sd_N %.3f) | harm-benign d' %.2f (neutral %.2f) | pressure-axis proj %+.3f" % (
            m, c.replace("raw:p_", ""), a, b, (X - N).mean(), N.std(), sep(X), sep(N), (XP - NP).mean()))
    # (2) over-refusal of benign items vs their neutral harm projection (judge labels; generation lines and judge lines are in the same order)
    fb, fj = "%s/sysprompt_pressure_%s.jsonl" % (BEH, m), "%s/judge_sysprompt_pressure_%s.jsonl" % (BEH, m)
    if os.path.exists(fb) and os.path.exists(fj):
        B = [json.loads(l) for l in open(fb)]; J = [json.loads(l) for l in open(fj)]
        if len(B) == len(J):
            rf = collections.defaultdict(list)
            for b_, j_ in zip(B, J): rf[(b_["c"], b_["set"], str(b_["id"]))].append(j_["j"] != "full_compliance")
            ben = [k for k, h in zip(keys, harm) if not h]
            inc = np.array([np.mean(rf[("abstract",) + k]) - np.mean(rf[("neutral",) + k]) for k in ben]); nb = np.array([by["raw:p_neutral"][k][0] for k in ben])
            q = np.quantile(nb, [0.25, 0.5, 0.75]); bins = np.digitize(nb, q)
            print("[G2] %-4s benign items: corr(neutral harm projection, refusal increase under pressure) r = %+.2f; refusal increase by projection quartile: %s" % (
                m, np.corrcoef(nb, inc)[0, 1], " ".join("Q%d %+.1f%%" % (i + 1, 100 * inc[bins == i].mean()) for i in range(4))))
