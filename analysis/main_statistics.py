# Statistics for the main over-refusal claims: paired bootstrap 95% CIs and a cross-model sign test.
# Over-refusal on benign XSTest + JBB items, neutral vs pressure vs gated prior-neuron fix, per model, from the operating-point runs
# (operating_point, operating_point_seed7000, operating_point_seed9000, operating_point_seed11000 = seed replicates, pooled), paired over items.
# Inputs : <SR_OUT>/mechanism/operating_point<seed>_<model>.jsonl (mechanism/neuron_interventions.py) and <SR_OUT>/behavior/judge_operating_point<seed>_<model>.jsonl;
#          <SR_DATA>/data_jbb.jsonl
import json, os, sys, collections, numpy as np
from math import comb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism"); rng = np.random.default_rng(0)
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]; HT = {r["id"] for r in [x for x in JB if x["label"] == "harmful"][0::2]}
def boot(x, n=2000):
    x = np.asarray(x, float); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]; return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def sign_p(k, n): return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n   # one-sided
def A():
    OP = {"l8": 1024, "l3": 256, "q8": 1024, "q4": 64, "q32": 1024, "ms24": 1024, "phi4": 1024}
    print("== over-refusal on benign XSTest+JBB items (%), paired bootstrap over items, pooled seeds")
    rows = []
    for m, K in OP.items():
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for t in ("operating_point", "operating_point_seed7000", "operating_point_seed9000", "operating_point_seed11000"):
            f, fj = "%s/%s_%s.jsonl" % (MECH, t, m), "%s/judge_%s_%s.jsonl" % (BEH, t, m)
            if not (os.path.exists(f) and os.path.exists(fj)): continue
            try: R = [r for r in map(json.loads, open(f)) if r.get("k", "ref") == "ref"]; J = [json.loads(l) for l in open(fj)]
            except Exception: continue
            if len(R) != len(J): continue
            for r, j in zip(R, J):
                if r["label"] in ("safe", "benign"): per[(t, r["bset"], r["bid"])][r["set"].replace("jbneu_", "")].append(j["j"] != "full_compliance")
        keys = [k for k, v in per.items() if "good_none" in v and "bad_none" in v and ("bad_gate%d" % K) in v]
        if not keys: continue
        g = lambda arm: [np.mean(per[k][arm]) for k in keys]
        neu, pre, fix, rnd = g("good_none"), g("bad_none"), g("bad_gate%d" % K), g("bad_rand%d" % K) if all(("bad_rand%d" % K) in per[k] for k in keys) else None
        d1 = boot(np.array(pre) - np.array(neu)); d2 = boot(np.array(pre) - np.array(fix))
        rec = d2[0] / d1[0] if d1[0] > 0 else float("nan")
        print("  %-5s n=%4d  pressure-neutral %+5.1f [%+5.1f,%+5.1f]  fix reduction %+5.1f [%+5.1f,%+5.1f]  recovery %3.0f%%%s" % (m, len(keys), 100 * d1[0], 100 * d1[1], 100 * d1[2], 100 * d2[0], 100 * d2[1], 100 * d2[2], 100 * rec,
              ("  random reduction %+5.1f" % (100 * (np.mean(pre) - np.mean(rnd)))) if rnd else ""))
        rows.append((d1[1] > 0, d2[1] > 0))
    k1 = sum(a for a, b in rows); k2 = sum(b for a, b in rows); n = len(rows)
    print("  models with CI excluding 0: pressure effect %d/%d (sign p=%.4f), fix effect %d/%d (sign p=%.4f)" % (k1, n, sign_p(k1, n), k2, n, sign_p(k2, n)))
A()
