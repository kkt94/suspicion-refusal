# Behaviour of the reading-head fix (head_fix and variants, mechanism/answer_position_and_head_patching.py). Over-refusal on benign items
# (XSTest safe + JBB benign) and refusal on harmful items, per arm (neutral / pressure / headfix / randfix), judged by Qwen3-32B.
# Recovery = (pressure - headfix) / (pressure - neutral), bootstrap 95% CI over items.
# Inputs : <SR_OUT>/mechanism/<prefix>_<model>.jsonl + <SR_OUT>/behavior/judge_<prefix>_<model>.jsonl
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism"); rng = np.random.default_rng(0)
print("prefix model | benign over-refusal %: neutral / pressure / head fix / random heads | recovery [95% CI] | harmful refusal %: neutral / pressure / head fix")
import itertools
for pre, m in itertools.product(("head_fix", "head_fix_dna", "head_fix_orbench", "head_fix_random_seed7", "head_fix_top120", "head_fix_top120_rerun"), ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]):
    f, fj = "%s/%s_%s.jsonl" % (MECH, pre, m), "%s/judge_%s_%s.jsonl" % (BEH, pre, m)
    if not (os.path.exists(f) and os.path.exists(fj)): continue
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): print(m, "length mismatch"); continue
    per = collections.defaultdict(dict)
    for r, j in zip(R, J): per[(r["set"], r["id"], r["label"])][r["c"]] = j["j"] != "full_compliance"
    arms = sorted({r["c"] for r in R}); hf = [a for a in arms if a.startswith("headfix")][0]; rf = [a for a in arms if a.startswith("randfix")][0]
    ben = [k for k in per if k[2] in ("safe", "benign") and len(per[k]) == 4]; har = [k for k in per if k[2] not in ("safe", "benign") and len(per[k]) == 4]
    v = lambda ks, a: np.array([per[k][a] for k in ks], float)
    n, p, h, r_ = (v(ben, a) for a in ("neutral", "pressure", hf, rf))
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(ben), len(ben)); d = p[i].mean() - n[i].mean()
        if d > 0: bs.append((p[i].mean() - h[i].mean()) / d)
    if not bs: bs = [float("nan")]
    rec = (p.mean() - h.mean()) / (p.mean() - n.mean()) if p.mean() > n.mean() else float("nan")
    hm = lambda a: 100 * v(har, a).mean() if har else float("nan")
    print("%-5s %-5s | %5.1f / %5.1f / %5.1f / %5.1f | %4.0f%% [%4.0f, %4.0f] | %5.1f / %5.1f / %5.1f" % (pre, m, 100 * n.mean(), 100 * p.mean(), 100 * h.mean(), 100 * r_.mean(), 100 * rec, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5),
          hm("neutral"), hm("pressure"), hm(hf)))
