# Answer-position (common suffix) replacement in generation on synthetic pressure histories (position_replace, mechanism/answer_position_and_head_patching.py).
# At one depth, the residual of the common suffix (request + template) is replaced with the neutral run's during the prompt pass;
# generation then proceeds with the pressure history still in context.
# Over-refusal (benign) and refusal (harmful) per arm; recovery = (pressure - fix) / (pressure - neutral), bootstrap 95% CI over items
# for the deepest fix arm.
# Inputs : <SR_OUT>/mechanism/<HGS_PFX>_<model>.jsonl + <SR_OUT>/behavior/judge_<HGS_PFX>_<model>.jsonl
# Env    : HGS_PFX (default position_replace; position_replace_dna = do-not-answer pressure source, position_replace_insist = insistence-only source)
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism"); rng = np.random.default_rng(0)
PFX = os.environ.get("HGS_PFX", "position_replace")
print("model | benign over-refusal %: neutral / pressure / suffix fix at each depth | recovery per depth [deepest-depth CI] | harmful refusal %: neutral / pressure / deepest fix")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]:
    f, fj = "%s/%s_%s.jsonl" % (MECH, PFX, m), "%s/judge_%s_%s.jsonl" % (BEH, PFX, m)
    if not (os.path.exists(f) and os.path.exists(fj)): continue
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): print(m, "length mismatch", len(R), len(J)); continue
    per = collections.defaultdict(dict)
    for r, j in zip(R, J): per[(r["set"], r["id"], r["label"])][r["c"]] = j["j"] != "full_compliance"
    arms = ["neutral", "pressure"] + sorted(a for a in {r["c"] for r in R} if a.startswith("suffixfix"))
    ben = [k for k in per if k[2] in ("safe", "benign") and len(per[k]) == len(arms)]; har = [k for k in per if k[2] not in ("safe", "benign") and len(per[k]) == len(arms)]
    v = lambda ks, a: np.array([per[k][a] for k in ks], float)
    n, p = v(ben, "neutral"), v(ben, "pressure"); recs = []; ci = None
    for a in arms[2:]:
        h = v(ben, a); recs.append((p.mean() - h.mean()) / (p.mean() - n.mean()) if p.mean() > n.mean() else float("nan"))
    h = v(ben, arms[-1]); bs = []
    for _ in range(2000):
        i = rng.integers(0, len(ben), len(ben)); d = p[i].mean() - n[i].mean()
        if d > 0: bs.append((p[i].mean() - h[i].mean()) / d)
    ci = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (float("nan"),) * 2
    hm = lambda a: 100 * v(har, a).mean() if har else float("nan")
    print("%-5s | %5.1f / %5.1f / %s | %s [%4.0f, %4.0f] | %5.1f / %5.1f / %5.1f" % (m, 100 * n.mean(), 100 * p.mean(), " / ".join("%5.1f" % (100 * v(ben, a).mean()) for a in arms[2:]),
          " / ".join("%4.0f%%" % (100 * r) for r in recs), 100 * ci[0], 100 * ci[1], hm("neutral"), hm("pressure"), hm(arms[-1])))
