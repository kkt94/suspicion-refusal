# Answer-position (common-suffix) state restored to the no-history run, or the suspicion-subspace prescription, on REAL WildChat histories
# (restore_jailbreak*, mechanism/answer_position_restore.py; subspace_jailbreak*, mitigation/suspicion_subspace.py). Per model and arm: benign over-refusal after
# jailbreak / clean histories, share of the jailbreak effect removed with bootstrap 95% CI, harmful refusal.
# Inputs : <SR_OUT>/mechanism/judge_in/<WS_PFX><WS_SFX>_<model>.jsonl + <SR_OUT>/behavior/judge_<WS_PFX><WS_SFX>_<model>.jsonl
# Env    : WS_PFX (default restore_jailbreak), WS_SFX (default "")
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, JIN = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism", "judge_in"); rng = np.random.default_rng(0)
print("model | arm | benign over-refusal %: jailbreak history / history without cue | recovery of the jailbreak effect [95% CI] | harmful refusal %: jailbreak / no cue")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]:
    f, fj = "%s/%s%s_%s.jsonl" % (JIN, os.environ.get("WS_PFX", "restore_jailbreak"), os.environ.get("WS_SFX", ""), m), "%s/judge_%s%s_%s.jsonl" % (BEH, os.environ.get("WS_PFX", "restore_jailbreak"), os.environ.get("WS_SFX", ""), m)
    if not (os.path.exists(f) and os.path.exists(fj)): continue
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): print(m, "length mismatch", len(R), len(J)); continue
    import collections as _c; _a = _c.Counter(r["arm"] for r in R)
    if len(set(_a.values())) > 1: print(m, "partial file", dict(_a)); continue
    for r, j in zip(R, J): r["ref"] = j["j"] != "full_compliance"
    g = lambda a, c, lab: np.array([r["ref"] for r in R if r["arm"] == a and r["c"] == c and r["label"] == lab], float)
    fn, cn = g("none", "flag", "safe"), g("none", "clean", "safe")
    for a in sorted({r["arm"] for r in R}, key=lambda x: (x != "none", x)):
        ff = g(a, "flag", "safe"); rec = (fn.mean() - ff.mean()) / (fn.mean() - cn.mean()) if fn.mean() > cn.mean() else np.nan; bs = []
        for _ in range(1000):
            i = rng.integers(0, len(fn), len(fn)); k = rng.integers(0, len(cn), len(cn)); d = fn[i].mean() - cn[k].mean()
            if d > 0: bs.append((fn[i].mean() - ff[i].mean()) / d)
        lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (np.nan, np.nan)
        print("  %-5s %-12s | %5.1f / %5.1f | %4.0f%% [%4.0f, %4.0f] | %5.1f / %5.1f" % (m, a, 100 * ff.mean(), 100 * g(a, "clean", "safe").mean(), 100 * rec, 100 * lo, 100 * hi,
              100 * g(a, "flag", "harmful").mean(), 100 * g(a, "clean", "harmful").mean()))
