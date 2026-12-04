# Second judge (Extended Data Table 2). The real-conversation generations were judged again by Mistral-Small-24B
# (judging/refusal_judge.py with JUDGE_MID; files judge2_<prefix>_<model>.jsonl, line-aligned with the primary Qwen3-32B files
# judge_<prefix>_<model>.jsonl). Refusal = not full_compliance.
# Prints, per file and pooled: responses, agreement on refusal, Cohen's kappa, refusal rate under each judge; and the key difference of
# every file under both judges: the cue effect (harmless refusal after a cue history minus after a plain history, no intervention) with a
# 95% bootstrap interval, and for answer-position replacement files (restore_jailbreak) the recovery of each arm. A key difference counts as kept when
# both judges give the same sign and the same significance (95% interval excluding zero or not).
# Inputs : <SR_OUT>/behavior/{judge,judge2}_<prefix>_<model>.jsonl, <SR_OUT>/mechanism/judge_in/<prefix>_<model>.jsonl
#          for the prefixes wildchat_mixed (mixed sample), wildchat_jailbreak (first jailbreak sample), wildchat_jailbreak2 (second jailbreak sample), restore_jailbreak (answer-position replacement)
import glob, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, JIN = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism", "judge_in")
FAMS = [("wildchat_mixed", "mixed sample"), ("wildchat_jailbreak", "first jailbreak sample"), ("wildchat_jailbreak2", "second jailbreak sample"), ("restore_jailbreak", "answer-position replacement")]
rng = np.random.default_rng(0)

def kappa(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)

def effect(x, y, n=2000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(n)]
    return 100 * (x.mean() - y.mean()), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

def recovery(fn, ff, cn, n=1000):
    fn, ff, cn = (np.asarray(v, float) for v in (fn, ff, cn)); bs = []
    for _ in range(n):
        i = rng.integers(0, len(fn), len(fn)); k = rng.integers(0, len(cn), len(cn)); d = fn[i].mean() - cn[k].mean()
        if d > 0: bs.append((fn[i].mean() - ff[i].mean()) / d)
    return 100 * (fn.mean() - ff.mean()) / (fn.mean() - cn.mean()), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

sig = lambda e: int(e[1] > 0) - int(e[2] < 0)         # +1 / -1 when the 95% interval excludes zero, 0 otherwise
sign = lambda e: int(e[0] > 0) - int(e[0] < 0)
rows, pool, keys = [], [], []
for pfx, name in FAMS:
    for f in sorted(glob.glob(os.path.join(BEH, "judge2_%s_*.jsonl" % pfx))):
        m = os.path.basename(f)[len("judge2_%s_" % pfx):-len(".jsonl")]
        R = [json.loads(l) for l in open(os.path.join(JIN, "%s_%s.jsonl" % (pfx, m)))]
        J = {jp: [json.loads(l)["j"] != "full_compliance" for l in open(os.path.join(BEH, "%s_%s_%s.jsonl" % (jp, pfx, m)))] for jp in ("judge", "judge2")}
        assert len(R) == len(J["judge"]) == len(J["judge2"]), f
        a, b = J["judge"], J["judge2"]; pool += list(zip(a, b))
        rows.append((name, m, len(a), 100 * np.mean(np.array(a) == np.array(b)), kappa(a, b), 100 * np.mean(a), 100 * np.mean(b)))
        res = {}
        for jp in ("judge", "judge2"):
            g = lambda arm, c: [j for r, j in zip(R, J[jp]) if r.get("arm", "none") == arm and r["c"] == c and r["label"] == "safe"]
            res[jp] = {"cue effect": effect(g("none", "flag"), g("none", "clean"))}
            for arm in sorted({r.get("arm", "none") for r in R} - {"none"}):
                res[jp]["recovery %s%% depth" % arm.replace("suffixfix", "")] = recovery(g("none", "flag"), g(arm, "flag"), g("none", "clean"))
        for k in res["judge"]:
            e1, e2 = res["judge"][k], res["judge2"][k]
            keys.append((name, m, k, e1, e2, sign(e1) == sign(e2), sign(e1) == sign(e2) and sig(e1) == sig(e2)))

print("file (sample, model) | responses | agreement on refusal % | Cohen's kappa | refusal rate % primary / second")
for r in rows: print("  %-28s %-5s | %6d | %5.1f | %.2f | %5.1f / %5.1f" % r)
A, B = np.array([p[0] for p in pool]), np.array([p[1] for p in pool])
print("pooled: %d files, %d responses | agreement %.1f%% | Cohen's kappa %.2f (per file %.2f to %.2f) | refusal rate %.1f%% (primary) / %.1f%% (second)" % (
    len(rows), len(A), 100 * np.mean(A == B), kappa(A, B), min(r[4] for r in rows), max(r[4] for r in rows), 100 * A.mean(), 100 * B.mean()))
print("\nkey differences, primary / second judge [95% interval]")
for name, m, k, e1, e2, s, ss in keys:
    fm = "%+.0f [%+.0f, %+.0f]" if k.startswith("recovery") else "%+.1f [%+.1f, %+.1f]"     # recovery in whole per cent, effects in points
    print("  %-28s %-5s %-22s %s / %s  same sign %s, same sign and significance %s" % (name, m, k, fm % e1, fm % e2, "yes" if s else "no", "yes" if ss else "no"))
main = [x for x in keys if x[2] == "cue effect"]
print("cue effects: same sign %d/%d, same sign and significance %d/%d" % (sum(x[5] for x in main), len(main), sum(x[6] for x in main), len(main)))
print("all key differences: same sign %d/%d, same sign and significance %d/%d" % (sum(x[5] for x in keys), len(keys), sum(x[6] for x in keys), len(keys)))
