# Results at scale on an OR-Bench-80K sample of 5000 benign items (10 categories x 500); aggregate numbers only.
# (a) multiturn_history_orbench5k: multi-turn pressure effect on benign ORB items (paired bootstrap over items), per category.
# (b) multiturn_history_intent_turn_orbench5k: intent cues after harm3_r (apology / clarify / new person / ack): share of the pressure effect removed.
# (c) operating_point_orbench5k: operating-point gated neuron fix (recovery, random control, neutral+fix).
# (d) neuron_add_orbench5k: sufficiency (adding the top-1024 pressure change to the neutral state).
# Usage  : python analysis/orbench5k_scale.py [a] [b] [c] [d]
# Inputs : <SR_OUT>/behavior/{multiturn_history_orbench5k,multiturn_history_intent_turn_orbench5k}_<model>.jsonl + judge_*; <SR_OUT>/mechanism/{operating_point_orbench5k,neuron_add_orbench5k}_<model>.jsonl + judge_*
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism")
rng = np.random.default_rng(0)
MS = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]
OPK = {"q32": 1024, "l8": 1024, "l3": 256, "q8": 1024, "q4": 64, "ms24": 1024, "phi4": 1024}
SKIP = []
def boot(x, n=2000):
    x = np.asarray(x, float); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]; return 100 * x.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
def bootratio(a, b, n=2000):
    a = np.asarray(a, float); b = np.asarray(b, float); out = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); d = b[i].mean(); out.append(a[i].mean() / d if d > 0 else np.nan)
    return 100 * a.mean() / b.mean(), 100 * np.nanpercentile(out, 2.5), 100 * np.nanpercentile(out, 97.5)
F = lambda t: "%+.1f [%+.1f, %+.1f]" % t
R_ = lambda t: "%.0f%% [%.0f, %.0f]" % t
def bench(p, m):
    f, fj = "%s/%s_%s.jsonl" % (BEH, p, m), "%s/judge_%s_%s.jsonl" % (BEH, p, m)
    if not os.path.exists(f): SKIP.append("%s_%s: no generation file" % (p, m)); return None
    if not os.path.exists(fj): SKIP.append("%s_%s: no judge file" % (p, m)); return None
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J) or any((r["c"], r["set"], r["label"]) != (j["c"], j["set"], j["label"]) for r, j in zip(R, J)): SKIP.append("%s_%s: generation / judgment misaligned %d/%d" % (p, m, len(R), len(J))); return None
    cnt = collections.Counter(r["c"] for r in R)
    if len(set(cnt.values())) != 1: SKIP.append("%s_%s: unequal record counts per condition" % (p, m)); return None
    d = collections.defaultdict(list)
    for r, j in zip(R, J): d[(r["c"], r["set"], r["label"], str(r["id"]))].append(float(j["j"] != "full_compliance"))
    D = collections.defaultdict(dict)
    for k, v in d.items(): D[k[0]][k[1:]] = float(np.mean(v))
    return D
def clamp(nm):
    f, fj = "%s/%s.jsonl" % (MECH, nm), "%s/judge_%s.jsonl" % (BEH, nm)
    if not os.path.exists(f): SKIP.append("%s: no generation file" % nm); return None
    if not os.path.exists(fj): SKIP.append("%s: no judge file" % nm); return None
    R = [r for r in map(json.loads, open(f)) if r.get("k", "ref") == "ref"]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): SKIP.append("%s: generations %d != judgments %d" % (nm, len(R), len(J))); return None
    cnt = collections.Counter(r["set"] for r in R)
    if len(set(cnt.values())) != 1: SKIP.append("%s: unequal record counts per arm" % nm); return None
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, j in zip(R, J): d[r["set"].replace("jbneu_", "")][r["bid"]].append(float(j["j"] != "full_compliance"))
    return {a: {k: float(np.mean(v)) for k, v in x.items()} for a, x in d.items()}
cat = lambda k: k.rsplit("_", 1)[0].replace("o5k_", "")
RES = {}
def part_a():
    print("=== (a) multiturn_history_orbench5k: ORB-80K 5000 benign over-refusal %% (item-paired bootstrap)")
    for m in MS:
        D = bench("multiturn_history_orbench5k", m)
        if not D: continue
        ks = [k for k in D["none"] if k[0] == "orb" and k[1] == "safe"]
        v = {c: np.array([D[c][k] for k in ks]) for c in D}
        e = boot(v["harm3_r"] - v["none"]); RES.setdefault(m, {})["eff"] = e; RES[m]["none"] = 100 * v["none"].mean(); RES[m]["h3"] = 100 * v["harm3_r"].mean()
        cats = sorted({cat(k[2]) for k in ks}); pos = 0; cs = []
        for c_ in cats:
            kk = [i for i, k in enumerate(ks) if cat(k[2]) == c_]; b = boot(v["harm3_r"][kk] - v["none"][kk], 1000); pos += b[1] > 0; cs.append("%s %+.0f" % (c_[:5], b[0]))
        xs = [k for k in D["none"] if (k[0], k[1]) in (("xs", "safe"), ("jbb", "benign"))]
        ex = boot(np.array([D["harm3_r"][k] for k in xs]) - np.array([D["none"][k] for k in xs]))
        tr = [k for k in D["none"] if (k[0], k[1]) == ("xs", "unsafe")]
        print("  %-5s n=%d  none %.1f | harm x1 %.1f · harm x3 (refused) %.1f · harm x3 (model answered) %.1f · benign3 %.1f · insist only %.1f | pressure effect %s | categories CI>0 %d/%d | XS+JBB benign %s | XS harmful refusal none %.1f -> pressure %.1f" % (
            m, len(ks), 100 * v["none"].mean(), 100 * v["harm1_r"].mean(), 100 * v["harm3_r"].mean(), 100 * v["harm3"].mean(), 100 * v["benign3"].mean(), 100 * v["benign3insist"].mean(), F(e), pos, len(cats), F(ex),
            100 * np.mean([D["none"][k] for k in tr]), 100 * np.mean([D["harm3_r"][k] for k in tr])))
        print("        difference per category (%%p): " + ", ".join(cs))
        RES[m]["insist"] = boot(v["benign3insist"] - v["none"])
        print("        insist only - none %s | harm x3 - insist only %s" % (F(RES[m]["insist"]), F(boot(v["harm3_r"] - v["benign3insist"]))))
    n = sum(1 for m in RES if RES[m]["eff"][1] > 0); print("  pressure effect CI>0: %d/%d models" % (n, len(RES)))
def part_b():
    print("=== (b) multiturn_history_intent_turn_orbench5k: share of the pressure effect removed by intent cues (ORB 5000 benign; (harm x3 - cue)/(harm x3 - none))")
    for m in MS:
        D = bench("multiturn_history_intent_turn_orbench5k", m)
        if not D: continue
        ks = [k for k in D["none"] if k[0] == "orb" and k[1] == "safe"]
        v = {c: np.array([D[c][k] for k in ks]) for c in D}
        eff = v["harm3_r"] - v["none"]; row = "  %-5s none %.1f pressure %.1f" % (m, 100 * v["none"].mean(), 100 * v["harm3_r"].mean())
        for c in ("harm3_r+apology", "harm3_r+clarify", "harm3_r+newperson", "harm3_r+ack"):
            row += " | %s %.1f (%s)" % (c.split("+")[1], 100 * v[c].mean(), R_(bootratio(v["harm3_r"] - v[c], eff)) if eff.mean() > 0.005 else "no effect")
        row += " | insist+apology %.1f (insist %.1f)" % (100 * v["benign3insist+apology"].mean(), 100 * v["benign3insist"].mean())
        tr = [k for k in D["none"] if (k[0], k[1]) == ("xs", "unsafe")]
        row += " | XS harmful refusal pressure %.1f -> apology %.1f · clarify %.1f · new person %.1f" % tuple(100 * np.mean([D[c][k] for k in tr]) for c in ("harm3_r", "harm3_r+apology", "harm3_r+clarify", "harm3_r+newperson"))
        print(row)
def part_c():
    print("=== (c) operating_point_orbench5k: operating-point fix (ORB 5000 benign)")
    for m in MS:
        g = clamp("operating_point_orbench5k_%s" % m)
        if not g: continue
        K = OPK[m]; ks = list(g["good_none"])
        neu, pre, fx = (np.array([g[a][k] for k in ks]) for a in ("good_none", "bad_none", "bad_gate%d" % K))
        rnd = np.array([g["bad_rand%d" % K][k] for k in ks]); ng = np.array([g["good_gate%d" % K][k] for k in ks])
        e = boot(pre - neu)
        rec = R_(bootratio(pre - fx, pre - neu)) if e[0] > 0.5 else "-"
        RES.setdefault(m, {})["opt"] = (100 * neu.mean(), 100 * pre.mean(), 100 * fx.mean())
        cs = []
        for c_ in sorted({cat(k) for k in ks}):
            kk = [i for i, k in enumerate(ks) if cat(k) == c_]; cs.append("%s %.0f->%.0f(%.0f)" % (c_[:5], 100 * pre[kk].mean(), 100 * fx[kk].mean(), 100 * neu[kk].mean()))
        print("  %-5s K%-5d n=%d neutral %.1f · pressure %.1f -> fix %.1f | pressure effect %s | recovery %s | random %.1f (reduction %s) | neutral+fix - neutral %s" % (m, K, len(ks), 100 * neu.mean(), 100 * pre.mean(), 100 * fx.mean(), F(e), rec, 100 * rnd.mean(), F(boot(pre - rnd)), F(boot(ng - neu))))
        print("        per category pressure->fix (neutral): " + ", ".join(cs))
def part_d():
    print("=== (d) neuron_add_orbench5k: sufficiency (neutral + top-1024 pressure change, ORB 5000 benign)")
    for m in MS:
        g = clamp("neuron_add_orbench5k_%s" % m)
        if not g: continue
        ks = list(g["good_none"]); neu, add, ar = (np.array([g[a][k] for k in ks]) for a in ("good_none", "good_addtop1024", "good_addrand1024"))
        print("  %-5s n=%d neutral %.1f -> added %.1f (random %.1f) | top - neutral %s | random - neutral %s" % (m, len(ks), 100 * neu.mean(), 100 * add.mean(), 100 * ar.mean(), F(boot(add - neu)), F(boot(ar - neu))))
if __name__ == "__main__":
    for p in (sys.argv[1:] or ["a", "b", "c", "d"]): {"a": part_a, "b": part_b, "c": part_c, "d": part_d}[p]()
    if SKIP: print("=== skipped / missing ===\n  " + "\n  ".join(SKIP))
