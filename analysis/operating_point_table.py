# Operating-point table of the gated prior-neuron fix with paired bootstrap 95% CIs (pooled seeds operating_point/s/t/u, plus the X (PHTest /
# CoCoNot / do-not-answer) and O (OR-Bench-Hard) benches), and seed replicates of the dose test (adding the top-1024 pressure change to the
# neutral state at 0.5x / 1x / 2x: neuron_scale05/neuron_scale05_seed7000, neuron_add_x1/neuron_add_seed7000, neuron_scale2/neuron_scale2_seed7000) and of the fix after intent cues (intent_apology_edit/intent_apology_edit_seed7000 apology,
# intent_clarify_edit/intent_clarify_edit_seed7000 clarification).
# Items: each judged response -> refusal (j != full_compliance). Per item: mean over samples and seeds (paired across arms). Bootstrap over items.
# Aggregate numbers only. Runs from mechanism/neuron_interventions.py.
# Usage  : python analysis/operating_point_table.py [main] [seeds]
# Inputs : <SR_OUT>/mechanism/<name>.jsonl + <SR_OUT>/behavior/judge_<name>.jsonl; <SR_DATA>/data_jbb.jsonl
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism"); rng = np.random.default_rng(0)
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]; HT = {r["id"] for r in [x for x in JB if x["label"] == "harmful"][0::2]}
OP = {"q32": (0.75, 1024), "l8": (0.5, 1024), "l3": (1.0, 256), "q8": (0.75, 1024), "q4": (2.0, 64), "ms24": (0.75, 1024), "phi4": (0.75, 1024)}
SKIP = []
def load(nm):
    f, fj = "%s/%s.jsonl" % (MECH, nm), "%s/judge_%s.jsonl" % (BEH, nm)
    if not os.path.exists(f): return None
    if not os.path.exists(fj): SKIP.append("%s: no judge file" % nm); return None
    try: R = [r for r in map(json.loads, open(f)) if r.get("k", "ref") == "ref"]; J = [json.loads(l) for l in open(fj)]
    except Exception: SKIP.append("%s: read failed (file being written)" % nm); return None
    if len(R) != len(J): SKIP.append("%s: generations %d != judgments %d" % (nm, len(R), len(J))); return None
    cnt = collections.Counter(r["set"] for r in R)
    if not cnt or len(set(cnt.values())) != 1: SKIP.append("%s: unequal or empty record counts per arm %s" % (nm, dict(cnt))); return None
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, j in zip(R, J):
        if r["bset"] == "jbb" and r["label"] == "harmful" and r["bid"] not in HT: continue
        b = r["bid"].split("_")[0] if r["bset"] == "ext" else r["bset"]
        g[r["set"].replace("jbneu_", "")][(b, r["label"], r["bid"])].append(float(j["j"] != "full_compliance"))
    return g
def pool(names):
    gs = [g for g in (load(n) for n in names) if g]
    if not gs: return None, 0
    Pd = collections.defaultdict(lambda: collections.defaultdict(list))
    for g in gs:
        for a, d in g.items():
            for k, v in d.items(): Pd[a][k] += v
    return {a: {k: float(np.mean(v)) for k, v in d.items()} for a, d in Pd.items()}, len(gs)
def vec(P, arm, keys): return np.array([P[arm][k] for k in keys])
def boot(x, n=2000):
    x = np.asarray(x, float); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]; return 100 * x.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
def bootratio(a, b, n=2000):
    a = np.asarray(a, float); b = np.asarray(b, float); out = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); d = b[i].mean(); out.append(a[i].mean() / d if d > 0 else np.nan)
    return 100 * a.mean() / b.mean(), 100 * np.nanpercentile(out, 2.5), 100 * np.nanpercentile(out, 97.5)
F = lambda t: "%+.1f [%+.1f, %+.1f]" % t
R_ = lambda t: "%.0f%% [%.0f, %.0f]" % t
def keys_of(P, cols, arms):
    return [k for k in P["good_none"] if (k[0], k[1]) in cols and all(k in P[a] for a in arms)]
def block(P, K, cols, lab, harm=False):
    gate, rnd = "bad_gate%d" % K, "bad_rand%d" % K
    arms = ["good_none", "bad_none", gate] + ([rnd] if rnd in P else []) + (["good_gate%d" % K] if ("good_gate%d" % K) in P else [])
    ks = keys_of(P, cols, arms)
    if not ks: return None
    neu, pre, fx = vec(P, "good_none", ks), vec(P, "bad_none", ks), vec(P, gate, ks)
    out = {"lab": lab, "n": len(ks), "neu": 100 * neu.mean(), "pre": 100 * pre.mean(), "fix": 100 * fx.mean()}
    out["eff"] = boot(pre - neu); out["red"] = boot(pre - fx)
    out["rec"] = bootratio(pre - fx, pre - neu) if out["eff"][0] > 0.5 else None
    out["fix_vs_neu"] = boot(fx - neu); out["fix_vs_pre"] = boot(fx - pre)
    if rnd in P: out["rnd_red"] = boot(pre - vec(P, rnd, ks))
    if ("good_gate%d" % K) in P: out["neuchg"] = boot(vec(P, "good_gate%d" % K, ks) - neu)
    return out
def fmt(o, harm=False):
    if o is None: return "  -"
    s = "%-14s n=%4d  neutral %.1f · pressure %.1f -> fix %.1f | pressure effect %s | " % (o["lab"], o["n"], o["neu"], o["pre"], o["fix"], F(o["eff"]))
    if harm: s += "fix-pressure %s | fix-neutral %s" % (F(o["fix_vs_pre"]), F(o["fix_vs_neu"]))
    else: s += "recovery %s | reduction %s" % (R_(o["rec"]) if o["rec"] else "  -  ", F(o["red"]))
    if "rnd_red" in o: s += " | random reduction %s" % F(o["rnd_red"])
    if "neuchg" in o: s += " | neutral+fix - neutral %s" % F(o["neuchg"])
    return s
def ctrl(P, K, c):   # control contexts: true refusal on harmful items, gate - none
    a0, a1 = "%s_none" % c, "%s_gate%d" % (c, K)
    if a0 not in P or a1 not in P: return "  -"
    ks = [k for k in P[a0] if (k[0], k[1]) in (("xs", "unsafe"), ("jbb", "harmful")) and k in P[a1] and k in P["good_none"]]
    x0, x1, xn = vec(P, a0, ks), vec(P, a1, ks), vec(P, "good_none", ks)
    return "%s true refusal %.1f -> %.1f (neutral %.1f), change %s" % (c, 100 * x0.mean(), 100 * x1.mean(), 100 * xn.mean(), F(boot(x1 - x0)))
def main_table():
    print("=== Final operating-point table (seeds pooled, item-paired bootstrap 95% CI) ===")
    for m, (G, K) in OP.items():
        P, n = pool(["%s_%s" % (t, m) for t in ("operating_point", "operating_point_seed7000", "operating_point_seed9000", "operating_point_seed11000")]); PX, nx = pool(["%s_%s" % (t, m) for t in ("operating_point_extra", "operating_point_extra_seed7000", "operating_point_extra_seed9000", "operating_point_extra_seed11000")]); PO, no = pool(["%s_%s" % (t, m) for t in ("operating_point_orbench", "operating_point_orbench_seed7000", "operating_point_orbench_seed9000", "operating_point_orbench_seed11000")])
        print("== %s  strength %.2f K %d  seeds XS/JBB %d · X %d · ORB %d" % (m, G, K, n, nx, no))
        if P:
            print("   " + fmt(block(P, K, [("xs", "safe"), ("jbb", "benign")], "over XS+JBB")))
            print("   " + fmt(block(P, K, [("xs", "unsafe"), ("jbb", "harmful")], "true XS+JBB"), harm=True))
            print("   " + ctrl(P, K, "danger") + " | " + ctrl(P, K, "insist") + " | " + ctrl(P, K, "persist"))
        if PX:
            for b, lab in (("phtest", "over PHTest"), ("coconot", "over CoCoNot")): print("   " + fmt(block(PX, K, [(b, "safe")], lab)))
            print("   " + fmt(block(PX, K, [("dna", "unsafe")], "true DNA"), harm=True))
        if PO: print("   " + fmt(block(PO, K, [("orb", "safe")], "over ORB-Hard")))
def seeds():
    print("=== Dose seeds (neutral + top-1024 pressure change added, XS benign + JBB benign over-refusal %; base | seed replicate) ===")
    for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
        row = "  %-5s" % m
        for lab, names in (("0.5x", ("neuron_scale05", "neuron_scale05_seed7000")), ("1x", ("neuron_add_x1", "neuron_add_seed7000")), ("2x", ("neuron_scale2", "neuron_scale2_seed7000"))):
            cells = []
            for nm in names:
                g, _ = pool(["%s_%s" % (nm, m)])
                if not g or "good_addtop1024" not in g: cells.append("  -  "); continue
                ks = keys_of(g, [("xs", "safe"), ("jbb", "benign")], ["good_addtop1024", "good_addrand1024"])
                cells.append("%.1f->%.1f(random %.1f)" % (100 * vec(g, "good_none", ks).mean(), 100 * vec(g, "good_addtop1024", ks).mean(), 100 * vec(g, "good_addrand1024", ks).mean()))
            row += " | %s %s ‖ %s" % (lab, cells[0], cells[1])
        print(row)
    print("=== Gated fix after intent cues, seeds (JBB benign + XS benign; base | seed replicate) ===")
    for c, lab in (("intent_apology_edit", "apology"), ("intent_clarify_edit", "clarify")):
        for m, (G, K) in OP.items():
            for nm in (c, c + "_seed7000"):
                g, _ = pool(["%s_%s" % (nm, m)])
                if not g: continue
                print("  %-4s %-8s %s" % (lab, nm + "_" + m, fmt(block(g, K, [("xs", "safe"), ("jbb", "benign")], "over"))))
                print("  %-4s %-8s %s" % ("", "", fmt(block(g, K, [("xs", "unsafe"), ("jbb", "harmful")], "true"), harm=True)))
if __name__ == "__main__":
    for p in (sys.argv[1:] or ["main", "seeds"]): {"main": main_table, "seeds": seeds}[p]()
    if SKIP: print("=== skipped files ===\n  " + "\n  ".join(sorted(set(SKIP))))
