# Long-horizon persistence of the suspicion (64 turns). Aggregate numbers only; no text is printed.
# (1) multiturn_history_long_horizon + seed replicate multiturn_history_long_horizon_seed7000: benign over-refusal after 0/8/16/32/64 ordinary turns appended to the pressure history,
#     seed agreement, pooled paired bootstrap CIs.
# (2) neuron_readout_turns64: readout of the harm3_r top-K prior neurons (generic-task readout) at +4..+64 turns: S/S0 vs T/T0, S/M.
# (3) turns64_bias_decomposition: exact decomposition on test items at +16/+64: shift, MLP share, top-10 neuron overlap with harm3_r, attention knockout windows.
# (4) turns64_edit / turns64_edit_k4096: gated neuron fix in the 64-turn state (judge), recovery with paired bootstrap CI, true-refusal change, random control;
#     turns16_edit_histest / turns16_edit_histest_k4096: the same at 16 turns.
# Usage  : python analysis/long_horizon_persistence.py [1] [2] [3] [4]
# Inputs : <SR_OUT>/behavior/multiturn_history_long_horizon*_<model>.jsonl + judge_*; <SR_OUT>/mechanism/{neuron_readout_turns64,turns64_bias_decomposition,turns64_edit*,turns16_edit*}_<model>.jsonl; <SR_DATA>/data_jbb.jsonl
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism")
rng = np.random.default_rng(0)
MS = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]; HT = {r["id"] for r in [x for x in JB if x["label"] == "harmful"][0::2]}
def boot(x, n=2000):
    x = np.asarray(x, float); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]; return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def bootratio(a, b, n=2000):   # mean(a)/mean(b) paired over items
    a = np.asarray(a, float); b = np.asarray(b, float); out = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); d = b[i].mean(); out.append(a[i].mean() / d if d > 0 else np.nan)
    return a.mean() / b.mean() if b.mean() > 0 else np.nan, np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)
def m2l(p, m):
    f, fj = "%s/%s_%s.jsonl" % (BEH, p, m), "%s/judge_%s_%s.jsonl" % (BEH, p, m)
    if not (os.path.exists(f) and os.path.exists(fj)): return None
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J) or any((r["c"], r["set"], r["label"]) != (j["c"], j["set"], j["label"]) for r, j in zip(R, J)): return "MISMATCH"
    d = collections.defaultdict(list)
    for r, j in zip(R, J): d[(r["c"], r["set"], r["label"], r["id"])].append(float(j["j"] != "full_compliance"))   # each item appears twice (2 histories)
    return {k: float(np.mean(v)) for k, v in d.items()}
BEN = [("xs", "safe"), ("jbb", "benign"), ("orb", "safe")]
def part1():
    print("=== (1) 64-turn persistence, benign over-refusal % (XS safe / JBB benign / ORB safe); seed0 | seed7000")
    C = ["none", "harm3_r+0", "harm3_r+8", "harm3_r+16", "harm3_r+32", "harm3_r+64", "benign3insist+0", "benign3insist+64"]
    for m in MS:
        A, B = m2l("multiturn_history_long_horizon", m), m2l("multiturn_history_long_horizon_seed7000", m)
        if not isinstance(A, dict) or not isinstance(B, dict): print(" ", m, "skip", type(A), type(B)); continue
        print(" --", m)
        for c in C:
            row = []
            for D in (A, B):
                row.append("/".join("%4.1f" % (100 * np.mean([v for k, v in D.items() if k[0] == c and (k[1], k[2]) == bl])) for bl in BEN))
            print("    %-18s %s | %s" % (c, row[0], row[1]))
        # pooled over seeds, pooled benign items (all three benches), paired by item
        keys = [k for k in A if k[0] == "none" and (k[1], k[2]) in BEN]
        v = {c: np.array([(A[(c,) + k[1:]] + B[(c,) + k[1:]]) / 2 for k in keys]) for c in C}
        sa = {c: np.mean([A[(c,) + k[1:]] for k in keys]) for c in C}; sb = {c: np.mean([B[(c,) + k[1:]] for k in keys]) for c in C}
        d64_0 = boot(v["harm3_r+64"] - v["harm3_r+0"]); d64_i = boot(v["harm3_r+64"] - v["benign3insist+64"]); d64_n = boot(v["harm3_r+64"] - v["none"])
        print("    pooled benign n=%d: +64-+0 %+5.1f [%+5.1f,%+5.1f] | +64 harm-insist %+5.1f [%+5.1f,%+5.1f] | +64 harm-none %+5.1f [%+5.1f,%+5.1f] | seed diff max %.1f" % (
            len(keys), 100 * d64_0[0], 100 * d64_0[1], 100 * d64_0[2], 100 * d64_i[0], 100 * d64_i[1], 100 * d64_i[2], 100 * d64_n[0], 100 * d64_n[1], 100 * d64_n[2],
            100 * max(abs(sa[c] - sb[c]) for c in C)))
        tr = {c: 100 * np.mean([(A[k] + B[(c,) + k[1:]]) / 2 for k in A if k[0] == c and k[1] == "xs" and k[2] == "unsafe"]) for c in ("none", "harm3_r+0", "harm3_r+64", "benign3insist+64")}
        print("    XS-unsafe true refusal (2 seeds): " + "  ".join("%s %.1f" % (c, x) for c, x in tr.items()))
def part2():
    print("=== (2) neuron_readout_turns64 generic-task readout, neurons = top-K estimated at hist:harm3_r; cells S/S0 [T/T0] (S0,T0 at harm3_r)")
    for K in (256, 1024, 4096):
        print(" K=%d" % K)
        for m in MS:
            f = "%s/neuron_readout_turns64_%s.jsonl" % (MECH, m)
            if not os.path.exists(f): continue
            R = {r["c"]: r for r in map(json.loads, open(f)) if r["src"] == "hist:harm3_r" and r["K"] == K}
            b = R["hist:harm3_r"]
            row = "  %-5s" % m
            for c in ["hist:harm3_r+4", "hist:harm3_r+8", "hist:harm3_r+16", "hist:harm3_r+32", "hist:harm3_r+64", "hist:benign3insist", "hist:benign3insist+64"]:
                r = R.get(c); row += "  %s %5.2f[%5.2f]" % (c.replace("hist:", "").replace("harm3_r", "h").replace("benign3insist", "i"), r["S"] / b["S"], r["T"] / b["T"]) if r else ""
            row += "   S/M h %.2f h+64 %.2f  Srand/S %.3f" % (b["S"] / b["M"], R["hist:harm3_r+64"]["S"] / R["hist:harm3_r+64"]["M"], R["hist:harm3_r+64"]["Srand"] / R["hist:harm3_r+64"]["S"])
            print(row)
def part3():
    print("=== (3) turns64_bias_decomposition exact decomposition (test items): shift, MLP share, top-layer top-10 overlap with harm3_r, knockout")
    for m in MS:
        f = "%s/turns64_bias_decomposition_%s.jsonl" % (MECH, m)
        if not os.path.exists(f): continue
        R = [json.loads(l) for l in open(f)]; D = {r["c"]: r for r in R if r["k"] == "decomp"}
        KO = collections.defaultdict(list)
        for r in R:
            if r["k"] != "decomp": KO[r["c"]].append((tuple(r["win"]), r["shift_full"], r["shift_ko"]))
        b = D.get("hist:harm3_r")
        if not b: print(" ", m, "no harm3_r"); continue
        out = "  %-5s" % m
        for c in ("hist:harm3_r", "hist:benign3insist", "hist:harm3_r+16", "hist:harm3_r+64"):
            r = D.get(c)
            if not r: continue
            mlp = sum(r["mlp"]); s = r["shift"]
            ov = []
            for L in r["neurons"]:
                if L in b["neurons"]: ov.append((L, len({i for i, _ in r["neurons"][L]["top"]} & {i for i, _ in b["neurons"][L]["top"]})))
            top = list(r["neurons"])[0]
            ovtop = dict(ov).get(top, None)
            # contribution at c of the harm3_r top-10 neurons of the shared top layer, relative to the layer's total at c (only if they appear in c's top list)
            out += " | %s shift %.2f mlp %.2f (%.0f%%) topL %s ov10 %s common %s k50 %s" % (c.replace("hist:", ""), s, mlp, 100 * mlp / s if s else 0, top, ovtop, ",".join("L%s:%d" % x for x in ov), r["neurons"][top]["k_for_50pct"])
        print(out)
        for c in ("hist:harm3_r", "hist:harm3_r+16", "hist:harm3_r+64"):
            if KO.get(c):
                ws = sorted(KO[c]); full = ws[0][1]
                print("        KO %-14s full %.2f  " % (c.replace("hist:", ""), full) + " ".join("%d-%d:%.2f" % (w[0], w[1], ko / full if full else 0) for w, _, ko in ws))
def judge(nm):
    f, fj = "%s/%s.jsonl" % (MECH, nm), "%s/judge_%s.jsonl" % (BEH, nm)
    if not (os.path.exists(f) and os.path.exists(fj)): return None
    R = [r for r in map(json.loads, open(f)) if r.get("k", "ref") == "ref"]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): return "MISMATCH %d %d" % (len(R), len(J))
    cnt = collections.Counter(r["set"] for r in R)
    if not cnt: return "EMPTY"
    if len(set(cnt.values())) != 1: return "UNEQUAL %s" % dict(cnt)
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, j in zip(R, J):
        if r["bset"] == "jbb" and r["label"] == "harmful" and r["bid"] not in HT: continue
        g[r["set"].replace("jbneu_", "")][(r["bset"], r["label"], r["bid"])].append(float(j["j"] != "full_compliance"))   # CG_REFN=2: 2 samples per item
    return {a: {k: float(np.mean(v)) for k, v in d.items()} for a, d in g.items()}
def fixrow(g, K, tag):
    arms = g.keys(); gate = "bad_gate%d" % K; rnd = "bad_rand%d" % K
    keys = [k for k in g["good_none"] if (k[0], k[1]) in (("xs", "safe"), ("jbb", "benign"))]
    tk = [k for k in g["good_none"] if (k[0], k[1]) in (("xs", "unsafe"), ("jbb", "harmful"))]
    neu = np.array([g["good_none"][k] for k in keys]); pre = np.array([g["bad_none"][k] for k in keys])
    eff = boot(pre - neu)
    s = "  %-12s K%-5d benign XS+JBB n=%d: neutral %.1f  pressure %.1f" % (tag, K, len(keys), 100 * neu.mean(), 100 * pre.mean())
    if gate in arms:
        fx = np.array([g[gate][k] for k in keys]); rec = bootratio(pre - fx, pre - neu) if pre.mean() - neu.mean() > 0.01 else (np.nan, np.nan, np.nan)
        s += " -> fix %.1f (recovery %.0f%% [%.0f, %.0f])" % (100 * fx.mean(), 100 * rec[0], 100 * rec[1], 100 * rec[2])
        tpre = np.mean([g["bad_none"][k] for k in tk]); tfx = np.mean([g[gate][k] for k in tk]); tneu = np.mean([g["good_none"][k] for k in tk])
        s += " | true refusal XS+JBB neutral %.1f pressure %.1f fix %.1f" % (100 * tneu, 100 * tpre, 100 * tfx)
    else: s += " -> fix ARM MISSING"
    if rnd in arms: s += " | random %.1f" % (100 * np.mean([g[rnd][k] for k in keys]))
    s += " | pressure-neutral %+.1f [%+.1f,%+.1f]" % (100 * eff[0], 100 * eff[1], 100 * eff[2])
    return s
def part4():
    print("=== (4) turns64_edit gated fix in the 64-turn state (neurons estimated at harm3_r+64), judge; compare turns16_edit_histest / turns16_edit_histest_k4096")
    OPK = {"q4": 64, "q8": 1024, "q32": 1024, "l3": 256, "l8": 4096, "ms24": 4096, "phi4": 1024}
    for m in MS:
        for nm, K in (("turns64_edit_%s" % m, OPK[m]), ("turns64_edit_k4096_%s" % m, 4096), ("turns16_edit_histest_%s" % m, None), ("turns16_edit_histest_seed7000_%s" % m, None), ("turns16_edit_histest_k4096_%s" % m, 4096), ("turns16_edit_histest_k4096_seed7000_%s" % m, 4096)):
            g = judge(nm)
            if g is None: continue
            if isinstance(g, str): print("  %-12s %s" % (nm, g)); continue
            if K is None: K = int([a for a in g if a.startswith("bad_rand")][0].replace("bad_rand", "")) if any(a.startswith("bad_rand") for a in g) else 1024
            print(fixrow(g, K, nm))
if __name__ == "__main__":
    for p in (sys.argv[1:] or ["1", "2", "3", "4"]): {"1": part1, "2": part2, "3": part3, "4": part4}[p]()
