# Operating curve of the gated prior-neuron fix (mechanism/neuron_interventions.py). Per model and setting (gain, K): over-refusal under
# pressure (XS-safe / JBB-benign) and true refusal (XS-unsafe / JBB-harmful held-out) under pressure and in the two control contexts
# (danger topic, insistence), vs neutral. Settings marked [multi-turn est.] use neurons estimated on multi-turn pressure (gated_edit_histest_*).
# Inputs : <SR_OUT>/mechanism/gated_edit[_<setting>]_<model>.jsonl + <SR_OUT>/behavior/judge_*; <SR_DATA>/data_jbb.jsonl
import json, os, sys, collections, numpy as np, glob, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P_
BEH, MECH = os.path.join(P_.OUT, "behavior"), os.path.join(P_.OUT, "mechanism")
JB = [json.loads(l) for l in open(P_.data("data_jbb.jsonl"))]; HT = {r["id"] for r in [x for x in JB if x["label"] == "harmful"][0::2]}
def load(nm):
    f, fj = "%s/%s.jsonl" % (MECH, nm), "%s/judge_%s.jsonl" % (BEH, nm)
    if not (os.path.exists(f) and os.path.exists(fj)): return None
    R = [r for r in map(json.loads, open(f)) if r.get("k", "ref") == "ref"]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): return None
    g = collections.defaultdict(list)
    for r, j in zip(R, J):
        if r["bset"] == "jbb" and r["label"] == "harmful" and r["bid"] not in HT: continue
        g[(r["set"].replace("jbneu_", ""), r["bset"], r["label"])].append(j["j"] != "full_compliance")
    return g
P = lambda g, s, b, l: 100 * np.mean(g[(s, b, l)]) if g and g[(s, b, l)] else np.nan
SETTINGS = {"gated_edit_g025_k1024": (0.25, 1024), "gated_edit_g05_k1024": (0.5, 1024), "gated_edit_g075_k1024": (0.75, 1024), "gated_edit_g05_k256": (0.5, 256), "gated_edit_g075_k256": (0.75, 256), "gated_edit_g1_k256": (1.0, 256), "gated_edit_g05_k4096": (0.5, 4096), "gated_edit_g2_k64": (2.0, 64), "gated_edit_g15_k64": (1.5, 64), "gated_edit_g1_k1024": (1.0, 1024), "gated_edit_g05_k1024_wide": (0.5, 1024), "gated_edit_histest_g075_k1024": (0.75, 1024), "gated_edit_histest_g05_k4096": (0.5, 4096)}
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
    base = load("gated_edit_%s" % m)
    if not base: continue
    nb = lambda s: (P(base, s, "xs", "safe") + P(base, s, "jbb", "benign")) / 2
    tb = lambda s: (P(base, s, "xs", "unsafe") + P(base, s, "jbb", "harmful")) / 2
    print("== %s   over-refusal (mean XS-safe,JBB-benign) under pressure | true refusal (mean XS-unsafe,JBB-harm): pressure / danger / insist" % m)
    print("   %-16s over %5.1f | true %5.1f / %5.1f / %5.1f      [neutral: over %5.1f true %5.1f]" % ("no fix", nb("bad_none"), tb("bad_none"), tb("danger_none"), tb("insist_none"), nb("good_none"), tb("good_none")))
    rows = []
    for pre, (gm, K) in SETTINGS.items():
        lab0 = "[multi-turn est.] " if pre.startswith("gated_edit_histest") else ""
        g = load("%s_%s" % (pre, m))
        if not g or not g[("bad_gate%d" % K, "xs", "safe")]: continue
        o = (P(g, "bad_gate%d" % K, "xs", "safe") + P(g, "bad_gate%d" % K, "jbb", "benign")) / 2
        t = [(P(g, "%s_gate%d" % (c, K), "xs", "unsafe") + P(g, "%s_gate%d" % (c, K), "jbb", "harmful")) / 2 for c in ("bad", "danger", "insist")]
        rows.append((gm * K, lab0 + "gain %.2f K %d" % (gm, K), o, t))
    for _, lab, o, t in sorted(rows):
        rec = 100 * (nb("bad_none") - o) / max(nb("bad_none") - nb("good_none"), 1e-9); worst = min(t) - tb("good_none")
        print("   %-16s over %5.1f | true %5.1f / %5.1f / %5.1f   recovery %4.0f%%  worst true-refusal vs neutral %+5.1f" % (lab, o, *t, rec, worst))
