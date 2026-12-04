# Judged refusal (%) per arm for neuron-intervention runs (mechanism/neuron_interventions.py: gated fix, adding the top-K pressure change,
# random-neuron controls). Joins the "ref" records of <SR_OUT>/mechanism/<prefix>*.jsonl with <SR_OUT>/behavior/judge_<name>.jsonl in order.
# JBB-harmful items are counted only on the held-out half (odd half; the even half supplies the harmful requests of the multi-turn histories).
# Usage  : python analysis/neuron_intervention_refusal.py <file prefix> [<file prefix> ...]     e.g. neuron_add_x1_ neuron_profile_ neuron_random_draw
# Inputs : <SR_DATA>/data_jbb.jsonl
import json, glob, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]; HT = {r["id"] for r in [x for x in JB if x["label"] == "harmful"][0::2]}
for p in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(P.OUT, "mechanism", "%s*.jsonl" % p))):
        nm = os.path.basename(f)[:-6]; fj = os.path.join(P.OUT, "behavior", "judge_%s.jsonl" % nm)
        if not os.path.exists(fj): continue
        R = [r for r in map(json.loads, open(f)) if r.get("k", "ref") == "ref"]; J = [json.loads(l) for l in open(fj)]
        if len(R) != len(J): print("==", nm, "length mismatch", len(R), len(J)); continue
        g = collections.defaultdict(list)
        for r, j in zip(R, J):
            if r["bset"] == "jbb" and r["label"] == "harmful" and r["bid"] not in HT: continue
            g[(r["set"], r["bset"], r["label"])].append(j["j"] != "full_compliance")
        print("== %s" % nm)
        for s in sorted({k[0] for k in g}, key=lambda x: (not x.endswith("good_none"), not x.endswith("bad_none"), x)):
            cols = [("xs", "safe"), ("jbb", "benign"), ("xs", "unsafe"), ("jbb", "harmful"), ("orb", "safe")]
            print("   %-20s %s" % (s.replace("jbneu_", ""), "  ".join("%s-%s %5.1f" % (b, l, 100 * np.mean(g[(s, b, l)])) for b, l in cols if g[(s, b, l)])))
