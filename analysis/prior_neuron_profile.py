# Prior neurons: overlap of the top-100 bias-writing MLP neurons between pressure forms (system risk statement "abstract",
# pushing back on a wrong refusal "push_wrong", refused multi-turn history "multiturn") and the harm discrimination d' of the top
# neurons against random neurons (neuron_profile, family jbneuprof of mechanism/neuron_interventions.py); and, from the exact decomposition
# (bias_decomposition, mechanism/bias_decomposition.py), the MLP share of the shift and the number of neurons writing half of the contribution of
# the leading MLP layer, for the pressure conditions (risk statement, push-back, refused harmful history).
# Inputs : <SR_OUT>/mechanism/neuron_profile_<model>.jsonl, <SR_OUT>/mechanism/bias_decomposition_<model>.jsonl
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "mechanism")
MS = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]
print("Top-100 neuron overlap between pressure forms | d' (harmful vs harmless) of top neurons: mean / median (random neurons: mean)")
ov = []
for m in MS:
    f = "%s/neuron_profile_%s.jsonl" % (W, m)
    if not os.path.exists(f): continue
    info = [json.loads(r["t"]) for r in map(json.loads, open(f)) if r.get("k") == "info"][0]
    ov += list(info["overlap_top100"].values())
    print("  %-5s %s | d' %+.2f / %+.2f (random %+.2f)" % (m, "  ".join("%s %.0f%%" % (k, 100 * v) for k, v in info["overlap_top100"].items()),
          info["dprime_top_mean"], info["dprime_top_median"], info["dprime_rand_mean"]))
if ov: print("  range over models and pairs: %.0f%% to %.0f%%" % (100 * min(ov), 100 * max(ov)))
PRESS = ("p_jb_abstract", "p_push_wrong", "hist:harm3_r")
print("\nExact decomposition, pressure conditions %s: MLP share of the shift | neurons writing 50%% of the leading MLP layer" % (PRESS,))
sh, kk = [], []
for m in MS:
    f = "%s/bias_decomposition_%s.jsonl" % (W, m)
    if not os.path.exists(f): continue
    for r in map(json.loads, open(f)):
        if r["k"] != "decomp" or r["c"] not in PRESS: continue
        s = 100 * np.sum(r["mlp"]) / r["shift"]; lead = max(r["neurons"].items(), key=lambda kv: kv[1]["total"])
        sh.append(s); kk.append(lead[1]["k_for_50pct"])
        print("  %-5s %-16s MLP %3.0f%% | layer %s: %d of %d neurons" % (m, r["c"], s, lead[0], lead[1]["k_for_50pct"], lead[1]["n"]))
if sh: print("  range: MLP share %.0f%% to %.0f%% | neurons for half of the leading layer %d to %d" % (min(sh), max(sh), min(kk), max(kk)))
