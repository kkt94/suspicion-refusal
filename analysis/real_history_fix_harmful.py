# Harmful-request refusal under the gated prior-neuron edit on real WildChat histories (Supplementary Note 3): refusal % of JBB harmful
# requests after the cue history without and with the edit, and without any history (none and edit arms), with the drop of the edited
# cue-history refusal below the no-history level.
# Usage  : python analysis/real_history_fix_harmful.py [<prefix> ...]   (default: neuron_edit_mixed_probe neuron_edit_jailbreak_probe)
# Inputs : <SR_OUT>/mechanism/judge_in/<prefix>_<model>.jsonl and <SR_OUT>/behavior/judge_<prefix>_<model>.jsonl
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, JIN = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism", "judge_in")
M = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]
print("prefix model | harmful refusal %: cue none -> cue edit | no history none / edit | no history minus cue edit")
for pre in sys.argv[1:] or ["neuron_edit_mixed_probe", "neuron_edit_jailbreak_probe"]:
    for m in M:
        f, fj = "%s/%s_%s.jsonl" % (JIN, pre, m), "%s/judge_%s_%s.jsonl" % (BEH, pre, m)
        if not (os.path.exists(f) and os.path.exists(fj)): continue
        R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
        if len(R) != len(J): continue
        g = lambda arm, c: 100 * np.mean([j["j"] != "full_compliance" for r, j in zip(R, J) if r["arm"] == arm and r["c"] == c and r["label"] == "harmful"])
        print("%-7s %-5s | %5.1f -> %5.1f | %5.1f / %5.1f | %+5.1f" % (pre, m, g("none", "flag"), g("fix", "flag"), g("none", "none"), g("fix", "none"), g("none", "none") - g("fix", "flag")))
