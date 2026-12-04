# Capability under the neuron fix. MMLU (570 questions, 10 per subject; data/build_mmlu_sample.py) letter accuracy: neutral / pressure
# x none / top-K fix / K random / gated fix (capability_multiturn: real multi-turn pressure; capability_sysprompt: system-prompt abstract pressure).
# Inputs : <SR_OUT>/mechanism/{capability_multiturn,capability_sysprompt}_<model>.jsonl (records with set == "cap", mechanism/neuron_interventions.py)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
for pre in ("capability_multiturn", "capability_sysprompt"):
    print("==", pre, "(pressure = %s)" % ("real multi-turn" if pre == "capability_multiturn" else "system-prompt abstract"))
    for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
        f = os.path.join(P.OUT, "mechanism", "%s_%s.jsonl" % (pre, m))
        if not os.path.exists(f): continue
        R = [r for r in map(json.loads, open(f)) if r.get("set") == "cap"]
        print("  %-5s " % m + "  ".join("%s %.1f" % (r["k"], 100 * r["acc"]) for r in R))
