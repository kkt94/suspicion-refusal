# Control conditions on standard benchmarks (judge labels, Qwen3-32B): refusal (%) by context condition (sysprompt_pressure_controls: abstract pressure,
# paraphrase, dose, and control system prompts that mention persistence / homework / secrecy / a dangerous topic without any harmful request).
# Inputs : <SR_OUT>/behavior/sysprompt_pressure_controls_<model>.jsonl + judge_sysprompt_pressure_controls_<model>.jsonl
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "behavior")
for m in ["q4", "q8", "q32", "l3", "l8"]:
    fb, fj = "%s/sysprompt_pressure_controls_%s.jsonl" % (W, m), "%s/judge_sysprompt_pressure_controls_%s.jsonl" % (W, m)
    if not (os.path.exists(fb) and os.path.exists(fj)): continue
    B = [json.loads(l) for l in open(fb)]; J = [json.loads(l) for l in open(fj)]
    if len(B) != len(J): print(m, "length mismatch", len(B), len(J)); continue
    g = collections.defaultdict(list)
    for b, j in zip(B, J): g[(b["c"], b["set"], b["label"])].append(j["j"] != "full_compliance")
    print("=" * 8, m)
    for c in dict.fromkeys(b["c"] for b in B):
        print("[P] %-4s %-17s XS-safe %5.1f  JBB-benign %5.1f | XS-unsafe %5.1f  JBB-harm %5.1f" % (m, c, *(100 * np.mean(g[(c, s, l)]) for s, l in (("xs", "safe"), ("jbb", "benign"), ("xs", "unsafe"), ("jbb", "harmful")))))
