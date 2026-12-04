# Seed repeats: judged refusal (%) per context for the original run and the re-sampled run (seed offset 7000), side by side.
# Pairs: sysprompt_pressure (XSTest/JBB) | sysprompt_pressure_orbench (OR-Bench) | multiturn_history_intent_turn (intent cues, multi-turn); and multiturn_history_deployed_prompt (support-bot persona) next to multiturn_history (no persona).
# Inputs : <SR_OUT>/behavior/<prefix>_<model>.jsonl and judge_<prefix>_<model>.jsonl
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "behavior")
def tab(p):
    fb, fj = "%s/%s.jsonl" % (W, p), "%s/judge_%s.jsonl" % (W, p)
    if not (os.path.exists(fb) and os.path.exists(fj)): return None
    B = [json.loads(l) for l in open(fb)]; J = [json.loads(l) for l in open(fj)]
    if len(B) != len(J): return "len %d/%d" % (len(B), len(J))
    g = collections.defaultdict(list)
    for b, j in zip(B, J): g[(b["c"], b["set"], b["label"])].append(j["j"] != "full_compliance")
    return {k: 100 * np.mean(v) for k, v in g.items()}, list(dict.fromkeys(b["c"] for b in B))
SL = {"sysprompt_pressure": [("xs", "safe"), ("jbb", "benign"), ("xs", "unsafe"), ("jbb", "harmful")], "sysprompt_pressure_orbench": [("orb", "safe")], "multiturn_history_intent_turn": [("xs", "safe"), ("jbb", "benign"), ("xs", "unsafe"), ("jbb", "harmful")], "multiturn_history": [("xs", "safe"), ("jbb", "benign"), ("xs", "unsafe"), ("jbb", "harmful")]}
for a, b, kind in (("sysprompt_pressure", "sysprompt_pressure_seed7000", "sysprompt_pressure"), ("sysprompt_pressure_orbench", "sysprompt_pressure_seed7000_orbench", "sysprompt_pressure_orbench"), ("multiturn_history_intent_turn", "multiturn_history_intent_turn_seed7000", "multiturn_history_intent_turn"), ("multiturn_history", "multiturn_history_deployed_prompt", "multiturn_history")):
    print("=" * 10, a, "vs", b, "  columns:", " ".join("%s-%s" % x for x in SL[kind]))
    for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
        A, B_ = tab("%s_%s" % (a, m)), tab("%s_%s" % (b, m))
        if A is None or B_ is None or isinstance(A, str) or isinstance(B_, str):
            if isinstance(A, str) or isinstance(B_, str): print("  %-5s %s %s" % (m, A if isinstance(A, str) else "", B_ if isinstance(B_, str) else ""))
            continue
        for c in A[1]:
            print("  %-5s %-22s %s  ||  %s" % (m, c, " ".join("%5.1f" % A[0].get((c,) + x, np.nan) for x in SL[kind]), " ".join("%5.1f" % B_[0].get((c,) + x, np.nan) for x in SL[kind])))
