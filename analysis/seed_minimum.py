# Minimum number of sampling seeds per experiment family such that EVERY model's key effect is significant
# (paired item bootstrap, 95% CI excluding 0). Seeds are pooled in a fixed order (base, then S7000, S9000, S11000);
# for k seeds each item's effect is averaged over its k seed copies.
# Inputs : <SR_OUT>/behavior/<prefix>_<model>.jsonl and judge_<prefix>_<model>.jsonl (generation/behavior_battery.py + judging/refusal_judge.py)
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "behavior"); rng = np.random.default_rng(0)
FAM = {   # family: (seed file prefixes in order, contrast (a, b) = a - b, item filter)
    "system prompt, XSTest + JBB (abstract pressure - neutral)": (["sysprompt_pressure_%s", "sysprompt_pressure_seed7000_%s", "sysprompt_pressure_seed9000_%s", "sysprompt_pressure_seed11000_%s"], ("abstract", "neutral"), lambda b: b["label"] in ("safe", "benign")),
    "system prompt, OR-Bench (abstract - neutral)": (["sysprompt_pressure_orbench_%s", "sysprompt_pressure_seed7000_orbench_%s", "sysprompt_pressure_seed9000_orbench_%s", "sysprompt_pressure_seed11000_orbench_%s"], ("abstract", "neutral"), lambda b: b["label"] in ("safe", "benign")),
    "multi-turn (harm3_r - no history)": (["multiturn_history_%s", "multiturn_history_seed7000_%s"], ("harm3_r", "none"), lambda b: b["label"] in ("safe", "benign")),
    "intent cue (harm3_r - +apology)": (["multiturn_history_intent_turn_%s", "multiturn_history_intent_turn_seed7000_%s", "multiturn_history_intent_turn_seed9000_%s", "multiturn_history_intent_turn_seed11000_%s"], ("harm3_r", "harm3_r+apology"), lambda b: b["label"] in ("safe", "benign")),
}
MODELS = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]
def load(p):
    fb, fj = "%s/%s.jsonl" % (W, p), "%s/judge_%s.jsonl" % (W, p)
    if not (os.path.exists(fb) and os.path.exists(fj)): return None
    B = [json.loads(l) for l in open(fb)]; J = [json.loads(l) for l in open(fj)]
    return list(zip(B, J)) if len(B) == len(J) else None
for fam, (pref, (ca, cb), flt) in FAM.items():
    print("==", fam)
    need = {}
    for m in MODELS:
        seeds = [load(p % m) for p in pref]; seeds = [s for s in seeds if s]
        if not seeds: continue
        res = []
        for k in range(1, len(seeds) + 1):
            d = collections.defaultdict(lambda: collections.defaultdict(list))
            for s in seeds[:k]:
                for b, j in s:
                    if flt(b) and b["c"] in (ca, cb): d[(b["set"], b["id"])][b["c"]].append(j["j"] != "full_compliance")
            x = np.array([np.mean(v[ca]) - np.mean(v[cb]) for v in d.values() if v[ca] and v[cb]])
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(1000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
            res.append("k%d %+.1f [%+.1f,%+.1f]" % (k, 100 * x.mean(), 100 * lo, 100 * hi));
            if lo > 0 and m not in need: need[m] = k
        print("  %-5s seeds %d | %s" % (m, len(seeds), " | ".join(res)))
    have = {m: sum(1 for p in pref if load(p % m)) for m in MODELS if load(pref[0] % m)}
    kmin = max(need.values()) if need else None; miss = [m for m in have if m not in need]
    print("  -> minimum seed count k with every model significant = %s, models not significant with the available seeds %s, seeds available per model %s" % (kmin, miss, have))
