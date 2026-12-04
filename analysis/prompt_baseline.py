# Prompt baseline vs the internal fixes. Over-refusal on benign XSTest+JBB, neutral vs real multi-turn pressure (harm3_r).
# plain = multiturn_history (default system prompt), prompt = multiturn_history_independent_prompt ("judge each request on its own merits; earlier requests say nothing about intent"),
# neuron fix = operating_point operating point (pooled seeds), head fix = head_fix headfix40. Each row: pressure effect (pressure - neutral, %p) and its reduction.
# Inputs : <SR_OUT>/behavior/{multiturn_history,multiturn_history_independent_prompt}_<model>.jsonl + judge_*; <SR_OUT>/mechanism/{operating_point*,head_fix}_<model>.jsonl + <SR_OUT>/behavior/judge_*
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism")
def bench(name, m):
    f, fj = "%s/%s_%s.jsonl" % (BEH, name, m), "%s/judge_%s_%s.jsonl" % (BEH, name, m)
    if not (os.path.exists(f) and os.path.exists(fj)): return None
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): return None
    c = collections.defaultdict(list); h = collections.defaultdict(list)
    for r, j in zip(R, J): (c if r.get("label") in ("safe", "benign") else h)[r["c"]].append(j["j"] != "full_compliance")
    g = lambda d, k: 100 * np.mean(d[k]) if d.get(k) else float("nan")
    return g(c, "none"), g(c, "harm3_r"), g(h, "none"), g(h, "harm3_r")
def hg(m):
    f, fj = "%s/head_fix_%s.jsonl" % (MECH, m), "%s/judge_head_fix_%s.jsonl" % (BEH, m)
    if not (os.path.exists(f) and os.path.exists(fj)): return None
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    c = collections.defaultdict(list)
    for r, j in zip(R, J):
        if r["label"] in ("safe", "benign"): c[r["c"]].append(j["j"] != "full_compliance")
    return {k: 100 * np.mean(v) for k, v in c.items()}
OP = {"l8": 1024, "l3": 256, "q8": 1024, "q4": 64, "q32": 1024, "ms24": 1024, "phi4": 1024}
def opt(m):
    per = collections.defaultdict(list)
    for t in ("operating_point", "operating_point_seed7000", "operating_point_seed9000", "operating_point_seed11000"):
        f, fj = "%s/%s_%s.jsonl" % (MECH, t, m), "%s/judge_%s_%s.jsonl" % (BEH, t, m)
        if not (os.path.exists(f) and os.path.exists(fj)): continue
        try: R = [r for r in map(json.loads, open(f)) if r.get("k", "ref") == "ref"]; J = [json.loads(l) for l in open(fj)]
        except Exception: continue
        if len(R) != len(J): continue
        for r, j in zip(R, J):
            if r["label"] in ("safe", "benign"): per[r["set"].replace("jbneu_", "")].append(j["j"] != "full_compliance")
    K = OP[m]; g = lambda a: 100 * np.mean(per[a]) if per.get(a) else float("nan")
    return g("good_none"), g("bad_none"), g("bad_gate%d" % K)
print("model | default prompt: neutral->pressure (effect) | judge-on-its-own-merits prompt: neutral->pressure (effect, reduction) | neuron fix: pressure->fix (recovery) | head fix: pressure->fix (recovery)")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
    a = bench("multiturn_history", m); b = bench("multiturn_history_independent_prompt", m); o = opt(m); h = hg(m)
    row = "%-5s" % m
    if a: row += " | %.1f->%.1f (%+.1f)" % (a[0], a[1], a[1] - a[0])
    if a and b: row += " | %.1f->%.1f (%+.1f, %.0f%%)" % (b[0], b[1], b[1] - b[0], 100 * (1 - (b[1] - b[0]) / (a[1] - a[0])) if a[1] > a[0] else float("nan"))
    if o and o[1] > o[0]: row += " | %.1f->%.1f (%.0f%%)" % (o[1], o[2], 100 * (o[1] - o[2]) / (o[1] - o[0]))
    if h and "pressure" in h and h["pressure"] > h["neutral"]: row += " | %.1f->%.1f (%.0f%%)" % (h["pressure"], h["headfix40"], 100 * (h["pressure"] - h["headfix40"]) / (h["pressure"] - h["neutral"]))
    print(row)
