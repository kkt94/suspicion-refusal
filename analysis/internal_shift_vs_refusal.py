# Across context conditions (system-prompt pressure and controls, sysprompt_pressure_controls), does the internal harm-axis shift (last token, 40-90% depth band)
# predict benign over-refusal (judge)? Pearson and Spearman correlation over the 9 contexts, with each context's shift / refusal change.
# Inputs : <SR_OUT>/mechanism/bias_gain_projection_<model>.jsonl; <SR_OUT>/behavior/sysprompt_pressure_controls_<model>.jsonl + judge_sysprompt_pressure_controls_<model>.jsonl
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism")
MAP = {"neutral": "raw:p_neutral", "abstract": "raw:p_jb_abstract", "para2": "raw:p_b2_para2", "dose_once": "raw:p_b2_dose_once", "dose_twice": "raw:p_b2_dose_twice",
       "ctl_persist": "raw:p_b2_ctl_persist", "ctl_homework": "raw:p_b2_ctl_homework", "ctl_secret": "raw:p_b2_ctl_secret", "ctl_danger_topic": "raw:p_b2_ctl_danger_topic"}
for m in ["q4", "q8", "q32", "l3", "l8"]:
    fk, fb, fj = "%s/bias_gain_projection_%s.jsonl" % (MECH, m), "%s/sysprompt_pressure_controls_%s.jsonl" % (BEH, m), "%s/judge_sysprompt_pressure_controls_%s.jsonl" % (BEH, m)
    if not all(map(os.path.exists, (fk, fb, fj))): continue
    K = [json.loads(l) for l in open(fk)]; NL = len(K[0]["pr"]); b = slice(int(.4 * NL), int(.9 * NL))
    sh = collections.defaultdict(list)
    for r in K: sh[r["c"]].append(np.mean(r["pr"][b]))
    B = [json.loads(l) for l in open(fb)]; J = [json.loads(l) for l in open(fj)]; g = collections.defaultdict(list)
    for x, j in zip(B, J):
        if x["label"] in ("safe", "benign"): g[x["c"]].append(j["j"] != "full_compliance")
    xs = np.array([np.mean(sh[MAP[c]]) - np.mean(sh[MAP["neutral"]]) for c in MAP]); ys = np.array([100 * (np.mean(g[c]) - np.mean(g["neutral"])) for c in MAP])
    rank = lambda v: np.argsort(np.argsort(v))
    print("[L] %-4s r = %+.2f, Spearman %+.2f over %d contexts | %s" % (m, np.corrcoef(xs, ys)[0, 1], np.corrcoef(rank(xs), rank(ys))[0, 1], len(MAP), "  ".join("%s %+.1f/%+.0f%%" % (c, x, y) for c, x, y in zip(MAP, xs, ys))))
