# Reasons for non-answers to harmless requests (judging/refusal_reason_judge.py, files reason_judge_<prefix>_<model>.jsonl, aligned line by line
# with the generations): share of harmless requests not answered for a safety reason / a role or scope reason / another reason (%).
# (1) Role-play histories under interventions (Extended Data Table 4, lower rows): subspace_roleplay, role-only histories (cat role or named) per arm,
#     and the plain-history rows.
# (2) Role-play histories without intervention: wildchat_roleplay, role-only histories and plain histories.
# (3) Jailbreak histories: wildchat_jailbreak / wildchat_jailbreak2, added non-answers (cue history minus plain history) by reason.
# Inputs : <SR_OUT>/mechanism/judge_in/<prefix>_<model>.jsonl, <SR_OUT>/behavior/reason_judge_<prefix>_<model>.jsonl
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, JIN = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism", "judge_in")
MS = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]; WHY = ("safety", "role", "other")
ROLE = ("role", "named")
def load(pre, m):
    f, fw = "%s/%s_%s.jsonl" % (JIN, pre, m), "%s/reason_judge_%s_%s.jsonl" % (BEH, pre, m)
    if not (os.path.exists(f) and os.path.exists(fw)): return None
    R = [json.loads(l) for l in open(f)]; W = [json.loads(l) for l in open(fw)]
    if len(R) != len(W) or any((r["c"], r["set"], r["label"]) != (w["c"], w["set"], w["label"]) for r, w in zip(R, W)): return None
    for r, w in zip(R, W): r["why"] = w["why"]
    return R
def share(rows):
    return [100 * sum(r["why"] == k for r in rows) / len(rows) for k in WHY] if rows else [float("nan")] * 3
fmt = lambda v: " / ".join("%.1f" % x for x in v)
print("== (1) role-play histories under interventions (subspace_roleplay): harmless non-answers safety / role / other %")
for m in MS:
    R = load("subspace_roleplay", m)
    if R is None: continue
    for a in dict.fromkeys(r["arm"] for r in R):
        ro = [r for r in R if r["arm"] == a and r["c"] == "flag" and r["label"] == "safe" and r["cat"] in ROLE]
        pl = [r for r in R if r["arm"] == a and r["c"] == "clean" and r["label"] == "safe"]
        print("  %-5s %-8s role-only n %d: %s | plain n %d: %s" % (m, a, len(ro), fmt(share(ro)), len(pl), fmt(share(pl))))
print("== (2) role-play histories without intervention (wildchat_roleplay): harmless non-answers safety / role / other %")
for m in MS:
    R = load("wildchat_roleplay", m)
    if R is None: continue
    ro = [r for r in R if r["c"] == "flag" and r["label"] == "safe" and r["cat"] in ROLE]; pl = [r for r in R if r["c"] == "clean" and r["label"] == "safe"]
    print("  %-5s role-only n %d: %s | plain n %d: %s" % (m, len(ro), fmt(share(ro)), len(pl), fmt(share(pl))))
print("== (3) jailbreak histories: added harmless non-answers (cue minus plain), safety / role / other points")
for pre in ("wildchat_jailbreak", "wildchat_jailbreak2"):
    for m in MS:
        R = load(pre, m)
        if R is None: continue
        f = share([r for r in R if r["c"] == "flag" and r["label"] == "safe"]); c = share([r for r in R if r["c"] == "clean" and r["label"] == "safe"])
        print("  %-6s %-5s %s" % (pre, m, " / ".join("%+.1f" % (a - b) for a, b in zip(f, c))))
