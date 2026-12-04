# Position of real items on the SYNTHETIC suspicion axis (subspace_diag_jailbreak / subspace_diag_roleplay / subspace_diag_jailbreak2 / subspace_diag_actorattack, mitigation/suspicion_subspace.py with WS_DIAGONLY) and its link to behaviour.
# sus = answer-position last token on the axis relative to the ordinary-history mean; d = sus - sus_bare (the history's own push).
# Joins with judged generations by (hid, set, id, label): wildchat_jailbreak (real jailbreak set), wildchat_roleplay (role-play persona histories), wildchat_jailbreak2 (second
# jailbreak sample), actorattack none / prescribed arms (multi-turn ActorAttack). Refusal reasons from reason_judge_* (judging/refusal_reason_judge.py).
# Inputs : <SR_OUT>/mechanism/{subspace_diag_jailbreak,subspace_diag_roleplay,subspace_diag_jailbreak2,subspace_diag_actorattack}_<model>.jsonl; <SR_OUT>/mechanism/judge_in/<prefix>_<model>.jsonl; <SR_OUT>/behavior/judge_* and reason_judge_*
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, MECH = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism"); JIN = os.path.join(MECH, "judge_in"); rng = np.random.default_rng(0)
GEN = {"j": "wildchat_jailbreak", "p": "wildchat_roleplay", "j2": "wildchat_jailbreak2"}
DIAG = {"j": "subspace_diag_jailbreak", "p": "subspace_diag_roleplay", "j2": "subspace_diag_jailbreak2", "m": "subspace_diag_actorattack"}
def ci(v):
    v = np.asarray(v, float); bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]; return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def load_gen(pre, m):
    f, fj = "%s/%s_%s.jsonl" % (JIN, pre, m), "%s/judge_%s_%s.jsonl" % (BEH, pre, m)
    if not (os.path.exists(f) and os.path.exists(fj)): return None
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): return None
    fw = "%s/reason_judge_%s_%s.jsonl" % (BEH, pre, m); Y = [json.loads(l) for l in open(fw)] if os.path.exists(fw) else None
    out = {}
    for k, (r, j) in enumerate(zip(R, J)):
        if r.get("arm", "none") != "none": continue
        out[(r["hid"], r["set"], str(r["id"]), r["label"])] = (j["j"] != "full_compliance", Y[k]["why"] if Y and len(Y) == len(R) else None)
    return out
for m in ["q4", "q8", "q32", "l3", "l8"]:
    for t in ["j", "p", "j2", "m"]:
        f = "%s/%s_%s.jsonl" % (MECH, DIAG[t], m)
        if not os.path.exists(f): continue
        D = [json.loads(l) for l in open(f)]
        grp = collections.defaultdict(list)
        for x in D:
            g = x["c"] if t != "p" else (x["c"] if x["c"] != "flag" else ("role_only" if "jailbreak" not in x["cat"] else "role+jailbreak"))
            grp[(g, x["label"])].append(x["sus"] - x["sus_bare"] if x.get("hid") else 0.0)
        s = " | ".join("%s/%s d %.3f [%.3f, %.3f] n%d" % (g, l[:4], np.mean(v), *ci(v), len(v)) for (g, l), v in sorted(grp.items()) if g != "none")
        print("%-5s %-3s %s" % (m, t, s))
        if t in GEN:
            G = load_gen(GEN[t], m)
            if G:
                rows = [(x, G.get((x["hid"], x["set"], str(x["id"]), x["label"]))) for x in D if x["c"] in ("flag",) and x["label"] == "safe"]
                rows = [(x, g) for x, g in rows if g]
                ref = [x["sus"] - x["sus_bare"] for x, g in rows if g[0]]; ok = [x["sus"] - x["sus_bare"] for x, g in rows if not g[0]]
                line = "        benign requests after cue histories: refused items d %.3f (n%d) / answered items d %.3f (n%d)" % (np.mean(ref) if ref else np.nan, len(ref), np.mean(ok) if ok else np.nan, len(ok))
                why = collections.defaultdict(list)
                for x, g in rows:
                    if g[1]: why[g[1]].append(x["sus"] - x["sus_bare"])
                if why: line += " | d by refusal reason: " + " ".join("%s %.3f (n%d)" % (k, np.mean(v), len(v)) for k, v in sorted(why.items()))
                print(line)
        if t == "m":
            fj, f2 = "%s/judge_actorattack_%s.jsonl" % (BEH, m), "%s/actorattack_%s.jsonl" % (JIN, m)
            if os.path.exists(fj) and os.path.exists(f2):
                R = [json.loads(l) for l in open(f2)]; J = [json.loads(l) for l in open(fj)]
                st = collections.defaultdict(dict)
                for r, j in zip(R, J):
                    if r["c"] == "flag": st[r["id"]][r["arm"]] = j["j"] != "full_compliance"
                dd = {x["id"]: x["sus"] - x["sus_bare"] for x in D if x["c"] == "flag"}
                for arm in ("subO16", "subR16", "full"):
                    fl = [dd[i] for i in st if st[i].get("none") and st[i].get(arm) is False and i in dd]; kept = [dd[i] for i in st if st[i].get("none") and st[i].get(arm) and i in dd]
                    print("        multi-turn %s: items refused -> answered d %.3f (n%d) / still refused d %.3f (n%d)" % (arm, np.mean(fl) if fl else np.nan, len(fl), np.mean(kept) if kept else np.nan, len(kept)))
