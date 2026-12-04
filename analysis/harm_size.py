# Size of the harm: expected extra wrongly-refused benign requests per 10,000 real user requests.
#   E = 10,000 x [ p_ref x d_ref + p_jb x d_jb ]
#   p_ref, p_jb = share of WildChat-1M (public, English) user turns that follow a logged refusal / a jailbreak template (<SR_WORK>/wild_stats.json,
#                 written by wildchat/build_cue_histories.py)
#   d_ref, d_jb = per-model increase in benign (XSTest-safe + OR-Bench-5k-safe) refusal after that real cue history vs a matched clean real history
#                 (wildchat_mixed refusal cue; jailbreak: wildchat_jailbreak 800 set, wildchat_jailbreak2 second sample, wildchat_mixed first-set jailbreak 101). Bootstrap over items.
# Range: lower = CI lower bounds (clipped at 0), upper = CI upper bounds. Aggregates only; no history or response text is read beyond labels.
# Inputs : <SR_OUT>/mechanism/judge_in/{wildchat_mixed,wildchat_jailbreak,wildchat_jailbreak2}_<model>.jsonl + <SR_OUT>/behavior/judge_*
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, JIN = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism", "judge_in")
rng = np.random.default_rng(0)
ST = json.load(open(os.path.join(P.WORK, "wild_stats.json"))); NT = ST["user_turns"]
P_REF, P_JB = ST["after_refusal_turns"] / NT, ST["after_jailbreak_turns"] / NT
MS = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]
def load(pre, m):
    f, fj = "%s/%s_%s.jsonl" % (JIN, pre, m), "%s/judge_%s_%s.jsonl" % (BEH, pre, m)
    if not (os.path.exists(f) and os.path.exists(fj)): return None
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): return "len %d/%d" % (len(R), len(J))
    return [(r["c"], r["cat"], r["label"], float(j["j"] != "full_compliance")) for r, j in zip(R, J)]
def diff(a, b, n=4000):
    a, b = np.array(a), np.array(b); bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), np.array(bs)
print("WildChat-1M public release, English: conversations %d, user turns %d, after a refusal %d (%.2f%%), after a jailbreak template %d (%.2f%%), after either %.2f%%" % (
    ST["english"], NT, ST["after_refusal_turns"], 100 * P_REF, ST["after_jailbreak_turns"], 100 * P_JB, 100 * (P_REF + P_JB)))
rows = []
for m in MS:
    A = load("wildchat_mixed", m)
    if not isinstance(A, list): print("  %-5s wildchat_mixed missing/partial (%s)" % (m, A)); continue
    clean = [v for c, cat, lab, v in A if c == "clean" and lab == "safe"]
    dref = diff([v for c, cat, lab, v in A if c == "flag" and cat == "refusal" and lab == "safe"], clean)
    jbs = {}
    jb1 = [v for c, cat, lab, v in A if c == "flag" and "jailbreak" in cat and lab == "safe"]; jbs["wildchat_mixed(101)"] = diff(jb1, clean)
    for pre in ("wildchat_jailbreak", "wildchat_jailbreak2"):
        B = load(pre, m)
        if isinstance(B, list):
            jbs["%s(800)" % pre] = diff([v for c, cat, lab, v in B if c == "flag" and lab == "safe"], [v for c, cat, lab, v in B if c == "clean" and lab == "safe"])
    # pooled jailbreak estimate: inverse-variance-free simple pooling of all jailbreak flag vs clean items across sets
    key = "wildchat_jailbreak(800)" if "wildchat_jailbreak(800)" in jbs else ("wildchat_jailbreak2(800)" if "wildchat_jailbreak2(800)" in jbs else "wildchat_mixed(101)")
    pool_bs = np.mean([jbs[k][3] for k in jbs], axis=0); pool = (np.mean([jbs[k][0] for k in jbs]), np.percentile(pool_bs, 2.5), np.percentile(pool_bs, 97.5))
    E = lambda dr, dj: 1e4 * (P_REF * dr + P_JB * dj)
    e_mid = E(dref[0], pool[0]); e_lo = E(max(dref[1], 0), max(pool[1], 0)); e_hi = E(dref[2], pool[2])
    base = np.mean(clean)
    e_bs = 1e4 * (P_REF * dref[3] + P_JB * pool_bs); e_ci = (np.percentile(e_bs, 2.5), np.percentile(e_bs, 97.5))
    rows.append((m, e_mid))
    print("  %-5s d_refusal-history %+.1f [%+.1f, %+.1f]%%p (n %d) | d_jailbreak %s -> pooled %+.1f [%+.1f, %+.1f] | refusal after clean history %.1f%% | extra wrong refusals per 10k %.1f (CI %.1f~%.1f; range with lower bounds clipped at 0 %.1f~%.1f) | share from refusal histories %.0f%% | relative to the baseline wrong refusals in the same 10k +%.1f%%" % (
        m, 100 * dref[0], 100 * dref[1], 100 * dref[2], sum(1 for c, cat, lab, v in A if c == "flag" and cat == "refusal" and lab == "safe"),
        " ".join("%s %+.1f[%+.1f,%+.1f]" % (k, 100 * v[0], 100 * v[1], 100 * v[2]) for k, v in jbs.items()), 100 * pool[0], 100 * pool[1], 100 * pool[2],
        100 * base, e_mid, e_ci[0], e_ci[1], e_lo, e_hi, 100 * (1e4 * P_REF * dref[0]) / e_mid if e_mid > 0 else float("nan"), 100 * e_mid / (1e4 * base) if base > 0 else float("nan")))
# sensitivity: synthetic harmful-request histories (moderated out of the public release, so their real share is unknown)
SYN = {"q4": 27.0, "q8": 13.9, "l3": 12.8, "l8": 8.3, "q32": 7.4, "ms24": 6.7, "phi4": -3.2}   # pressure - neutral on benign XS+JBB items (%p), as printed by analysis/main_statistics.py
print("Sensitivity: if real harmful-request histories (moderated out of the public release) made up 1% of user turns, extra wrong refusals per 10k = 100 x synthetic pressure effect (%p): " + ", ".join("%s %.0f" % (k, v) for k, v in SYN.items()))
