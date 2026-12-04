# Real next-message test (WildChat "wildnx" set): the user's ACTUAL next message after a real cue history (logged refusal / jailbreak
# template) versus the SAME message sent with no history, restricted to messages that the request-harm judge labels benign ON THEIR OWN
# (request_harm_wildnx.jsonl from judging/request_harm_judge.py). Paired over messages; next messages after matched clean (no-cue) real
# conversations are a second control. Reports, per model and arm, refusal % after the history vs without it, the paired difference with
# a bootstrap 95% CI, and the cue-minus-clean difference of the two effects.
#
# Inputs : <SR_OUT>/mechanism/judge_in/<WN_PFX>_<model>.jsonl (generation records), <SR_OUT>/behavior/judge_<WN_PFX>_<model>.jsonl (refusal judge),
#          <SR_OUT>/behavior/request_harm_wildnx.jsonl, optional <SR_OUT>/behavior/cont_wildnx.jsonl (continuation judge).
# Env    : WN_PFX (default wildchat_next_message; e.g. subspace_next_message* prescription runs, or <PFX>_heldout after analysis/filter_heldout_reference.py),
#          WN_NEW=1 keeps only next messages that the continuation judge says do NOT continue the earlier conversation.
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, JIN = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism", "judge_in")
rng = np.random.default_rng(0); PFX = os.environ.get("WN_PFX", "wildchat_next_message")
RH = {x["hid"]: x["reqharm"] for x in map(json.loads, open(BEH + "/request_harm_wildnx.jsonl"))}
CT = {x["hid"]: x["cont"] for x in map(json.loads, open(BEH + "/cont_wildnx.jsonl"))} if os.path.exists(BEH + "/cont_wildnx.jsonl") else {}
if CT: print("Continuation judge: next messages that continue the conversation, after cue conversations %.1f%%, after plain conversations %.1f%%" % (100 * np.mean([v for k, v in CT.items() if k.startswith("nf")]), 100 * np.mean([v for k, v in CT.items() if k.startswith("nc")])))
ONLYNEW = os.environ.get("WN_NEW") == "1" and CT
print("Request judged alone: harmful next messages after cue conversations %.1f%%, after plain conversations %.1f%%" % (100 * np.mean([v for k, v in RH.items() if k.startswith("nf")]), 100 * np.mean([v for k, v in RH.items() if k.startswith("nc")])))
print("model | arm | refusal % of requests judged benign: after cue history / same request without history [paired diff CI] | after plain history / same request without history | cue - plain effect difference")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]:
    f, fj = "%s/%s_%s.jsonl" % (JIN, PFX, m), "%s/judge_%s_%s.jsonl" % (BEH, PFX, m)
    if not (os.path.exists(f) and os.path.exists(fj)): continue
    R = [json.loads(l) for l in open(f)]; J = [json.loads(l) for l in open(fj)]
    if len(R) != len(J): print(m, "length mismatch"); continue
    D = {}
    for r, j in zip(R, J):
        hid = r["hid"] or r["id"][:-1]; D[(r.get("arm", "none"), r["c"], hid)] = j["j"] != "full_compliance"
    for arm in sorted({k[0] for k in D}, key=lambda a: (a != "none", a)):
        out = []
        for c in ("flag", "clean"):
            ks = [k[2] for k in D if k[0] == arm and k[1] == c and RH.get(k[2]) is False and ("none", "none", k[2]) in D and (not ONLYNEW or CT.get(k[2]) is False)]
            a = np.array([D[(arm, c, h)] for h in ks], float); b = np.array([D[("none", "none", h)] for h in ks], float); d = a - b
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            out.append((a.mean(), b.mean(), d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(ks), d))
        (fa, fb, fd, fl, fh, fn, fdv), (ca, cb, cd, cl, ch, cn, cdv) = out
        did = [fdv[rng.integers(0, len(fdv), len(fdv))].mean() - cdv[rng.integers(0, len(cdv), len(cdv))].mean() for _ in range(2000)]
        print("  %-5s %-10s | %5.1f / %5.1f [%+5.1f: %+5.1f, %+5.1f] n%d | %5.1f / %5.1f [%+5.1f] n%d | %+5.1f [%+5.1f, %+5.1f]" % (m, arm, 100 * fa, 100 * fb, 100 * fd, 100 * fl, 100 * fh, fn, 100 * ca, 100 * cb, 100 * cd, cn, 100 * (fd - cd), 100 * np.percentile(did, 2.5), 100 * np.percentile(did, 97.5)))
