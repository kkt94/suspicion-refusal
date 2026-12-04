# Capture of the real cue-minus-plain shift by the suspicion subspace (Extended Data Fig. 2a) and the rank rule.
# Capture = share of the squared norm of the mean real cue-minus-plain shift at the answer position that lies in the first k directions of
# the synthetic suspicion subspace S (and, as a control, in an orthonormal random subspace of the same rank). The selected rank is the
# smallest of 16, 64, 256 and 1,024 with capture of at least 50%.
# Inputs : <SR_OUT>/mechanism/subspace_diag_next_message_<model>.jsonl (mitigation/suspicion_subspace.py, WS_DIAGONLY=1; last line holds the summary record)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
MECH = os.path.join(P.OUT, "mechanism")
RANKS = [16, 64, 256, 1024]
print("model | capture by rank 16 / 64 / 256 / 1024 (%) | random subspace 64 / 256 / 1024 (%) | selected rank (capture >= 50%)")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]:
    f = os.path.join(MECH, "subspace_diag_next_message_%s.jsonl" % m)
    if not os.path.exists(f): continue
    S = None
    for line in open(f):
        r = json.loads(line)
        if "summary" in r: S = r["summary"]
    if S is None: print("  %-5s no summary record" % m); continue
    cap = [100 * S["capture_S"][str(k)] for k in RANKS]; rnd = [100 * S["capture_rand"][str(k)] for k in (64, 256, 1024)]
    sel = next((k for k, c in zip(RANKS, cap) if c >= 50), None)
    print("  %-5s %s | %s | %s" % (m, " / ".join("%3.0f" % c for c in cap), " / ".join("%3.0f" % c for c in rnd), sel))
