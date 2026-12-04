# Reading heads: overlap of the top-40 heads found on a disjoint set of requests (reading_heads_disjoint) and with insist-only histories (reading_heads_insist)
# with the top-40 heads of the default pressure (reading_heads, or reading_heads_first when reading_heads is absent), with the chance expectation 40 x 40 / searched heads
# (layers up to the readout layer); the share of all heads taken by the top 40 (top 80 for Llama-3.1-70B);
# and the share of the harm-axis shift left when only the first user turn (the harmful request) or only the later user turns
# (insistence) are blocked from the reading heads (reading_heads_turn_knockout, knockout).
# Inputs : <SR_OUT>/mechanism/reading_heads{,_first,_disjoint,_insist,_turn_knockout}_<model>.json (mechanism/reading_heads.py)
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "mechanism")
L = lambda f: json.load(open(f)) if os.path.exists(f) else None
def topset(r, k=40):
    if "score" in r: s = np.array(r["score"]).flatten(); return set(int(i) for i in np.argsort(-s)[:k])
    return set(a * r["NH"] + b for a, b, _ in r["top"][:k])
print("model | heads: all / searched | top-k share of all heads | chance | overlap with re-identification on disjoint requests (of 40) | overlap with insist-only histories (of 40) | shift left: first user turn blocked / later user turns blocked")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]:
    b = L("%s/reading_heads_%s.json" % (W, m)) or L("%s/reading_heads_first_%s.json" % (W, m))
    if b is None: continue
    tot = b["NL"] * b["NH"]; srch = (b["Lt"] + 1) * b["NH"]; sb = topset(b); k = 80 if m == "l70" else 40
    q, i, t = (L("%s/%s_%s.json" % (W, p, m)) for p in ("reading_heads_disjoint", "reading_heads_insist", "reading_heads_turn_knockout"))
    f = lambda r: "%d" % len(sb & topset(r)) if r else "n.a."
    ko = t["ko"] if t else None
    print("%-5s | %5d / %5d | top %d %.1f%% | %4.1f | %s | %s | %s" % (m, tot, srch, k, 100 * k / tot, 40 * 40 / srch, f(q), f(i), "%.2f / %.2f" % (ko["userturn_first"], ko["userturn_later"]) if ko else "n.a."))
