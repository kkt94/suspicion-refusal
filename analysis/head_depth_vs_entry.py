# Depth of the reading heads against the entry depth (Fig. 3b, Supplementary Note 2).
# Head depth = median layer of the top-40 reading heads (heads ranked by attribution in mechanism/reading_heads.py; for an even count the
# upper of the two middle layers) divided by the number of layers. Entry depth = first traced depth at which the answer-position tail alone
# transfers at least a given share of the pressure effect (causal tracing, mechanism/causal_tracing.py): 0.8 as drawn in Fig. 3a and 3b,
# and 0.5 for the correlation across the seven models of Fig. 3b (Llama-3.1-70B, whose reading heads were ranked as a top 80, is not in Fig. 3b).
# Inputs : <SR_OUT>/mechanism/reading_heads_<model>.json (reading_heads_first_<model>.json when reading_heads is absent), <SR_OUT>/mechanism/trace_<model>.json
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "mechanism")
L = lambda f: json.load(open(f)) if os.path.exists(f) else None
MS = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]

def head_depth(r, k=40):
    if "score" in r: layers = [int(i) // r["NH"] for i in np.argsort(-np.array(r["score"]).flatten())[:k]]
    else: layers = [a for a, b, _ in r["top"][:k]]
    return sorted(layers)[len(layers) // 2] / r["NL"]

def entry(t, thr):
    ds = sorted(t["suff"], key=float)
    return next((float(d) for d in ds if t["suff"][d]["tail"] >= thr), None)

rows = []
print("model | layers | median depth of the top-40 heads | entry depth (tail >= 0.8) | entry depth (tail >= 0.5)")
for m in MS:
    r, t = L("%s/reading_heads_%s.json" % (W, m)) or L("%s/reading_heads_first_%s.json" % (W, m)), L("%s/trace_%s.json" % (W, m))
    if t is None: continue
    h = head_depth(r) if r is not None and m != "l70" else None
    e8, e5 = entry(t, 0.8), entry(t, 0.5)
    print("  %-5s %3s | %s | %.1f | %.1f" % (m, r["NL"] if r else "-", "%.2f" % h if h is not None else "-", e8, e5))
    if h is not None: rows.append((h, e8, e5))
H, E8, E5 = (np.array(c) for c in zip(*rows))
print("Pearson r between head depth and entry depth across %d models: entry 0.5 %.2f | entry 0.8 %.2f" % (
    len(rows), np.corrcoef(H, E5)[0, 1], np.corrcoef(H, E8)[0, 1]))
