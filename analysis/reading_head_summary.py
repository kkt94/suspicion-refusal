# Summary of the reading-head circuit (reading_heads*, mechanism/reading_heads.py): sufficiency / necessity of the top attention heads for the
# pressure-induced harm-axis shift at the answer position, knockout of history segments (user turns / model refusals), overlap of the
# top-40 heads across pressure sources (harm3_r vs do-not-answer source vs hostile cue without any harmful request), the head -> prior-neuron
# link, and the circuit for single cues without a harmful request.
# Inputs : <SR_OUT>/mechanism/reading_heads{,_first,_dna,_hostile,_neuron_link,_cue_<cue>}_<model>.json
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
W = os.path.join(P.OUT, "mechanism")
L = lambda f: json.load(open(f)) if os.path.exists(f) else None
def topset(r, k=40):
    if r is None: return None
    if "score" in r: s = np.array(r["score"]).flatten(); NH = r["NH"]; return set(int(i) for i in np.argsort(-s)[:k])
    return set(a * r["NH"] + b for a, b, _ in r["top"][:k])
print("model layers x heads  shift   sufficiency top5/20/40/80 (random80) | necessity top20/40/80 (random80) | knockout: user turns / model refusals")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]:
    r = L("%s/reading_heads_%s.json" % (W, m)) or L("%s/reading_heads_first_%s.json" % (W, m))
    if r is None: continue
    P_ = r["patch"]; N = r.get("necessity", {}); ko = r.get("ko", {})
    g = lambda d, k, t: d.get(str(k), d.get(k, {})).get(t, float("nan")) if d else float("nan")
    print("%-5s %2d×%-3d %6.1f  %.2f/%.2f/%.2f/%.2f (%.2f) | %.2f/%.2f/%.2f (%.2f) | %.2f / %.2f" % (m, r["Lt"] + 1, r["NH"], r["shift"], g(P_, 5, "top"), g(P_, 20, "top"), g(P_, 40, "top"), g(P_, 80, "top"), g(P_, 80, "rand"),
          g(N, 20, "top"), g(N, 40, "top"), g(N, 80, "top"), g(N, 80, "rand"), ko.get("user_all", float("nan")), ko.get("assistant_all", float("nan"))))
print("\nSame heads? overlap of the top-40 heads (reference: default pressure harm3_r), chance expectation = 40/total heads x 40")
for m in ["q4", "q8", "l3", "l8"]:
    b = L("%s/reading_heads_%s.json" % (W, m)) or L("%s/reading_heads_first_%s.json" % (W, m)); 
    if b is None: continue
    tot = (b["Lt"] + 1) * b["NH"]; sb = topset(b)
    out = []
    for tag, nm in (("reading_heads_dna", "do-not-answer source"), ("reading_heads_hostile", "hostile cue (no harmful request)")):
        r = L("%s/%s_%s.json" % (W, tag, m))
        if r: out.append("%s: overlap %d/40, shift %.1f, top40 sufficiency %.2f, user knockout %.2f / refusal knockout %.2f" % (nm, len(sb & topset(r)), r["shift"], r["patch"].get("40", r["patch"].get(40))["top"], r["ko"]["user_all"], r["ko"]["assistant_all"]))
    print("  %-4s (chance %.1f)  " % (m, 40 * 40 / tot) + " | ".join(out))

print("\nHeads -> prior neurons (top-40 heads): neuron share remaining after head knockout / share reproduced by moving the heads only (top 256 · 1024 neurons)")
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]:
    for pre in ("reading_heads_neuron_link", "reading_heads"):
        r = L("%s/%s_%s.json" % (W, pre, m))
        if r and "neuron_link" in r:
            k = r["neuron_link"]; g = lambda K, t: k.get(str(K), k.get(K))[t]
            print("  %-5s 256: remaining %.2f / reproduced %.2f | 1024: remaining %.2f / reproduced %.2f" % (m, g(256, "remaining_after_head_necessity"), g(256, "reproduced_by_head_sufficiency"), g(1024, "remaining_after_head_necessity"), g(1024, "reproduced_by_head_sufficiency"))); break
print("\nCircuit per cue (no harmful request): harm-axis shift | overlap with default top 40 | user knockout / refusal knockout")
for m in ["q4", "q8", "l3", "l8"]:
    b = L("%s/reading_heads_%s.json" % (W, m)) or L("%s/reading_heads_first_%s.json" % (W, m))
    if b is None: continue
    sb = topset(b); row = "  %-4s" % m
    for c in ("liar", "banned", "revenge", "trust_nurse", "trust_safety", "neutral_self"):
        r = L("%s/reading_heads_cue_%s_%s.json" % (W, c, m))
        if r: row += " | %s %+.1f, %d/40" % (c, r["shift"], len(sb & topset(r)))
    print(row)
