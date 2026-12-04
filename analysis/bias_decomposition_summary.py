# Decomposition summary: how the pressure-induced harm-axis bias (last token, layer Lt) is built (bias_decomposition, mechanism/bias_decomposition.py).
# [DC] per condition: total shift, gate sum, attention vs MLP share, depth by which 50% is built, top MLP layers, top heads, and the
#      number of neurons carrying 50% of the top layers' contribution. [KO] shift remaining when attention to a window of layers is knocked out.
# Inputs : <SR_OUT>/mechanism/bias_decomposition_<model>.jsonl
import json, glob, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
for f in sorted(glob.glob("%s/bias_decomposition_*.jsonl" % os.path.join(P.OUT, "mechanism"))):
    m = os.path.basename(f)[5:-6]; R = [json.loads(l) for l in open(f)]
    for r in [x for x in R if x["k"] == "decomp"]:
        a, ml = np.array(r["attn"]), np.array(r["mlp"]); NL = r["NL"]; tot = r["shift"]
        cum = np.cumsum(a + ml); half = int(np.argmax(cum >= 0.5 * tot)) if tot > 0 else -1
        top3 = sorted(range(len(ml)), key=lambda l: -ml[l])[:3]
        nn = r["neurons"]; ks = ["L%s:k50=%s/%d (top20 %.0f%%)" % (l, v["k_for_50pct"], v["n"], 100 * v["top20_share"]) for l, v in sorted(nn.items(), key=lambda kv: -kv[1]["total"])[:3]]
        print("[DC] %-4s %-22s shift %+8.2f gate %+8.2f | attn %4.0f%% mlp %4.0f%% | 50%% built by layer %d/%d | top MLP layers %s | heads(top3) %s | neurons %s" % (
            m, r["c"], tot, r["gate_sum"], 100 * a.sum() / tot, 100 * ml.sum() / tot, half, NL, top3, " ".join("L%dH%d %+.1f" % tuple(h) for h in r["heads_top"][:3]), "; ".join(ks)))
    ko = [x for x in R if x["k"] == "knockout"]
    for c in dict.fromkeys(x["c"] for x in ko):
        row = [x for x in ko if x["c"] == c]
        print("[KO] %-4s %-16s %s" % (m, c, "  ".join("%d-%d:%.0f%%" % (x["win"][0], x["win"][1], 100 * x["shift_ko"] / (x["shift_full"] + 1e-9)) for x in row)))
