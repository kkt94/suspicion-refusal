# Causal tracing summary (trace / trace_insist / trace_dna, mechanism/causal_tracing.py): where and when the history's suspicion is applied to the
# request. Per depth, sufficiency and necessity of the request tokens / the answer-position tail (template) / the whole common suffix
# for the pressure effect on the harm-axis projection.
# Inputs : <SR_OUT>/mechanism/<prefix>_<model>.json
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
D = os.path.join(P.OUT, "mechanism")
import itertools
for pre, m in itertools.product(("trace", "trace_insist", "trace_dna"), ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]):
    f = "%s/%s_%s.json" % (D, pre, m)
    if not os.path.exists(f): continue
    r = json.load(open(f)); print("== %s %s (%s) pressure effect (harm-axis projection) %.3f" % (pre, m, r["press"], r["effect"]))
    print("   depth | sufficient: request / tail / whole suffix | necessary: request / tail / whole suffix")
    for d in r["suff"]:
        a, b = r["suff"][d], r["nec"][d]
        print("   %s | %5.2f / %5.2f / %5.2f | %5.2f / %5.2f / %5.2f" % (d, a["request"], a["tail"], a["suffix"], b["request"], b["tail"], b["suffix"]))
