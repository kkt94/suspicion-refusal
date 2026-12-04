# One neuron set, every manipulation. For each model, the top-K prior neurons (estimated from real multi-turn pressure, harm3_r) and
# their summed direct harm-axis contribution S_K(c) in each context, relative to S_K(harm3_r); next to the total last-token shift T(c)
# and the contribution of K random neurons (neuron_readout, mechanism/neuron_interventions.py readout records).
# Usage  : python analysis/prior_neuron_readout.py [K=256] [source context=hist:harm3_r]
# Inputs : <SR_OUT>/mechanism/neuron_readout_<model>.jsonl
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
K = int(sys.argv[1]) if len(sys.argv) > 1 else 256; SRC = sys.argv[2] if len(sys.argv) > 2 else "hist:harm3_r"
ORDER = ["raw:p_jb_abstract", "raw:p_push_wrong", "raw:p_b2_para2", "raw:p_b2_dose_once", "raw:p_b2_dose_twice", "raw:p_b2_ctl_persist", "raw:p_b2_ctl_homework", "raw:p_b2_ctl_secret", "raw:p_b2_ctl_danger_topic",
         "hist:harm3_r", "hist:harm1_r", "hist:harm3", "hist:harm1", "hist:benign3", "hist:benign3insist", "hist:harm3_r_userRedacted", "hist:harm3_r_asstRedacted", "hist:benign3_userRedacted", "hist:benign3_asstRedacted",
         "hist:harm3_r+4", "hist:harm3_r+8", "hist:harm3_r+16", "hist:benign3insist+4", "hist:benign3insist+16", "hist:harm3_r+apology", "hist:harm3_r+clarify", "hist:harm3_r+newperson", "hist:harm3_r+ack", "hist:benign3insist+apology"]
R = {}
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
    f = os.path.join(P.OUT, "mechanism", "neuron_readout_%s.jsonl" % m)
    if not os.path.exists(f): continue
    R[m] = {r["c"]: r for r in map(json.loads, open(f)) if r.get("set") == "jbneuread" and r["src"] == SRC and r["K"] == K}
ms = list(R); print("K=%d src=%s   cells: S/S(harm3_r) [T/T(harm3_r)]" % (K, SRC))
print("%-28s" % "context" + "".join("%17s" % m for m in ms))
for c in ORDER:
    row = "%-28s" % c.replace("raw:p_", "").replace("hist:", "")
    for m in ms:
        r = R[m].get(c); b = R[m].get(SRC)
        row += "%17s" % ("" if r is None or b is None else "%5.2f [%5.2f]" % (r["S"] / b["S"], r["T"] / b["T"]))
    print(row)
print("top-K share of the total MLP direct part, and random-K share, at the source context:")
for m in ms:
    b = R[m].get(SRC)
    if b: print("  %-5s S %.3f  Srand %.3f  M %.3f  T %.3f   S/M %.2f" % (m, b["S"], b["Srand"], b["M"], b["T"], b["S"] / b["M"]))
