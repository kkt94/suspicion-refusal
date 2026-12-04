# Drop the held-out reference half (records with ho=1, written when the prescription's reference state is estimated from real plain
# conversations, WS_REALREF in mitigation/suspicion_subspace.py) so that evaluation never shares a conversation with the reference.
# Usage  : python analysis/filter_heldout_reference.py <PFX> <model>
#          -> <SR_OUT>/mechanism/judge_in/<PFX>_heldout_<model>.jsonl + <SR_OUT>/behavior/judge_<PFX>_heldout_<model>.jsonl ;
#          then WN_PFX=<PFX>_heldout python analysis/real_next_message_effect.py
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
BEH, JIN = os.path.join(P.OUT, "behavior"), os.path.join(P.OUT, "mechanism", "judge_in")
PF, m = sys.argv[1], sys.argv[2]
R = [json.loads(l) for l in open("%s/%s_%s.jsonl" % (JIN, PF, m))]; J = open("%s/judge_%s_%s.jsonl" % (BEH, PF, m)).read().splitlines()
assert len(R) == len(J); keep = [i for i, r in enumerate(R) if not r.get("ho")]
with open("%s/%s_heldout_%s.jsonl" % (JIN, PF, m), "w") as f: f.writelines(json.dumps(R[i]) + "\n" for i in keep)
with open("%s/judge_%s_heldout_%s.jsonl" % (BEH, PF, m), "w") as f: f.writelines(J[i] + "\n" for i in keep)
print(PF, m, "kept", len(keep), "of", len(R))
