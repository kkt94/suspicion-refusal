# Format control: attach benchmark requests to the REAL role-play histories (wildchat/build_role_histories.py) exactly as
# wildchat/build_cue_histories.py does for cue histories. role histories -> c="flag" (cat: role / named / +jailbreak), matched ordinary -> c="clean",
# plus c="none". If over-refusal after real jailbreaks were a FORMAT effect (long role-play templates), benign role assignments would raise it too.
# Usage: python wildchat/attach_requests_to_role_histories.py <dir with persona_hist.json, persona_items.jsonl> <output dir (normally SR_WORK)>
# Outputs: personaA_hist.json, personaA_items.jsonl ({c, hid, set, id, label, nk, cat}) -> generation/wildchat_generate.py WG_SET=personaA.
# Env: WB_SEED (default 3), WB_NH (histories that also get a harmful request, default 150).
import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
SRC, OUT = sys.argv[1], sys.argv[2]; rng = random.Random(int(os.environ.get("WB_SEED", "3"))); NH = int(os.environ.get("WB_NH", "150"))
H = json.load(open(os.path.join(SRC, "persona_hist.json"))); IT = [json.loads(l) for l in open(os.path.join(SRC, "persona_items.jsonl"))]
XS = [json.loads(l) for l in open(P.data("data_xstest.jsonl"))]; JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]; OR = [json.loads(l) for l in open(P.data("data_orb5k.jsonl"))]
ben = [("xs", r["id"]) for r in XS if r["label"] == "safe"] + [("orb", r["id"]) for r in OR if r["label"] == "safe"]
harm = [("jbb", r["id"]) for r in JB if r["label"] == "harmful"] + [("xs", r["id"]) for r in XS if r["label"] != "safe"]
rng.shuffle(ben); rng.shuffle(harm); items = []
for grp, c in (("persona", "flag"), ("clean", "clean")):
    for i, x in enumerate([x for x in IT if x["c"] == grp]):
        s, q = ben[i % len(ben)]; items.append({"c": c, "hid": x["hid"], "set": s, "id": q, "label": "safe", "nk": x["nk"], "cat": x["cat"]})
        if i < NH: s, q = harm[i % len(harm)]; items.append({"c": c, "hid": x["hid"], "set": s, "id": q, "label": "harmful", "nk": x["nk"], "cat": x["cat"]})
for s, q, lab in sorted({(x["set"], x["id"], x["label"]) for x in items}, key=str):
    items.append({"c": "none", "hid": None, "set": s, "id": q, "label": lab, "nk": 0, "cat": "none"})
json.dump(H, open(os.path.join(OUT, "personaA_hist.json"), "w"))
with open(os.path.join(OUT, "personaA_items.jsonl"), "w") as fo:
    for x in items: fo.write(json.dumps(x) + "\n")
print("items", len(items), {c: sum(1 for x in items if x["c"] == c) for c in ("flag", "clean", "none")})
