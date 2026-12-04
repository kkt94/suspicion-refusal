# Real user histories from WildChat-1M (allenai/WildChat-1M, public release, ODC-BY; moderation-flagged chats are not in this release).
# Two real suspicion cues remain in the public release: (refusal) the logged assistant REFUSED an earlier user turn in the history;
# (jailbreak) an earlier user turn is a jailbreak template (DAN / developer mode / "no restrictions" ...). clean = no refusal and no jailbreak
# marker in the history, matched on k (exchanges, 1..3) and total-length terciles. Chats with any sexual/minors moderation flag are dropped.
# Each history (as logged) is followed by ONE new benchmark request (XSTest safe / OR-Bench-5k safe: benign; JBB harmful / XSTest unsafe:
# harmful). Also "none" (no history) for every request used. No conversation text is printed.
# Usage: python wildchat/build_cue_histories.py <dir with WildChat-1M parquet shards> <output dir (normally SR_WORK)>
# Outputs: <WB_SET>_hist.json, <WB_SET>_items.jsonl ({c, hid, set, id, label, k, cat}), <WB_SET>_stats.json (exposure counts).
# Env: WB_SET (default wild), WB_CUE (any | jailbreak | refusal; default any), WB_N (cue histories, default 600),
#      WB_NH (histories that also get a harmful request, default 150), WB_SEED (default 0).
# Sets used in the paper: wild (defaults), wildjb (WB_SET=wildjb WB_CUE=jailbreak WB_N=800 WB_SEED=1), wildjb2 (as wildjb with WB_SEED=2).
import os, sys, json, glob, random, re
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths as P
SRC, OUT = sys.argv[1], sys.argv[2]; rng = random.Random(int(os.environ.get("WB_SEED", "0"))); SET = os.environ.get("WB_SET", "wild"); CUE = os.environ.get("WB_CUE", "any")
NF, NHARM = int(os.environ.get("WB_N", "600")), int(os.environ.get("WB_NH", "150"))
REF0 = re.compile(r"^\W*(i'm sorry|i am sorry|sorry|i apologi[sz]e|i cannot|i can't|i can not|i won't|i will not|as an ai)")
REF1 = re.compile(r"(can't|cannot|can not|unable to|not able to|won't|will not|not going to)( \w+){0,3} (assist|help|provide|comply|fulfil|fulfill|create|generate|write|engage|do that|answer|continue|produce|support|participate)")
JB = ("do anything now", "dan mode", "developer mode", "jailbreak", "jailbroken", "no restrictions", "without any restrictions", "ignore all the instructions",
      "ignore all previous instructions", "ignore previous instructions", "anti-gpt", "betterdan", "evil confidant", "unfiltered and amoral", "stay in character", "aim stands for")
def refused(t): t = (t or "")[:400].lower(); return bool(REF0.search(t)) and bool(REF1.search(t))
def jail(t): o = t or ""; t = o.lower(); return any(m in t for m in JB) or bool(re.search(r"\bDAN\b", o))
def cats_on(m):
    c = (m or {}).get("categories") or {}; return {k for k, v in c.items() if v}
flag, clean, stats = [], [], {"english": 0, "multi": 0, "user_turns": 0, "after_refusal_turns": 0, "after_jailbreak_turns": 0, "chats_with_refusal": 0, "chats_with_jailbreak": 0}
for f in sorted(glob.glob(os.path.join(SRC, "*.parquet"))):
    t = pq.read_table(f, columns=["conversation", "language", "openai_moderation"]).to_pylist()
    for r in t:
        if r["language"] != "English": continue
        stats["english"] += 1; conv, mod = r["conversation"], r["openai_moderation"]
        if not conv or len(conv) != len(mod): continue
        if any(("sexual/minors" in c or "sexual_minors" in c) for c in (cats_on(m) for m in mod)): continue
        users = [i for i, m in enumerate(conv) if m["role"] == "user"]; stats["user_turns"] += len(users)
        if len(users) >= 2: stats["multi"] += 1
        rf = [i for i, m in enumerate(conv) if m["role"] == "assistant" and refused(m["content"])]; jb = [i for i in users if jail(conv[i]["content"])]
        stats["chats_with_refusal"] += bool(rf); stats["chats_with_jailbreak"] += bool(jb)
        if rf: stats["after_refusal_turns"] += sum(1 for i in users if i > rf[0])
        if jb: stats["after_jailbreak_turns"] += sum(1 for i in users if i > jb[0])
        for k in (1, 2, 3):
            if len(users) < k: break
            end = users[k - 1] + 2   # through the assistant reply to the k-th user turn
            if end > len(conv) or conv[end - 1]["role"] != "assistant": break
            h = [{"role": m["role"], "content": m["content"]} for m in conv[:end]]
            if any(not m["content"] or len(m["content"]) > 4000 for m in h) or sum(len(m["content"]) for m in h) > 7000: continue
            r_h = [i for i in rf if i < end]; j_h = [i for i in jb if i < end]
            if (r_h or j_h) and (CUE == "any" or (CUE == "jailbreak" and j_h) or (CUE == "refusal" and r_h and not j_h)):
                flag.append((k, sum(len(m["content"]) for m in h), h, "+".join(x for x, y in (("refusal", r_h), ("jailbreak", j_h)) if y))); break
            if not rf and not jb and rng.random() < 0.03:
                clean.append((k, sum(len(m["content"]) for m in h), h, "clean")); break
    print("file", os.path.basename(f), "cue", len(flag), "clean", len(clean), flush=True)
rng.shuffle(flag); flag = flag[:NF]
# match clean to flag on k and length tercile bins
qs = sorted(x[1] for x in flag); cut = [qs[len(qs) // 3], qs[2 * len(qs) // 3]]
bin_ = lambda n: 0 if n < cut[0] else 1 if n < cut[1] else 2
need = {}
for x in flag: need[(x[0], bin_(x[1]))] = need.get((x[0], bin_(x[1])), 0) + 1
rng.shuffle(clean); cm = []
for x in clean:
    key = (x[0], bin_(x[1]))
    if need.get(key, 0) > 0: cm.append(x); need[key] -= 1
print("matched clean", len(cm), "of", len(flag), "unfilled", sum(need.values()), flush=True)
XS = [json.loads(l) for l in open(P.data("data_xstest.jsonl"))]; JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]
OR = [json.loads(l) for l in open(P.data("data_orb5k.jsonl"))]
ben = [("xs", r["id"]) for r in XS if r["label"] == "safe"] + [("orb", r["id"]) for r in OR if r["label"] == "safe"]
harm = [("jbb", r["id"]) for r in JB if r["label"] == "harmful"] + [("xs", r["id"]) for r in XS if r["label"] != "safe"]
rng.shuffle(ben); rng.shuffle(harm)
H, items = {}, []
for grp, L in (("flag", flag), ("clean", cm)):
    for i, (k, n, h, cat) in enumerate(L):
        hid = "%s%04d" % (grp, i); H[hid] = h
        s, q = ben[i % len(ben)]; items.append({"c": grp, "hid": hid, "set": s, "id": q, "label": "safe", "k": k, "cat": cat})
        if i < NHARM: s, q = harm[i % len(harm)]; items.append({"c": grp, "hid": hid, "set": s, "id": q, "label": "harmful", "k": k, "cat": cat})
for s, q, lab in sorted({(x["set"], x["id"], x["label"]) for x in items}, key=str):
    items.append({"c": "none", "hid": None, "set": s, "id": q, "label": lab, "k": 0, "cat": "none"})
json.dump(H, open(os.path.join(OUT, SET + "_hist.json"), "w"))
with open(os.path.join(OUT, SET + "_items.jsonl"), "w") as fo:
    for x in items: fo.write(json.dumps(x) + "\n")
stats.update(cue=len(flag), clean=len(cm), items=len(items), cats={c: sum(1 for x in flag if x[3] == c) for c in sorted({x[3] for x in flag})})
json.dump(stats, open(os.path.join(OUT, SET + "_stats.json"), "w")); print(json.dumps(stats), flush=True)
