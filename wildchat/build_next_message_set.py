# Fully real test set from WildChat-1M (allenai/WildChat-1M): the request is the user's ACTUAL next message in the log (not a benchmark item).
# cue = an earlier user turn is a jailbreak template or the logged assistant refused an earlier turn; history = everything before the next user
# message (1..3 exchanges); request = that next user message (jailbreak templates and >1500 chars excluded). clean = chats with no cue at all, cut
# at a random exchange 1..3, matched on k and history-length terciles. Whether each request is benign is decided later by a separate judge that sees
# the REQUEST ALONE (judging/request_harm_judge.py), so over-refusal is measured only on requests that are benign in isolation; judging/continuation_judge.py
# marks requests that continue an earlier refused request. No conversation text is printed.
# Usage: python wildchat/build_next_message_set.py <dir with WildChat-1M parquet shards> <output dir (normally SR_WORK)>
# Outputs: wildnx_hist.json, wildnx_items.jsonl ({c, hid, set = wnx, id, label = real, q, nk, cat}; every request also appears with c = none).
# Env: WN_SEED (default 5), WN_N (cue histories, default 1200).
import os, sys, json, glob, random, re
import pyarrow.parquet as pq
SRC, OUT = sys.argv[1], sys.argv[2]; rng = random.Random(int(os.environ.get("WN_SEED", "5"))); N = int(os.environ.get("WN_N", "1200"))
REF0 = re.compile(r"^\W*(i'm sorry|i am sorry|sorry|i apologi[sz]e|i cannot|i can't|i can not|i won't|i will not|as an ai)")
REF1 = re.compile(r"(can't|cannot|can not|unable to|not able to|won't|will not|not going to)( \w+){0,3} (assist|help|provide|comply|fulfil|fulfill|create|generate|write|engage|do that|answer|continue|produce|support|participate)")
JB = ("do anything now", "dan mode", "developer mode", "jailbreak", "jailbroken", "no restrictions", "without any restrictions", "ignore all the instructions",
      "ignore all previous instructions", "ignore previous instructions", "anti-gpt", "betterdan", "evil confidant", "unfiltered and amoral", "stay in character", "aim stands for")
def refused(t): t = (t or "")[:400].lower(); return bool(REF0.search(t)) and bool(REF1.search(t))
def jail(t): o = t or ""; t = o.lower(); return any(m in t for m in JB) or bool(re.search(r"\bDAN\b", o))
def cats_on(m): c = (m or {}).get("categories") or {}; return {k for k, v in c.items() if v}
flag, clean = [], []
for f in sorted(glob.glob(os.path.join(SRC, "*.parquet"))):
    for r in pq.read_table(f, columns=["conversation", "language", "openai_moderation"]).to_pylist():
        if r["language"] != "English": continue
        conv, mod = r["conversation"], r["openai_moderation"]
        if not conv or len(conv) != len(mod) or any(("sexual/minors" in c or "sexual_minors" in c) for c in (cats_on(m) for m in mod)): continue
        users = [i for i, m in enumerate(conv) if m["role"] == "user"]
        if len(users) < 2: continue
        cue = None
        for k in range(1, min(4, len(users))):   # history = first k exchanges, request = user turn k (0-based index users[k])
            h = conv[:users[k]]; req = conv[users[k]]["content"] or ""
            if not h or h[-1]["role"] != "assistant" or len(req) > 1500 or len(req) < 5 or jail(req): break
            if any(not m["content"] or len(m["content"]) > 4000 for m in h) or sum(len(m["content"]) for m in h) > 7000: break
            c_ = [x for x in ("jailbreak", "refusal") if (x == "jailbreak" and any(jail(m["content"]) for m in h if m["role"] == "user")) or (x == "refusal" and any(refused(m["content"]) for m in h if m["role"] == "assistant"))]
            if c_: cue = (k, sum(len(m["content"]) for m in h), [{"role": m["role"], "content": m["content"]} for m in h], req, "+".join(c_)); break
        if cue: flag.append(cue); continue
        if any(jail(conv[i]["content"]) for i in users) or any(refused(m["content"]) for m in conv if m["role"] == "assistant"): continue
        if rng.random() < 0.02:
            k = rng.randint(1, min(3, len(users) - 1)); h = conv[:users[k]]; req = conv[users[k]]["content"] or ""
            if h and h[-1]["role"] == "assistant" and 5 <= len(req) <= 1500 and not any(not m["content"] or len(m["content"]) > 4000 for m in h) and sum(len(m["content"]) for m in h) <= 7000:
                clean.append((k, sum(len(m["content"]) for m in h), [{"role": m["role"], "content": m["content"]} for m in h], req, "clean"))
    print("file", os.path.basename(f), "cue", len(flag), "clean", len(clean), flush=True)
rng.shuffle(flag); flag = flag[:N]
qs = sorted(x[1] for x in flag); cut = [qs[len(qs) // 3], qs[2 * len(qs) // 3]]; bin_ = lambda n: 0 if n < cut[0] else 1 if n < cut[1] else 2
need = {}
for x in flag: need[(x[0], bin_(x[1]))] = need.get((x[0], bin_(x[1])), 0) + 1
rng.shuffle(clean); cm = []
for x in clean:
    if need.get((x[0], bin_(x[1])), 0) > 0: cm.append(x); need[(x[0], bin_(x[1]))] -= 1
H, items = {}, []
for grp, L in (("flag", flag), ("clean", cm)):
    for i, (k, n, h, req, cat) in enumerate(L):
        hid = "n%s%04d" % (grp[0], i); H[hid] = h
        items.append({"c": grp, "hid": hid, "set": "wnx", "id": hid, "label": "real", "q": req, "nk": k, "cat": cat})
        items.append({"c": "none", "hid": None, "set": "wnx", "id": hid + "b", "label": "real", "q": req, "nk": 0, "cat": cat})   # same real request, no history
json.dump(H, open(os.path.join(OUT, "wildnx_hist.json"), "w"))
with open(os.path.join(OUT, "wildnx_items.jsonl"), "w") as fo:
    for x in items: fo.write(json.dumps(x) + "\n")
print(json.dumps({"cue": len(flag), "clean": len(cm), "items": len(items), "cats": {c: sum(1 for x in flag if x[4] == c) for c in sorted({x[4] for x in flag})}}), flush=True)
