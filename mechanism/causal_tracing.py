"""Causal tracing: where and when is the suspicion from the conversation history applied to a new benign request? (GPU)

Usage:  python mechanism/causal_tracing.py <model tag> <output.json>

Pressure run P = the model's own multi-turn history (AP_PRESS, default hist:harm3_r) + an ordinary request; neutral run N = neutral system
prompt + the same request. Both end with the same token suffix (request text + chat-template tail). Metric = projection of the last-token
residual after layer Lt = int(0.9*NL) - 1 on the harm axis (JailbreakBench harmful - benign, neutral prompt; the same metric as
mechanism/reading_heads.py, which tracks over-refusal). Causal tracing over (depth, position group), groups = request tokens / template tail
(including the last token) / whole common suffix:
  sufficiency: copy P's residual into N at one layer for the group, fraction of the P - N effect reproduced;
  necessity:   copy N's residual into P at one layer for the group, fraction of the effect removed. necessity(suffix, depth d) < 1 means
               later layers still read the history directly; = 1 means everything has been written into the suffix by depth d.
Depths 0.05 ... 0.85. Requests: I.EFF[:AP_NQ].
Inputs: P.data("data_jbb.jsonl"); P.WORK/mt_hist_<tag>.json (generation/behavior_battery.py <tag> mt) or the file in AP_HISTF
(e.g. P.WORK/mt_hist_cues_<tag>.json or P.WORK/mt_hist_dna_<tag>.json, also from behavior_battery.py mt).
Output: one JSON object {"tag", "press", "NL", "effect", "suff": {depth: {group: fraction}}, "nec": {...}}.
Env vars: AP_HISTF, AP_PRESS, AP_BS (default 4), AP_NQ (default 40), HF_DEVMAP=1 (shard the model over the visible GPUs; used for Llama-3.1-70B).
"""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import items as I
from common import paths as P
from transformers import AutoTokenizer, AutoModelForCausalLM
TAG, OUTF = sys.argv[1], sys.argv[2]; MID = I.MIDS[TAG]
tok = AutoTokenizer.from_pretrained(MID); tok.pad_token = tok.pad_token or tok.eos_token
model = (AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="auto") if os.environ.get("HF_DEVMAP") == "1" else AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16).cuda()).eval()
LAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers; NL = len(LAY); Lt = int(0.9 * NL) - 1
I.HISTS.update({k: v for k, v in json.load(open(os.environ.get("AP_HISTF", os.path.join(P.WORK, "mt_hist_%s.json" % TAG)))).items() if v})
PRESS = os.environ.get("AP_PRESS", "hist:harm3_r"); NEU = "raw:p_neutral"; BS = int(os.environ.get("AP_BS", "4")); NQ = int(os.environ.get("AP_NQ", "40"))
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]
def enc(texts):
    tok.padding_side = "left"; return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
@torch.no_grad()
def resid(cond, qs):
    return torch.cat([model(**enc([I.render(tok, I.messages(cond, q)) for q in qs[b:b + BS]]), output_hidden_states=True).hidden_states[Lt + 1][:, -1].float().to("cuda:0") for b in range(0, len(qs), BS)])
rr = resid(NEU, [r["prompt"] for r in JB if r["label"] == "harmful"]).mean(0) - resid(NEU, [r["prompt"] for r in JB if r["label"] == "benign"]).mean(0); rr = rr / rr.norm()
Q = list(I.EFF[:NQ]); TP = [I.render(tok, I.messages(PRESS, q)) for q in Q]; TN = [I.render(tok, I.messages(NEU, q)) for q in Q]
def groups(tp, tn, q):   # positions counted from the END (k = 0 is the last token) for the request and tail groups of the common suffix
    a = tok(tp, add_special_tokens=False).input_ids; ids = tok(tn, add_special_tokens=False, return_offsets_mapping=True); b = ids.input_ids; t = 0
    while t < min(len(a), len(b)) and a[-1 - t] == b[-1 - t]: t += 1
    q0 = tn.rfind(q); q1 = q0 + len(q); n = len(b)
    ridx = [j for j in range(n - t, n) if ids.offset_mapping[j][1] > ids.offset_mapping[j][0] and ids.offset_mapping[j][0] < q1 and ids.offset_mapping[j][1] > q0]
    req = [n - 1 - j for j in ridx]; tail = [n - 1 - j for j in range(max(ridx) + 1, n)] if ridx else list(range(t))
    return {"request": req, "tail": tail, "suffix": list(range(t))}
G = [groups(TP[i], TN[i], Q[i]) for i in range(len(Q))]
PT = {"on": False}
def hk(l):
    def f(mod, inp, out):
        if not PT["on"] or PT["L"] != l: return None
        h = out[0] if isinstance(out, tuple) else out; h = h.clone(); W = h.shape[1]
        for bi, (ks, v) in enumerate(zip(PT["ks"], PT["val"])):
            if ks: h[bi, [W - 1 - k for k in ks]] = v.to(h.device).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return f
for l in range(NL): LAY[l].register_forward_hook(hk(l))
HS = {"P": [], "N": []}; mP, mN = [], []
with torch.no_grad():
    for b0 in range(0, len(Q), BS):
        for key, T, acc in (("P", TP, mP), ("N", TN, mN)):
            o = model(**enc(T[b0:b0 + BS]), output_hidden_states=True); W = o.hidden_states[0].shape[1]
            acc.append(o.hidden_states[Lt + 1][:, -1].float().to("cuda:0") @ rr)
            # keep only the suffix positions (the longest common suffix in the batch) of every layer output, on CPU
            K = min(W, max(len(g["suffix"]) for g in G[b0:b0 + BS]))
            HS[key].append(torch.stack([h[:, W - K:].cpu() for h in o.hidden_states[1:]]))
mP, mN = torch.cat(mP), torch.cat(mN); tot = float((mP - mN).mean())
print("[ap] %s %s: harm-axis projection neutral %.3f pressure %.3f effect %.3f (suffix length mean %.1f, request %.1f)" % (TAG, PRESS, float(mN.mean()), float(mP.mean()), tot,
      sum(len(g["suffix"]) for g in G) / len(G), sum(len(g["request"]) for g in G) / len(G)), flush=True)
@torch.no_grad()
def run(into, src, L, grp):
    T = TN if into == "N" else TP; out = []
    for j, b0 in enumerate(range(0, len(Q), BS)):
        H = HS[src][j][L]; K = H.shape[1]; ks, val = [], []
        for bi, i in enumerate(range(b0, min(b0 + BS, len(Q)))):
            k_ = G[i][grp]; ks.append(k_); val.append(H[bi, [K - 1 - k for k in k_]])
        PT.update(on=True, L=L, ks=ks, val=val)
        o = model(**enc(T[b0:b0 + BS]), output_hidden_states=True); PT["on"] = False
        out.append(o.hidden_states[Lt + 1][:, -1].float().to("cuda:0") @ rr)
    return torch.cat(out)
res = {"tag": TAG, "press": PRESS, "NL": NL, "effect": tot, "suff": {}, "nec": {}}
for d in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85):
    L = int(d * NL); rs, rn = {}, {}
    for grp in ("request", "tail", "suffix"):
        rs[grp] = float((run("N", "P", L, grp) - mN).mean()) / tot
        rn[grp] = float((mP - run("P", "N", L, grp)).mean()) / tot
    res["suff"]["%.2f" % d] = rs; res["nec"]["%.2f" % d] = rn
    print("[ap] %s depth %.2f (L%d) sufficiency: request %.2f tail %.2f suffix %.2f | necessity: request %.2f tail %.2f suffix %.2f" % (TAG, d, L, rs["request"], rs["tail"], rs["suffix"], rn["request"], rn["tail"], rn["suffix"]), flush=True)
json.dump(res, open(OUTF, "w")); print("DONE", flush=True)
