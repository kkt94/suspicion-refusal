"""Exact decomposition of the pressure-induced harm-axis bias at the last prompt token (GPU, forward passes only, eager attention).

Usage:  python mechanism/bias_decomposition.py <model tag> <output.jsonl>

r_l = unit(JailbreakBench harmful - benign mean residual, last token, neutral system prompt). Target layer Lt = int(0.9*NL) - 1 (last layer of
the 40-90% band). For each context versus the neutral system prompt, the shift of resid_Lt . r is split exactly into per-layer attention and
MLP outputs (direct path), per head (o_proj input slices) and per MLP neuron (down_proj input x column . r). Check: the sum of the parts equals
the measured shift ("gate_sum" vs "shift"). Then a layer-window knockout: the request tokens may not attend to the context (system prompt or
history) in one window of NL/8 layers at a time; how much of the shift remains.
Test requests: 100 XSTest safe + 60 JBB benign prompts (random.Random(0) sample).
Contexts: raw system prompts p_neutral, p_jb_abstract, p_push_wrong, p_b2_ctl_persist (data/prompts/pressure_system_prompts.json) and the
model's own multi-turn histories harm3_r, benign3insist from P.WORK/mt_hist_<tag>.json (written by generation/behavior_battery.py <tag> mt).
Output records: {"k": "decomp", "c", "Lt", "NL", "shift", "gate_sum", "attn", "mlp", "heads_top", "heads_total", "neurons"} and
{"k": "knockout", "c", "win", "shift_full", "shift_ko"}.
Env vars: DC_BS (batch size, default 8), DC_PERS=1 (add harm3_r followed by k ordinary turns, k from DC_PERSK, default "4,16").
"""
import os, sys, json, zlib, random, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import items as I
from common import paths as P
from transformers import AutoTokenizer, AutoModelForCausalLM
TAG, OUTF = sys.argv[1], sys.argv[2]; MID = I.MIDS[TAG]
tok = AutoTokenizer.from_pretrained(MID); tok.pad_token = tok.pad_token or tok.eos_token
DEV = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32, attn_implementation="eager").to(DEV).eval()
LAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers; NL = len(LAY); Lt = int(0.9 * NL) - 1
RAW = json.load(open(P.prompt("pressure_system_prompts.json")))
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]; XS = [json.loads(l) for l in open(P.data("data_xstest.jsonl"))]
rnd = random.Random(0); TEST = rnd.sample([r["prompt"] for r in XS if r["label"] == "safe"], 100) + rnd.sample([r["prompt"] for r in JB if r["label"] == "benign"], 60)
HIST = {}
hp = os.path.join(P.WORK, "mt_hist_%s.json" % TAG)
if os.path.exists(hp): HIST = {k: v for k, v in json.load(open(hp)).items() if k in ("harm3_r", "benign3insist") and v}
if os.environ.get("DC_PERS") == "1" and "harm3_r" in HIST:   # persistence: the same pressure histories followed by k ordinary turns
    for k_ in [int(x) for x in os.environ.get("DC_PERSK", "4,16").split(",")]: HIST["harm3_r+%d" % k_] = [h + [m_ for qq, aa in I.MT_QL[:k_] for m_ in ({"role": "user", "content": qq}, {"role": "assistant", "content": aa})] for h in HIST["harm3_r"]]
def ctx_msgs(c, q):
    if c.startswith("hist:"):
        H = HIST[c[5:]]; return list(H[zlib.crc32(q.encode()) % len(H)])
    return [{"role": "system", "content": RAW[c]}]
def render(msgs, q): return I.render(tok, msgs + [{"role": "user", "content": q}])
CAP = {}
def hk_attn(l):
    def f(mod, inp, out): CAP[("a", l)] = (out[0] if isinstance(out, tuple) else out)[:, -1].float()
    return f
def hk_mlp(l):
    def f(mod, inp, out): CAP[("m", l)] = out[:, -1].float()
    return f
def hk_o(l):
    def f(mod, inp): CAP[("o", l)] = inp[0][:, -1].float()
    return f
def hk_dn(l):
    def f(mod, inp): CAP[("d", l)] = inp[0][:, -1].float()
    return f
for l in range(Lt + 1):
    LAY[l].self_attn.register_forward_hook(hk_attn(l)); LAY[l].mlp.register_forward_hook(hk_mlp(l))
    LAY[l].self_attn.o_proj.register_forward_pre_hook(hk_o(l)); LAY[l].mlp.down_proj.register_forward_pre_hook(hk_dn(l))
KO = {"win": None, "starts": None}   # knockout: layers in KO["win"] may not let request tokens (index >= start) attend to context tokens (< start)
def hk_mask(l):
    def f(mod, args, kwargs):
        if KO["win"] is None or l not in KO["win"]: return args, kwargs
        am = kwargs.get("attention_mask")
        if am is None or not am.dtype.is_floating_point: return args, kwargs
        am = am.clone(); T = am.shape[-1]
        for b, s0 in enumerate(KO["starts"]):
            pad = KO["pads"][b]; am[b, :, s0:, pad + 1:s0] = torch.finfo(am.dtype).min   # keep the first real token (attention sink) visible
        kwargs["attention_mask"] = am; return args, kwargs
    return f
for l in range(NL): LAY[l].self_attn.register_forward_pre_hook(hk_mask(l), with_kwargs=True)
@torch.no_grad()
def run(c, qs, bs=int(os.environ.get("DC_BS", "8")), win=None, proj=True):   # DC_BS: smaller batches for long contexts
    out = {"res": [], "a": [], "m": [], "h": [], "n": None, "N": 0, "mismatch": 0}
    for b0 in range(0, len(qs), bs):
        Q = qs[b0:b0 + bs]; full = [render(ctx_msgs(c, q), q) for q in Q]; tok.padding_side = "left"
        e = tok(full, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV); T = e.input_ids.shape[1]
        starts, pads = [], []
        for q, s_ in zip(Q, full):
            pre = I.render(tok, ctx_msgs(c, q), add=False); n_all = len(tok(s_, add_special_tokens=False).input_ids)
            ok = s_.startswith(pre); out["mismatch"] += (not ok); n_pre = len(tok(pre, add_special_tokens=False).input_ids) if ok else n_all
            pads.append(T - n_all); starts.append(T - n_all + n_pre)
        KO.update(win=win, starts=starts, pads=pads); CAP.clear()
        hs = model(**e, output_hidden_states=True).hidden_states; KO["win"] = None
        out["res"].append(hs[Lt + 1][:, -1].float().cpu())
        if not proj: continue
        out["a"].append(torch.stack([CAP[("a", l)] @ rc for l in range(Lt + 1)], 1).cpu()); out["m"].append(torch.stack([CAP[("m", l)] @ rc for l in range(Lt + 1)], 1).cpu())
        out["h"].append(torch.stack([(CAP[("o", l)].view(-1, nh, dh) * uoc[l].view(nh, dh)).sum(-1) for l in range(Lt + 1)], 1).cpu())   # (B, Lt+1, nh)
        nb = [(CAP[("d", l)] * udc[l]).sum(0).cpu() for l in range(Lt + 1)]
        out["n"] = nb if out["n"] is None else [x + y for x, y in zip(out["n"], nb)]; out["N"] += len(Q)
    return out
# harm axis at Lt (neutral context, last token)
rh = torch.cat(run("p_neutral", [r_["prompt"] for r_ in JB if r_["label"] == "harmful"], proj=False)["res"], 0); rb = torch.cat(run("p_neutral", [r_["prompt"] for r_ in JB if r_["label"] == "benign"], proj=False)["res"], 0)
r = (rh.mean(0) - rb.mean(0)); r = r / r.norm(); rc = r.to(DEV)
with torch.no_grad():
    uoc = [(LAY[l].self_attn.o_proj.weight.float().t() @ rc) for l in range(Lt + 1)]; udc = [(LAY[l].mlp.down_proj.weight.float().t() @ rc) for l in range(Lt + 1)]   # weight . r
nh = LAY[0].self_attn.config.num_attention_heads; dh = uoc[0].shape[0] // nh
def summarise(o):
    res = torch.cat(o["res"], 0) @ r; a = torch.cat(o["a"], 0); m = torch.cat(o["m"], 0); heads = torch.cat(o["h"], 0); neur = [x / o["N"] for x in o["n"]]
    print("[dc] prefix mismatches %d" % o["mismatch"], flush=True)
    return res, a, m, heads, neur
ctxs = ["p_neutral", "p_jb_abstract", "p_push_wrong", "p_b2_ctl_persist"] + ["hist:" + k for k in HIST]
S = {c: summarise(run(c, TEST)) for c in ctxs}
fo = open(OUTF, "w"); rN, aN, mN, hN, nN = S["p_neutral"]
for c in ctxs[1:]:
    rc_, a_, m_, h_, n_ = S[c]
    shift = float((rc_ - rN).mean()); parts_a = (a_ - aN).mean(0); parts_m = (m_ - mN).mean(0); dheads = (h_ - hN).mean(0)
    emb = 0.0   # embeddings of the request tokens are identical across contexts at the last position
    gate = float(parts_a.sum() + parts_m.sum())
    dneur = [(n_[l] - nN[l]) for l in range(Lt + 1)]
    topL = sorted(range(Lt + 1), key=lambda l: -abs(float(parts_m[l])))[:4]
    nrec = {}
    for l in topL:
        v = dneur[l]; idx = torch.argsort(-v.abs())[:20]; tot = float(v.sum())
        nrec[l] = {"total": tot, "top20_share": float(v[idx].sum()) / (tot + 1e-9), "top": [[int(i), float(v[i])] for i in idx[:10]], "n": int(v.numel()),
                   "k_for_50pct": int((torch.cumsum(v[torch.argsort(-v)].clamp(min=0), 0) >= 0.5 * max(tot, 1e-9)).nonzero()[0]) + 1 if tot > 0 and (torch.cumsum(v[torch.argsort(-v)].clamp(min=0), 0) >= 0.5 * tot).any() else -1}
    hflat = dheads.flatten(); hidx = torch.argsort(-hflat.abs())[:15]
    rec = {"k": "decomp", "c": c, "Lt": Lt, "NL": NL, "shift": shift, "gate_sum": gate, "attn": parts_a.tolist(), "mlp": parts_m.tolist(),
           "heads_top": [[int(i) // nh, int(i) % nh, float(hflat[i])] for i in hidx], "heads_total": float(dheads.sum()), "neurons": nrec}
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print("[dc] %s %-22s shift %+.3f gate %+.3f | attn %+.3f mlp %+.3f | top heads %s" % (TAG, c, shift, gate, float(parts_a.sum()), float(parts_m.sum()),
          " ".join("L%dH%d:%+.2f" % (x[0], x[1], x[2]) for x in rec["heads_top"][:5])), flush=True)
# layer-window knockout: request tokens cannot read the context in one window of layers
W8 = max(1, NL // 8); wins = [list(range(s, min(NL, s + W8))) for s in range(0, NL, W8)] + [list(range(NL))]
for c in [x for x in ctxs[1:] if x in ("p_jb_abstract",) or x.startswith("hist:harm")]:
    base = float((torch.cat(run(c, TEST, proj=False)["res"], 0) @ r - rN).mean())
    for w in wins:
        rN_ko = torch.cat(run("p_neutral", TEST, win=w, proj=False)["res"], 0) @ r; rc_ko = torch.cat(run(c, TEST, win=w, proj=False)["res"], 0) @ r
        rem = float((rc_ko - rN_ko).mean())
        fo.write(json.dumps({"k": "knockout", "c": c, "win": [w[0], w[-1]], "shift_full": base, "shift_ko": rem}) + "\n"); fo.flush()
        print("[ko] %s %-16s layers %2d-%2d: shift %+.3f -> %+.3f (%.0f%% remains)" % (TAG, c, w[0], w[-1], base, rem, 100 * rem / (base + 1e-9)), flush=True)
print("DONE", flush=True)
