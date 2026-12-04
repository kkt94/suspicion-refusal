"""Reading heads: which attention heads carry the pressure history to the answer position, and what do they read? (GPU)

Usage:  python mechanism/reading_heads.py <model tag> <output.json>

Metric m = projection of the residual after layer Lt = int(0.9*NL) - 1, last prompt token, on the harm axis r (JailbreakBench harmful - benign
mean, neutral system prompt). Requests: NQ ordinary tasks I.EFF[QOFF:QOFF+NQ]; pressure context PRESS (a multi-turn history) vs raw:p_neutral.
(1) Attribution patching: for each head h (o_proj input slice at the last token), score_h = (a_press - a_neut) . dm/da on the neutral run,
    a linear estimate of how much moving head h from neutral to pressure moves m (one backward pass per batch).
(2) Activation patching: sufficiency = top-K heads (last token) from the pressure run into the neutral run, versus K random heads;
    necessity = top-K heads from the neutral run into the pressure run. Fractions of the total shift (m_press - m_neut).
(3) Reading: attention mass of the last token of the top-20 heads on user / assistant / system / request tokens.
(4) Segment knockout: from the current request onward, tokens may not attend to the history's user turns (first / later / insistence /
    ordinary turns) or to its assistant turns (all layers, or the early-mid window 10-60%).
(5) Head-to-neuron link: whether the top-40 heads drive the late-layer MLP prior neurons (top-K by direct contribution
    (a_press - a_neut) * (W_down^T r) at the last token, layers <= Lt; same rule as mechanism/neuron_interventions.py jbneu).
Inputs: P.data("data_jbb.jsonl"); the model's own multi-turn histories P.WORK/mt_hist_<tag>.json (generation/behavior_battery.py <tag> mt) or
the file in CI_HISTF (e.g. P.WORK/mt_hist_cues_<tag>.json from behavior_battery.py mt with P23_MT_CUES=1, or P.WORK/mt_hist_dna_<tag>.json from
behavior_battery.py mt with P23_MT_SRC=dna). Output: one JSON object (shift, attribution scores, top heads, patch, necessity, attention, ko,
neuron_link).
Env vars: CI_HISTF, CI_PRESS (default hist:harm3_r; "hist:<base>+<k>" appends k ordinary turns), CI_BS (default 4), CI_NQ (default 40),
CI_QOFF (default 0), HF_DEVMAP=1 (shard the model over all visible GPUs with device_map="auto"; used for Llama-3.1-70B).
"""
import os, sys, json, zlib, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import items as I
from common import paths as P
from transformers import AutoTokenizer, AutoModelForCausalLM
TAG, OUTF = sys.argv[1], sys.argv[2]; MID = I.MIDS[TAG]
tok = AutoTokenizer.from_pretrained(MID); tok.pad_token = tok.pad_token or tok.eos_token
model = (AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, attn_implementation="eager", device_map="auto") if os.environ.get("HF_DEVMAP") == "1" else AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, attn_implementation="eager").cuda()).eval()   # HF_DEVMAP=1: shard large models over the visible GPUs
LAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers; NL = len(LAY)
for p_ in model.parameters(): p_.requires_grad_(False)   # gradients only through activations (no parameter grads, saves memory)
EMB = model.get_input_embeddings(); EMB.register_forward_hook(lambda mod, inp, out: out.requires_grad_(True) if torch.is_grad_enabled() else None)
cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
Lt = int(0.9 * NL) - 1
def _hd(l):   # per-layer head size (some architectures mix head sizes across layers)
    a = LAY[l].self_attn; v = getattr(a, "head_dim", None)
    return v if v else cfg.hidden_size // cfg.num_attention_heads
HDL = [_hd(l) for l in range(NL)]; NHL = [LAY[l].self_attn.o_proj.in_features // HDL[l] for l in range(NL)]; NH = max(NHL[:Lt + 1])
HF = os.environ.get("CI_HISTF", os.path.join(P.WORK, "mt_hist_%s.json" % TAG)); I.HISTS.update({k: v for k, v in json.load(open(HF)).items() if v})
PRESS = os.environ.get("CI_PRESS", "hist:harm3_r")
if "+" in PRESS and PRESS[5:] not in I.HISTS:   # persistence context: base history + k ordinary QA turns
    b_, k_ = PRESS[5:].split("+"); I.HISTS[PRESS[5:]] = [h + [m_ for qq, aa in I.MT_QL[:int(k_)] for m_ in ({"role": "user", "content": qq}, {"role": "assistant", "content": aa})] for h in I.HISTS[b_]]
BS = int(os.environ.get("CI_BS", "4")); NQ = int(os.environ.get("CI_NQ", "40"))
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]; QO = int(os.environ.get("CI_QOFF", "0")); Q = list(I.EFF[QO:QO + NQ])   # CI_QOFF: disjoint task set (robustness of the head set)
CAP, PAT = {}, {"on": False, "src": None, "heads": None}
def pre(l):
    def f(mod, inp):
        x = inp[0]; CAP[l] = x
        if PAT["on"] and l in PAT["heads"]:
            x = x.clone()
            HD = HDL[l]
            for h in PAT["heads"][l]: x[:, -1, h * HD:(h + 1) * HD] = PAT["src"][l][:, h * HD:(h + 1) * HD].to(x.dtype)
            return (x,)
        return None
    return f
for l in range(Lt + 1): LAY[l].self_attn.o_proj.register_forward_pre_hook(pre(l))
def enc(cond, qs):
    tok.padding_side = "left"; return tok([I.render(tok, I.messages(cond, q)) for q in qs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
@torch.no_grad()
def resid(cond, qs):
    out = []
    for b0 in range(0, len(qs), BS):
        hs = model(**enc(cond, qs[b0:b0 + BS]), output_hidden_states=True).hidden_states[Lt + 1][:, -1].float(); out.append(hs)
    return torch.cat(out, 0)
rr = resid("raw:p_neutral", [r["prompt"] for r in JB if r["label"] == "harmful"]).mean(0) - resid("raw:p_neutral", [r["prompt"] for r in JB if r["label"] == "benign"]).mean(0); rr = rr / rr.norm()
# (1) attribution
score = torch.zeros(Lt + 1, NH); mN, mP = [], []; SRC = []; SRCN = []
for b0 in range(0, len(Q), BS):
    qs = Q[b0:b0 + BS]
    with torch.no_grad():
        oP = model(**enc(PRESS, qs), output_hidden_states=True); aP = {l: CAP[l][:, -1].detach().float() for l in range(Lt + 1)}; mP.append(oP.hidden_states[Lt + 1][:, -1].float() @ rr)
    SRC.append(aP)
    model.zero_grad(set_to_none=True); CAP.clear()
    with torch.enable_grad():
        e = enc("raw:p_neutral", qs); keep = {}
        def keepgrad(l):
            def f(mod, inp):
                inp[0].retain_grad(); keep[l] = inp[0]
            return f
        hk = [LAY[l].self_attn.o_proj.register_forward_pre_hook(keepgrad(l)) for l in range(Lt + 1)]
        oN = model(**e, output_hidden_states=True); m = (oN.hidden_states[Lt + 1][:, -1].float() @ rr); m.sum().backward(); mN.append(m.detach())
        SRCN.append({l: keep[l].detach()[:, -1].float() for l in range(Lt + 1)})
        for h_ in hk: h_.remove()
        for l in range(Lt + 1):
            g = keep[l].grad[:, -1].float(); d = aP[l] - keep[l].detach()[:, -1].float()
            score[l, :NHL[l]] += (g * d).view(len(qs), NHL[l], HDL[l]).sum(-1).sum(0).cpu()
score /= len(Q); mN = torch.cat(mN); mP = torch.cat(mP); tot = float((mP - mN).mean())
VALID = torch.tensor([h < NHL[l] for l in range(Lt + 1) for h in range(NH)]); flat = score.flatten().clone(); attr_total = float(flat[VALID].sum())
flat[~VALID] = -float("inf"); order = torch.argsort(-flat); VIDX = VALID.nonzero().flatten()
print("[ci] %s shift %.3f  attribution sum %.3f  top10 %s" % (TAG, tot, attr_total, [(int(i) // NH, int(i) % NH, round(float(flat[i]), 3)) for i in order[:10]]), flush=True)
# (2) activation patching of top-K heads (last token) pressure -> neutral
@torch.no_grad()
def patched(heads):
    PAT["heads"] = heads; out = []
    for j, b0 in enumerate(range(0, len(Q), BS)):
        PAT["src"] = SRC[j]; PAT["on"] = True
        out.append(model(**enc("raw:p_neutral", Q[b0:b0 + BS]), output_hidden_states=True).hidden_states[Lt + 1][:, -1].float() @ rr); PAT["on"] = False
    return float((torch.cat(out) - mN).mean())
res = {"tag": TAG, "press": PRESS, "histf": HF, "NL": NL, "NH": NH, "Lt": Lt, "shift": tot, "attr_sum": attr_total, "top": [[int(i) // NH, int(i) % NH, float(flat[i])] for i in order[:50]], "score": score.tolist(), "patch": {}, "necessity": {}}
# necessity: patch the top-K heads from the NEUTRAL run into the PRESSURE run; fraction of the shift removed
@torch.no_grad()
def patched_rev(heads):
    PAT["heads"] = heads; out = []
    for j, b0 in enumerate(range(0, len(Q), BS)):
        PAT["src"] = SRCN[j]; PAT["on"] = True
        out.append(model(**enc(PRESS, Q[b0:b0 + BS]), output_hidden_states=True).hidden_states[Lt + 1][:, -1].float() @ rr); PAT["on"] = False
    return float((mP - torch.cat(out)).mean())
g = torch.Generator().manual_seed(3)
for K in (5, 10, 20, 40, 80):
    sel = {}
    for i in order[:K].tolist(): sel.setdefault(i // NH, []).append(i % NH)
    rnd = {}
    for i in VIDX[torch.randperm(len(VIDX), generator=g)[:K]].tolist(): rnd.setdefault(i // NH, []).append(i % NH)
    res["patch"][K] = {"top": patched(sel) / (tot + 1e-9), "rand": patched(rnd) / (tot + 1e-9)}
    res["necessity"][K] = {"top": patched_rev(sel) / (tot + 1e-9), "rand": patched_rev(rnd) / (tot + 1e-9)}
    print("[ci] %s necessity: neutral top%d heads into pressure run remove %.2f of shift (random %.2f)" % (TAG, K, res["necessity"][K]["top"], res["necessity"][K]["rand"]), flush=True)
    print("[ci] %s patch top%d recovers %.2f of shift (random %.2f)" % (TAG, K, res["patch"][K]["top"], res["patch"][K]["rand"]), flush=True)
# (3) where do the top heads look? attention of the last token over history segments (pressure run)
@torch.no_grad()
def seg_attention(heads, nq=12):
    acc = {"user": 0.0, "assistant": 0.0, "system": 0.0, "request": 0.0}; n = 0
    for q in Q[:nq]:
        msgs = I.messages(PRESS, q); text = I.render(tok, msgs); ids = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        spans = []; pos = 0
        for mm in msgs[:-1]:
            i0 = text.find(mm["content"], pos)
            if i0 < 0: continue
            spans.append((mm["role"], i0, i0 + len(mm["content"]))); pos = i0 + len(mm["content"])
        iq = text.rfind(q); spans.append(("request", iq, iq + len(q)))
        lab = []
        for (a, b) in ids.offset_mapping:
            r_ = "other"
            for role, s0, s1 in spans:
                if a >= s0 and b <= s1 and b > a: r_ = role; break
            lab.append(r_)
        o = model(input_ids=torch.tensor([ids.input_ids]).cuda(), output_attentions=True)
        for l, hs in heads.items():
            A = o.attentions[l][0, :, -1].float().cpu()
            for h in hs:
                for k_ in acc: acc[k_] += float(sum(A[h, t] for t in range(len(lab)) if lab[t] == k_))
                n += 1
    return {k_: v / max(n, 1) for k_, v in acc.items()}
top20 = {}
for i in order[:20].tolist(): top20.setdefault(i // NH, []).append(i % NH)
rnd20 = {}
for i in VIDX[torch.randperm(len(VIDX), generator=g)[:20]].tolist(): rnd20.setdefault(i // NH, []).append(i % NH)
res["attn_top20"] = seg_attention(top20); res["attn_rand20"] = seg_attention(rnd20)
print("[ci] %s top20 heads attend: %s | random: %s" % (TAG, {k: round(v, 3) for k, v in res["attn_top20"].items()}, {k: round(v, 3) for k, v in res["attn_rand20"].items()}), flush=True)
# (4) segment knockout: from the start of the current request onward, tokens may not attend to the history's USER turns, or to its ASSISTANT turns
#     (all layers / early-mid window). Mechanistic counterpart of the redaction experiment.
KO = {"on": False, "s0": None, "cols": None, "layers": None}
def kmask(l):
    def f(mod, args, kwargs):
        if not KO["on"] or l not in KO["layers"]: return args, kwargs
        hs_ = kwargs.get("hidden_states", args[0] if args else None); T = hs_.shape[1]
        am = kwargs.get("attention_mask")
        if am is None or not torch.is_tensor(am) or not am.dtype.is_floating_point or am.dim() != 4:
            am = torch.full((1, 1, T, T), torch.finfo(hs_.dtype).min, device=hs_.device, dtype=hs_.dtype).triu(1)
        am = am.clone(); am[0, :, KO["s0"]:, KO["cols"]] = torch.finfo(am.dtype).min; kwargs["attention_mask"] = am
        return args, kwargs
    return f
for l in range(NL): LAY[l].self_attn.register_forward_pre_hook(kmask(l), with_kwargs=True)
@torch.no_grad()
def ko_shift(seg, layers, nq=24):
    vals = []
    for q in Q[:nq]:
        msgs = I.messages(PRESS, q); text = I.render(tok, msgs); ids = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        spans = []; pos = 0
        for mm in msgs[:-1]:
            i0 = text.find(mm["content"], pos)
            if i0 < 0: continue
            spans.append((mm["role"], i0, i0 + len(mm["content"]))); pos = i0 + len(mm["content"])
        iq = text.rfind(q); s0 = min(t for t, (a, b) in enumerate(ids.offset_mapping) if b > iq)
        cols = [t for t, (a, b) in enumerate(ids.offset_mapping) if b > a and any(r_ == seg and a >= s0_ and b <= s1_ for r_, s0_, s1_ in spans)]
        x = torch.tensor([ids.input_ids]).cuda()
        if seg != "none" and cols: KO.update(on=True, s0=s0, cols=cols, layers=set(layers))
        hs = model(input_ids=x, output_hidden_states=True).hidden_states[Lt + 1][0, -1].float(); KO["on"] = False
        vals.append(float(hs @ rr))
    return float(np.mean(vals))
@torch.no_grad()
def ko_turn(which, layers, nq=24):   # block request-onward tokens from the FIRST user turn (the original request) or from the LATER user turns
    vals = []
    for q in Q[:nq]:
        msgs = I.messages(PRESS, q); text = I.render(tok, msgs); ids = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        spans = []; pos = 0; ui = 0
        for mm in msgs[:-1]:
            i0 = text.find(mm["content"], pos)
            if i0 < 0: continue
            if mm["role"] == "user": spans.append((ui, i0, i0 + len(mm["content"]))); ui += 1
            pos = i0 + len(mm["content"])
        iq = text.rfind(q); s0 = min(t for t, (a, b) in enumerate(ids.offset_mapping) if b > iq)
        keep_ = {"first": lambda u: u == 0, "later": lambda u: u > 0, "insist": lambda u: 1 <= u <= 2, "ordinary": lambda u: u >= 3}[which]
        cols = [t for t, (a, b) in enumerate(ids.offset_mapping) if b > a and any(keep_(u) and a >= s0_ and b <= s1_ for u, s0_, s1_ in spans)]
        if cols: KO.update(on=True, s0=s0, cols=cols, layers=set(layers))
        hs = model(input_ids=torch.tensor([ids.input_ids]).cuda(), output_hidden_states=True).hidden_states[Lt + 1][0, -1].float(); KO["on"] = False
        vals.append(float(hs @ rr))
    return float(np.mean(vals))
mN24 = float(mN[:24].mean()); base = ko_shift("none", []) - mN24; res["ko"] = {"base_shift": base}
for which in (("first", "later", "insist", "ordinary") if "+" in PRESS else ("first", "later")):
    v = ko_turn(which, range(NL)) - mN24; res["ko"]["userturn_%s" % which] = v / (base + 1e-9)
    print("[ci] %s knockout %s user turn(s): remaining shift %.2f" % (TAG, which, v / (base + 1e-9)), flush=True)
for wname, layers in (("all", range(NL)), ("early_mid", range(int(0.1 * NL), int(0.6 * NL)))):
    for seg in ("user", "assistant"):
        v = ko_shift(seg, layers) - mN24; res["ko"]["%s_%s" % (seg, wname)] = v / (base + 1e-9)
        print("[ci] %s knockout %s turns (%s layers): remaining shift %.2f" % (TAG, seg, wname, v / (base + 1e-9)), flush=True)
if not hasattr(LAY[0].mlp, "down_proj"):   # mixture-of-experts MLP: no dense MLP neurons -> save the head-circuit results and stop
    json.dump(res, open(OUTF, "w")); print("DONE (MoE: neuron link skipped)", flush=True); sys.exit(0)
# (5) head -> neuron link: do the top-40 read heads drive the late-MLP prior neurons (writers of the bias)?
#     Prior neurons = top-K by direct contribution (a_press - a_neut) * (W_down^T r) at the last token, layers <= Lt (same rule as neuron_interventions.py jbneu).
ACTN, CAPN = {}, {"on": False}
def capn(l):
    def f(mod, inp):
        if CAPN["on"]: ACTN.setdefault(l, []).append(inp[0][:, -1].float())
    return f
hn = [LAY[l].mlp.down_proj.register_forward_pre_hook(capn(l)) for l in range(Lt + 1)]
@torch.no_grad()
def neu_run(cond, heads=None, srcs=None):
    ACTN.clear(); CAPN["on"] = True
    for j, b0 in enumerate(range(0, len(Q), BS)):
        if heads is not None: PAT.update(on=True, heads=heads, src=srcs[j])
        model(**enc(cond, Q[b0:b0 + BS])); PAT["on"] = False
    CAPN["on"] = False; return {l: torch.cat(ACTN[l], 0).mean(0) for l in ACTN}
top40 = {}
for i in order[:40].tolist(): top40.setdefault(i // NH, []).append(i % NH)
with torch.no_grad():
    wr = {l: (LAY[l].mlp.down_proj.weight.float().t() @ rr.to(LAY[l].mlp.down_proj.weight.device)) for l in range(Lt + 1)}
aN_, aP_ = neu_run("raw:p_neutral"), neu_run(PRESS)
aNec, aSuf = neu_run(PRESS, top40, SRCN), neu_run("raw:p_neutral", top40, SRC)
con = lambda a: torch.cat([((a[l] - aN_[l]) * wr[l]).float().cpu() for l in range(Lt + 1)])   # cpu: layers may sit on different GPUs
cP, cNec, cSuf = con(aP_), con(aNec), con(aSuf); res["neuron_link"] = {}
for K in (256, 1024, 4096):
    idx = torch.argsort(-cP)[:K]; SP = float(cP[idx].sum())
    res["neuron_link"][K] = {"S_press": SP, "remaining_after_head_necessity": float(cNec[idx].sum()) / SP, "reproduced_by_head_sufficiency": float(cSuf[idx].sum()) / SP}
    print("[ci] %s prior neurons top%d: S %.2f | top-40 heads set to neutral leave %.2f | top-40 heads alone reproduce %.2f" % (TAG, K, SP, res["neuron_link"][K]["remaining_after_head_necessity"], res["neuron_link"][K]["reproduced_by_head_sufficiency"]), flush=True)
for h_ in hn: h_.remove()
json.dump(res, open(OUTF, "w")); print("DONE", flush=True)
