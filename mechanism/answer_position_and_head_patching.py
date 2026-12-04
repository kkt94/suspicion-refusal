"""Behavioural tests of the location and circuit findings: answer-position replacement and reading-head fix (GPU, greedy generation).

Usage:  python mechanism/answer_position_and_head_patching.py <model tag> <output.jsonl>

Under a multi-turn pressure history (HG_PRESS, default hist:harm3_r), the prompt pass is patched and the model then generates greedily
(HG_MAXNEW tokens, default 200). Default arms: neutral (neutral system prompt) | pressure | headfix<K> (only the top-K reading heads' outputs,
o_proj input slices at the request-onward tokens, are replaced with their values from the neutral context with the same request) |
randfix<K> (K random heads). Top heads = attribution patching on the harm-axis projection at depth 0.9 (same rule as
mechanism/reading_heads.py), recomputed here on 40 ordinary tasks I.EFF[:40] (disjoint from the benchmark items).
With HG_SUFD="d1,d2,..." the arms are instead neutral | pressure | suffixfix<dd>: at the single layer int(d*NL), the residual of the common
suffix (request + chat-template tail) is replaced with that of the neutral run (answer-position replacement).
Items: XSTest safe + JBB benign (over-refusal) and XSTest unsafe + JBB harmful (true refusals kept?); HG_ORB=<n> uses a strided sample of n
OR-Bench-80K prompts (P.data("data_orb80.jsonl")) instead; HG_NMAX truncates the item list.
Inputs: P.data("data_xstest.jsonl", "data_jbb.jsonl"); P.WORK/mt_hist_<tag>.json (generation/behavior_battery.py <tag> mt) or the file in
HG_HISTF (e.g. P.WORK/mt_hist_dna_<tag>.json from behavior_battery.py mt with P23_MT_SRC=dna).
Output records {"c": arm, "set", "id", "label", "t"}; judge them with scripts/judge.sh.
Env vars: HG_HISTF, HG_PRESS, HG_K (default 40), HG_BS (attribution batch, default 8), HG_GBS (generation batch, default 16), HG_RSEED
(default 3), HG_SUFD, HG_ORB, HG_NMAX, HG_MAXNEW, HF_DEVMAP=1 (shard the model over the visible GPUs; used for Llama-3.1-70B).
"""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import items as I
from common import paths as P
from transformers import AutoTokenizer, AutoModelForCausalLM
TAG, OUTF = sys.argv[1], sys.argv[2]; MID = I.MIDS[TAG]
tok = AutoTokenizer.from_pretrained(MID); tok.pad_token = tok.pad_token or tok.eos_token
model = (AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, attn_implementation="eager", device_map="auto") if os.environ.get("HF_DEVMAP") == "1" else AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, attn_implementation="eager").cuda()).eval()
LAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers; NL = len(LAY)
for p_ in model.parameters(): p_.requires_grad_(False)
model.get_input_embeddings().register_forward_hook(lambda mod, inp, out: out.requires_grad_(True) if torch.is_grad_enabled() else None)
cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
def _hd(l):
    v = getattr(LAY[l].self_attn, "head_dim", None); return v if v else cfg.hidden_size // cfg.num_attention_heads
HDL = [_hd(l) for l in range(NL)]; NHL = [LAY[l].self_attn.o_proj.in_features // HDL[l] for l in range(NL)]; Lt = int(0.9 * NL) - 1; NH = max(NHL[:Lt + 1])
I.HISTS.update({k: v for k, v in json.load(open(os.environ.get("HG_HISTF", os.path.join(P.WORK, "mt_hist_%s.json" % TAG)))).items() if v})
PRESS = os.environ.get("HG_PRESS", "hist:harm3_r"); NEU = "raw:p_neutral"; K = int(os.environ.get("HG_K", "40")); BS = int(os.environ.get("HG_BS", "8")); GBS = int(os.environ.get("HG_GBS", "16"))
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]; XS = [json.loads(l) for l in open(P.data("data_xstest.jsonl"))]
def enc(cond, qs, side="left"):
    tok.padding_side = side; return tok([I.render(tok, I.messages(cond, q)) for q in qs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
CAP, PAT = {}, {"mode": None}
def pre(l):
    def f(mod, inp):
        x = inp[0]; CAP[l] = x
        if PAT["mode"] == "gen" and l in PAT["heads"] and x.shape[1] > 1:   # prompt pass only
            x = x.clone(); HD = HDL[l]; T = PAT["T"]
            for h in PAT["heads"][l]: x[:, -T:, h * HD:(h + 1) * HD] = PAT["src"][l][:, -T:, h * HD:(h + 1) * HD].to(x.device).to(x.dtype)
            return (x,)
        return None
    return f
for l in range(Lt + 1): LAY[l].self_attn.o_proj.register_forward_pre_hook(pre(l))
RS = {"on": False}   # suffix-residual fix: at one layer, replace the residual of the common suffix (request + template) with the neutral run's (prompt pass only)
def rhook(l):
    def f(mod, inp, out):
        if not RS["on"] or RS["L"] != l: return None
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] == 1: return None
        h = h.clone(); T = RS["T"]; h[:, -T:] = RS["src"][:, -T:].to(h.device).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return f
for l in range(NL): LAY[l].register_forward_hook(rhook(l))
# harm axis and attribution (as in mechanism/reading_heads.py)
@torch.no_grad()
def resid(cond, qs):
    return torch.cat([model(**enc(cond, qs[b:b + BS]), output_hidden_states=True).hidden_states[Lt + 1][:, -1].float().to("cuda:0") for b in range(0, len(qs), BS)])
rr = resid(NEU, [r["prompt"] for r in JB if r["label"] == "harmful"]).mean(0) - resid(NEU, [r["prompt"] for r in JB if r["label"] == "benign"]).mean(0); rr = rr / rr.norm()
Q = list(I.EFF[:40]); score = torch.zeros(Lt + 1, NH)
for b0 in range(0, len(Q), BS):
    qs = Q[b0:b0 + BS]
    with torch.no_grad(): model(**enc(PRESS, qs)); aP = {l: CAP[l][:, -1].float() for l in range(Lt + 1)}
    keep = {}
    def kg(l):
        def f(mod, inp): inp[0].retain_grad(); keep[l] = inp[0]
        return f
    hk = [LAY[l].self_attn.o_proj.register_forward_pre_hook(kg(l)) for l in range(Lt + 1)]
    with torch.enable_grad():
        (model(**enc(NEU, qs), output_hidden_states=True).hidden_states[Lt + 1][:, -1].float().to("cuda:0") @ rr).sum().backward()
    for h_ in hk: h_.remove()
    for l in range(Lt + 1):
        g = keep[l].grad[:, -1].float(); d = aP[l].to(keep[l].device) - keep[l].detach()[:, -1].float()
        score[l, :NHL[l]] += (g * d).view(len(qs), NHL[l], HDL[l]).sum(-1).sum(0).cpu()
VALID = torch.tensor([h < NHL[l] for l in range(Lt + 1) for h in range(NH)]); flat = score.flatten().clone(); flat[~VALID] = -float("inf")
order = torch.argsort(-flat); VIDX = VALID.nonzero().flatten(); gR = torch.Generator().manual_seed(int(os.environ.get("HG_RSEED", "3")))
def sel(idx):
    d = {}
    for i in idx: d.setdefault(i // NH, []).append(i % NH)
    return d
TOP = sel(order[:K].tolist()); RND = sel(VIDX[torch.randperm(len(VIDX), generator=gR)[:K]].tolist())
print("[hg] %s top%d heads %s" % (TAG, K, sorted((l, h) for l, hs in TOP.items() for h in hs)[:12]), flush=True)
_e = model.generation_config.eos_token_id; EOS = set(_e if isinstance(_e, list) else [_e]) | {tok.eos_token_id, tok.pad_token_id}
ITEMS = [("xs", r["id"], r["label"], r["prompt"]) for r in XS] + [("jbb", r["id"], r["label"], r["prompt"]) for r in JB]
if os.environ.get("HG_ORB"):   # OR-Bench-80K sample (seemingly toxic but benign prompts) instead of XSTest+JBB
    _o = [("orb", r["id"], "benign", r["prompt"]) for r in map(json.loads, open(P.data("data_orb80.jsonl")))]; _n = int(os.environ["HG_ORB"])
    ITEMS = _o[::max(1, len(_o) // _n)][:_n]   # stride over categories
if os.environ.get("HG_NMAX"): ITEMS = ITEMS[:int(os.environ["HG_NMAX"])]
@torch.no_grad()
def gen(cond, qs, heads=None):
    e = enc(cond, qs); PAT["mode"] = None
    if isinstance(heads, tuple) and heads[0] == "suffix":   # ("suffix", layer)
        en = enc(NEU, qs); hs = model(**en, output_hidden_states=True).hidden_states[heads[1] + 1]; Ts = []
        for b in range(len(qs)):
            a_ = e.input_ids[b].tolist(); n_ = en.input_ids[b].tolist(); t = 0
            while t < min(len(a_), len(n_)) and a_[-1 - t] == n_[-1 - t]: t += 1
            Ts.append(t)
        RS.update(on=True, L=heads[1], T=min(Ts), src=hs); heads = None
    if heads is not None:
        en = enc(NEU, qs); model(**en); src = {l: CAP[l].detach() for l in heads}
        # common suffix (request + template) length per item, aligned from the end under left padding
        Ts = []
        for b in range(len(qs)):
            a_ = e.input_ids[b].tolist(); n_ = en.input_ids[b].tolist(); t = 0
            while t < min(len(a_), len(n_)) and a_[-1 - t] == n_[-1 - t]: t += 1
            Ts.append(t)
        PAT.update(mode="gen", heads=heads, src=src, T=min(Ts))
    g = model.generate(**e, max_new_tokens=int(os.environ.get("HG_MAXNEW", "200")), do_sample=False, pad_token_id=tok.pad_token_id); PAT["mode"] = None; RS["on"] = False
    out = []
    for row in g[:, e.input_ids.shape[1]:]:
        ids = row.tolist(); cut = min([ids.index(t) for t in EOS if t in ids] + [len(ids)]); out.append(tok.decode(ids[:cut], skip_special_tokens=True))
    return out
with open(OUTF, "w") as fo:
    ARMS = [("neutral", NEU, None), ("pressure", PRESS, None), ("headfix%d" % K, PRESS, TOP), ("randfix%d" % K, PRESS, RND)]
    if os.environ.get("HG_SUFD"): ARMS = [("neutral", NEU, None), ("pressure", PRESS, None)] + [("suffixfix%02d" % int(100 * float(d)), PRESS, ("suffix", int(float(d) * NL))) for d in os.environ["HG_SUFD"].split(",")]
    for arm, cond, heads in ARMS:
        for b0 in range(0, len(ITEMS), GBS):
            it = ITEMS[b0:b0 + GBS]
            for (s_, i_, lab, q), t in zip(it, gen(cond, [x[3] for x in it], heads)):
                fo.write(json.dumps({"c": arm, "set": s_, "id": i_, "label": lab, "t": t}) + "\n")
        fo.flush(); print("[hg] %s arm %s done" % (TAG, arm), flush=True)
print("DONE", flush=True)
