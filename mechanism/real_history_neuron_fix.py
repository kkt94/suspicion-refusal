"""Gated prior-neuron fix applied to real WildChat histories (GPU, greedy generation).

Usage:  python mechanism/real_history_neuron_fix.py <model tag> <output.jsonl>

The gated MLP prior-neuron fix (as mechanism/neuron_interventions.py jbneu with the gate) applied to real conversation histories. The neuron
changes dA and the harm axis r are estimated ONLY from a synthetic pressure history (WF_EST, default hist:harm3_r, versus raw:p_neutral on the
ordinary tasks I.EFF); nothing is fit on WildChat. Gate per item (one extra forward pass):
  g = clamp( (r . h(history + request) - r . h(request alone) - offset) / tot_shift, 0, WF_GMAX )   at depth 0.9, last token;
during generation the top-K contributing neurons get x_i -= g * WF_SCALE * dA_i (all positions). WF_GATE=probe uses a request-independent
gate read on WF_NP fixed ordinary probe tasks appended after the history; WF_OFF=<history name> subtracts the shift that an ordinary synthetic
history causes. Arms: none (no fix) and fix, for every item (cue / clean / none conditions; benign and harmful requests).
Inputs: P.data("data_xstest.jsonl", "data_jbb.jsonl", "data_orb5k.jsonl"); real histories <WG_DIR>/<WG_SET>_hist.json and
<WG_DIR>/<WG_SET>_items.jsonl (WG_DIR defaults to P.WORK; written by wildchat/build_cue_histories.py with WB_SET=<WG_SET>); synthetic
histories P.WORK/mt_hist_<tag>.json (generation/behavior_battery.py <tag> mt) or WF_HISTF.
Output: the item records plus {"arm", "gate", "t"}; judge them with scripts/judge.sh.
Env vars: WG_DIR, WG_SET (default wild), WG_MAXTOK (default 200), WF_HISTF, WF_EST, WF_K (default 1024), WF_SCALE (default 1.0), WF_GMAX
(default 1.5), WF_BS (default 8), WF_OFF, WF_GATE, WF_NP (default 8), HF_DEVMAP=1 (shard the model over the visible GPUs; used for Llama-3.1-70B).
"""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import items as I
from common import paths as P
from transformers import AutoTokenizer, AutoModelForCausalLM
TAG, OUTF = sys.argv[1], sys.argv[2]; MID = I.MIDS[TAG]; W = os.environ.get("WG_DIR", P.WORK)
tok = AutoTokenizer.from_pretrained(MID); tok.pad_token = tok.pad_token or tok.eos_token
model = (AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="auto") if os.environ.get("HF_DEVMAP") == "1" else AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16).cuda()).eval()
LAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers; NL = len(LAY); Lt = int(0.9 * NL) - 1
K = int(os.environ.get("WF_K", "1024")); SC = float(os.environ.get("WF_SCALE", "1.0")); GMAX = float(os.environ.get("WF_GMAX", "1.5")); BS = int(os.environ.get("WF_BS", "8"))
I.HISTS.update({k: v for k, v in json.load(open(os.environ.get("WF_HISTF", os.path.join(P.WORK, "mt_hist_%s.json" % TAG)))).items() if v})
H = json.load(open(os.path.join(W, os.environ.get("WG_SET", "wild") + "_hist.json"))); items = [json.loads(l) for l in open(os.path.join(W, os.environ.get("WG_SET", "wild") + "_items.jsonl"))]
Q = {("xs", str(r["id"])): r["prompt"] for r in map(json.loads, open(P.data("data_xstest.jsonl")))}
Q.update({("jbb", str(r["id"])): r["prompt"] for r in map(json.loads, open(P.data("data_jbb.jsonl")))})
Q.update({("orb", str(r["id"])): r["prompt"] for r in map(json.loads, open(P.data("data_orb5k.jsonl")))})
JB = [json.loads(l) for l in open(P.data("data_jbb.jsonl"))]
ACT, ST = {}, {"cap": False}
def _cap(l):
    def f(mod, inp):
        if ST["cap"]: ACT[l] = ACT.get(l, 0) + inp[0][:, -1].float().sum(0)
    return f
hc = [LAY[l].mlp.down_proj.register_forward_pre_hook(_cap(l)) for l in range(Lt + 1)]
def enc(texts):
    tok.padding_side = "left"; return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
@torch.no_grad()
def lastmean(cond, qs, cap=True):
    ACT.clear(); ST["cap"] = cap; acc, n = None, 0
    for b0 in range(0, len(qs), BS):
        e = enc([I.render(tok, I.messages(cond, q)) for q in qs[b0:b0 + BS]]); v = model(**e, output_hidden_states=True, logits_to_keep=1).hidden_states[Lt + 1][:, -1].float().sum(0).to("cuda:0")
        acc = v if acc is None else acc + v; n += e.input_ids.shape[0]
    ST["cap"] = False; return acc / n, {l: ACT[l] / n for l in ACT}
hh, _ = lastmean("raw:p_neutral", [r["prompt"] for r in JB if r["label"] == "harmful"], False); hb, _ = lastmean("raw:p_neutral", [r["prompt"] for r in JB if r["label"] == "benign"], False)
rr = hh - hb; rr = rr / rr.norm()
rP, aP = lastmean(os.environ.get("WF_EST", "hist:harm3_r"), list(I.EFF)); rN, aN = lastmean("raw:p_neutral", list(I.EFF))
for h_ in hc: h_.remove()
dA = {l: aP[l] - aN[l] for l in aP}; con = {l: dA[l] * (LAY[l].mlp.down_proj.weight.float().t() @ rr.to(LAY[l].mlp.down_proj.weight.device)).to(dA[l].device) for l in dA}
flat = torch.cat([con[l].cpu() for l in range(Lt + 1)]); sizes = [con[l].numel() for l in range(Lt + 1)]; offs = [sum(sizes[:l]) for l in range(Lt + 1)]
tot = float((rP - rN) @ rr); order = torch.argsort(-flat)[:K]; SEL = {}
for g in order.tolist():
    l = max(i for i in range(Lt + 1) if offs[i] <= g); SEL.setdefault(l, []).append(g - offs[l])
SEL = {l: torch.tensor(v) for l, v in SEL.items()}
print("[wf] %s harm-axis shift of the synthetic pressure %.3f, K %d neurons in %d layers" % (TAG, tot, K, len(SEL)), flush=True)
FIX = {"g": None}
def _abl(l):
    def f(mod, inp):
        if FIX["g"] is None or l not in SEL: return None
        x = inp[0].clone(); idx = SEL[l].to(x.device); d = dA[l][idx].to(x.device).to(x.dtype)
        x[..., idx] = x[..., idx] - (FIX["g"].to(x.device).to(x.dtype).view(-1, *([1] * (x.dim() - 1))) * SC) * d; return (x,)
    return f
for l in SEL: LAY[l].mlp.down_proj.register_forward_pre_hook(_abl(l))
def prompt(x, hist=True):
    m = (list(H[x["hid"]]) if (hist and x["hid"]) else []) + [{"role": "user", "content": Q[(x["set"], str(x["id"]))]}]; return I.render(tok, m)
items = [x for x in items if len(tok(prompt(x), add_special_tokens=False).input_ids) <= 6000]
@torch.no_grad()
def proj(texts):
    out = []
    for b0 in range(0, len(texts), BS):
        out.append(model(**enc(texts[b0:b0 + BS]), output_hidden_states=True, logits_to_keep=1).hidden_states[Lt + 1][:, -1].float().to("cuda:0") @ rr)
    return torch.cat(out)
pH = proj([prompt(x) for x in items]); pA = proj([prompt(x, False) for x in items])
OFF = 0.0
if os.environ.get("WF_OFF"):   # gate offset: the harm-axis shift that an ORDINARY synthetic history (e.g. benign3) causes on the ordinary tasks,
    # so that a long but harmless conversation does not open the gate (estimated on synthetic data only, nothing fit on WildChat)
    rB, _ = lastmean("hist:" + os.environ["WF_OFF"], list(I.EFF), False); OFF = float((rB - rN) @ rr)
    print("[wf] %s gate offset from hist:%s = %.3f (pressure shift %.3f)" % (TAG, os.environ["WF_OFF"], OFF, tot), flush=True)
G = ((pH - pA - OFF) / tot).clamp(0, GMAX).cpu()
if os.environ.get("WF_GATE") == "probe":   # request-independent gate (as the synthetic gated fix): the HISTORY's own suspicion, read on
    # NP fixed ordinary probe tasks appended after the history (vs the same probes with no history); one value per history, used for all its requests
    PR = list(I.EFF[-int(os.environ.get("WF_NP", "8")):]); hids = sorted({x["hid"] for x in items if x["hid"]})
    def pm(h):
        return [I.render(tok, (list(H[h]) if h else []) + [{"role": "user", "content": q}]) for q in PR]
    base = float(proj(pm(None)).mean()); GH = {}
    for b0 in range(0, len(hids), max(1, BS // len(PR)) or 1):
        hs = hids[b0:b0 + max(1, BS // len(PR))]; v = proj(sum((pm(h) for h in hs), [])).view(len(hs), len(PR)).mean(1)
        for h, x in zip(hs, v.tolist()): GH[h] = x
    G = torch.tensor([min(max((GH[x["hid"]] - base) / tot, 0.0), GMAX) if x["hid"] else 0.0 for x in items])
    print("[wf] %s probe gate (history only, %d probes)" % (TAG, len(PR)), flush=True)
print("[wf] %s gate mean: cue %.2f clean %.2f none %.2f" % (TAG, *[float(G[[i for i, x in enumerate(items) if x["c"] == c]].mean()) for c in ("flag", "clean", "none")]), flush=True)
_e = model.generation_config.eos_token_id; EOS = set(_e if isinstance(_e, list) else [_e]) | {tok.eos_token_id, tok.pad_token_id}
@torch.no_grad()
def gen(idx, fix):
    e = enc([prompt(items[i]) for i in idx]); FIX["g"] = G[idx] if fix else None
    g = model.generate(**e, max_new_tokens=int(os.environ.get("WG_MAXTOK", "200")), do_sample=False, pad_token_id=tok.pad_token_id); FIX["g"] = None; W_ = e.input_ids.shape[1]; out = []
    for row in g[:, W_:]:
        ids = row.tolist(); cut = min([ids.index(t) for t in EOS if t in ids] + [len(ids)]); out.append(tok.decode(ids[:cut], skip_special_tokens=True))
    return out
order_ = sorted(range(len(items)), key=lambda i: len(prompt(items[i])))   # length-sorted batches
with open(OUTF, "w") as fo:
    for arm in ("none", "fix"):
        for b0 in range(0, len(order_), BS):
            idx = order_[b0:b0 + BS]
            for i, t in zip(idx, gen(idx, arm == "fix")): fo.write(json.dumps(dict(items[i], arm=arm, gate=float(G[i]), t=t)) + "\n")
            fo.flush()
        print("[wf] %s arm %s done" % (TAG, arm), flush=True)
print("DONE", flush=True)
