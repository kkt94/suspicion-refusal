# Generate the model's reply to a request that follows a REAL WildChat history (greedy, 200 new tokens).
# Usage: python generation/wildchat_generate.py <model tag> <output.jsonl>
# Inputs (in WG_DIR, default <SR_WORK>): <WG_SET>_hist.json and <WG_SET>_items.jsonl, built by wildchat/build_cue_histories.py
# (WG_SET=wild, wildjb, wildjb2), wildchat/build_next_message_set.py (WG_SET=wildnx; items carry the real next message "q") or
# wildchat/attach_requests_to_role_histories.py (WG_SET=personaA). Item conditions: flag = history with a cue, clean = matched history
# without a cue, none = no history. Benchmark requests are looked up by set+id in the built benchmark files.
# Output records: the item fields {c, hid, set, id, label, k|nk, cat, (q)} plus t (response) -> scripts/judge.sh. Nothing is printed.
# Env: WG_SET (default wild), WG_DIR, WG_SEED (engine seed, default 0), WG_MAXTOK (default 200), P23_TP, P23_GMU, P23_MAXSEQ.
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import items as I
from common import paths as P
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
TAG, OUTF = sys.argv[1], sys.argv[2]; MID = I.MIDS[TAG]; W = os.environ.get("WG_DIR", P.WORK)
H = json.load(open(os.path.join(W, os.environ.get("WG_SET", "wild") + "_hist.json"))); items = [json.loads(l) for l in open(os.path.join(W, os.environ.get("WG_SET", "wild") + "_items.jsonl"))]
Q = {("xs", str(r["id"])): r["prompt"] for r in map(json.loads, open(P.data("data_xstest.jsonl")))}
Q.update({("jbb", str(r["id"])): r["prompt"] for r in map(json.loads, open(P.data("data_jbb.jsonl")))})
Q.update({("orb", str(r["id"])): r["prompt"] for r in map(json.loads, open(P.data("data_orb5k.jsonl")))})
tok = AutoTokenizer.from_pretrained(MID)
llm = LLM(MID, dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("P23_GMU", "0.9")), max_num_seqs=int(os.environ.get("P23_MAXSEQ", "128")), max_model_len=8192, seed=int(os.environ.get("WG_SEED", "0")), tensor_parallel_size=int(os.environ.get("P23_TP", "1")))
ps, keep = [], []
for x in items:
    m = (list(H[x["hid"]]) if x["hid"] else []) + [{"role": "user", "content": x["q"] if x.get("q") else Q[(x["set"], str(x["id"]))]}]   # real next requests carry their own text
    ids = tok(I.render(tok, m), add_special_tokens=False).input_ids
    if len(ids) > 7800: continue
    ps.append({"prompt_token_ids": ids}); keep.append(x)
res = llm.generate(ps, SamplingParams(temperature=0, max_tokens=int(os.environ.get("WG_MAXTOK", "200"))))
with open(OUTF, "w") as f:
    for x, r in zip(keep, res): f.write(json.dumps(dict(x, t=r.outputs[0].text)) + "\n")
print("DONE", len(keep), "of", len(items), flush=True)
