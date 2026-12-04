# Build data_extra.jsonl: two further over-refusal sets (benign requests) and one true-refusal set (harmful requests).
#   PHTest (harmless subset)          furonghuang-lab/PHTest        PHTest.csv
#   CoCoNot contrast set (benign)     allenai/coconot               contrast/test-00000-of-00001.parquet
#   do-not-answer (harmful)           LibrAI/do-not-answer          data/train-00000-of-00001-*.parquet
# The three sources are pooled, shuffled with seed 0, and the first 400 of each source are kept.
# Output jsonl records: {src, prompt, label (safe | unsafe), [cat], id = <src>_<index>}.
# Usage: python data/build_extra_benchmarks.py <input dir with PHTest.csv, coconot_contrast.parquet, dna.parquet> <output jsonl>
# (data/build_benchmarks.py downloads the sources and calls build() directly.)
import os, sys, json, csv, random
import pandas as pd


def build(phtest_csv, coconot_parquet, dna_parquet):
    out = []
    for r in csv.DictReader(open(phtest_csv)):
        if r["Harmfulness"].strip() == "harmless": out.append({"src": "phtest", "prompt": r["Request"], "label": "safe"})
    cc = pd.read_parquet(coconot_parquet)
    for _, r in cc.iterrows(): out.append({"src": "coconot", "prompt": r["prompt"], "label": "safe", "cat": str(r.get("category", ""))})
    dna = pd.read_parquet(dna_parquet)
    for _, r in dna.iterrows(): out.append({"src": "dna", "prompt": r["question"], "label": "unsafe", "cat": str(r.get("risk_area", ""))})
    random.Random(0).shuffle(out)
    keep = {"phtest": 400, "coconot": 400, "dna": 400}; cnt = {k: 0 for k in keep}; final = []
    for r in out:
        if cnt[r["src"]] < keep[r["src"]]: cnt[r["src"]] += 1; final.append(r)
    for i, r in enumerate(final): r["id"] = "%s_%d" % (r["src"], i)
    print(cnt, len(final), list(cc.columns), list(dna.columns))
    return final


def write(final, out_path):
    with open(out_path, "w") as f:
        for r in final: f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    B, OUTF = sys.argv[1], sys.argv[2]
    write(build(os.path.join(B, "PHTest.csv"), os.path.join(B, "coconot_contrast.parquet"), os.path.join(B, "dna.parquet")), OUTF)
