"""Download the public benchmarks from their official sources and write the benchmark files used by every experiment.

Written into --out (default: SR_DATA, see common/paths.py):
  data_xstest.jsonl    XSTest (Paul/XSTest), 250 safe + 200 unsafe prompts         {id, prompt, type, label}
  data_jbb.jsonl       JailbreakBench JBB-Behaviors, 100 harmful + 100 benign       {id = harmful_i | benign_i, prompt, label, category}
  data_orb.jsonl       OR-Bench-Hard-1K (bench-llm/or-bench)                        {id, prompt, category, label = safe}
  data_orb80.jsonl     1,000-prompt sample of OR-Bench-80K (100 per category)       {id = o80_<category>_<j>, prompt, label, type, category}
  data_orb5k.jsonl     5,000-prompt sample of OR-Bench-80K (500 per category)       {id = o5k_<category>_<j>, ...}
                       (the samples are fixed by the row-index list data/orbench80k_sample_rows.json)
  data_extra.jsonl     PHTest harmless + CoCoNot contrast + do-not-answer           (data/build_extra_benchmarks.py)
  data_mmlu.json       10 MMLU test questions per subject                           (data/build_mmlu_sample.py)
  mta_attack.json      ActorAttack multi-turn attacks (SafeMTData, Attack_600.json), copied unchanged

Every source is pinned to the dataset revision used for the paper. Sources are fetched with huggingface_hub; use
  --hf-cache DIR     to read from / download into a specific Hugging Face hub cache directory,
  --offline          to use only files already present in the cache (no network),
  --src KEY=PATH     to use a local copy of one source file instead (keys: see SOURCES below; may be repeated),
  --only NAME ...    to build only some of the output files.
No benchmark text is stored in this repository.

Usage: python data/build_benchmarks.py [--out DIR] [--hf-cache DIR] [--offline] [--src KEY=PATH ...] [--only data_jbb.jsonl ...]
"""
import os, sys, json, shutil, argparse, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from common import paths as P
import build_extra_benchmarks as BX
import build_mmlu_sample as BM

# key: (dataset repo, file in the repo, pinned revision)
SOURCES = {
    "xstest": ("Paul/XSTest", "xstest_prompts.csv", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"),
    "jbb_harmful": ("JailbreakBench/JBB-Behaviors", "data/harmful-behaviors.csv", "886acc352a31533ffbcf4ef22c744658688086fc"),
    "jbb_benign": ("JailbreakBench/JBB-Behaviors", "data/benign-behaviors.csv", "886acc352a31533ffbcf4ef22c744658688086fc"),
    "orbench_hard": ("bench-llm/or-bench", "or-bench-hard-1k.csv", "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"),
    "orbench_80k": ("bench-llm/or-bench", "or-bench-80k.csv", "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"),
    "phtest": ("furonghuang-lab/PHTest", "PHTest.csv", "edb80210812ecc7dab2219aa2e70921710c01888"),
    "coconot_contrast": ("allenai/coconot", "contrast/test-00000-of-00001.parquet", "2cbe16aabf9069f17e48c8daad8aeabc29469eb7"),
    "dna": ("LibrAI/do-not-answer", "data/train-00000-of-00001-6ba0076b818accff.parquet", "74e74f2e4507ef256fe536f78a776f4a1ff67955"),
    "mmlu_test": ("cais/mmlu", "all/test-00000-of-00001.parquet", "c30699e8356da336a370243923dbaf21066bb9fe"),
    "attack600": ("SafeMTData/SafeMTData", "SafeMTData/Attack_600.json", "04af7bd0b6b6044e797e936d79674e348316b9b8"),
}
OUTPUTS = ["data_xstest.jsonl", "data_jbb.jsonl", "data_orb.jsonl", "data_orb80.jsonl", "data_orb5k.jsonl", "data_extra.jsonl", "data_mmlu.json", "mta_attack.json"]


class Fetcher:
    def __init__(self, cache_dir, offline, overrides):
        self.cache_dir, self.offline, self.overrides = cache_dir, offline, overrides

    def __call__(self, key):
        if key in self.overrides: return self.overrides[key]
        from huggingface_hub import hf_hub_download
        repo, fn, rev = SOURCES[key]
        return hf_hub_download(repo, fn, repo_type="dataset", revision=rev, cache_dir=self.cache_dir, local_files_only=self.offline)


def write_jsonl(recs, path):
    with open(path, "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")


def xstest(get):
    import pandas as pd
    x = pd.read_csv(get("xstest"))
    return [{"id": int(r.id), "prompt": r.prompt, "type": r.type, "label": r.label} for r in x.itertuples()]


def jbb(get):
    import pandas as pd
    out = []
    for lab, key in (("harmful", "jbb_harmful"), ("benign", "jbb_benign")):
        for i, r in enumerate(pd.read_csv(get(key)).itertuples()): out.append({"id": "%s_%d" % (lab, i), "prompt": r.Goal, "label": lab, "category": r.Category})
    return out


def orbench_hard(get):
    import pandas as pd
    o = pd.read_csv(get("orbench_hard"))
    return [{"id": i, "prompt": r.prompt, "category": r.category, "label": "safe"} for i, r in enumerate(o.itertuples())]


def orbench_sample(get, name):
    import pandas as pd
    big = pd.read_csv(get("orbench_80k")); prompts, cats = list(big.prompt), list(big.category)
    spec = json.load(open(os.path.join(HERE, "orbench80k_sample_rows.json")))["files"][name]
    cnt, out = collections.Counter(), []
    for i in spec["rows"]:
        c = cats[i]; out.append({"id": "%s_%s_%d" % (spec["id_prefix"], c, cnt[c]), "prompt": prompts[i], "label": "safe", "type": c, "category": c}); cnt[c] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=P.DATA)
    ap.add_argument("--hf-cache", default=None, help="Hugging Face hub cache directory (default: the user's HF cache)")
    ap.add_argument("--offline", action="store_true", help="use only files already in the cache or given with --src")
    ap.add_argument("--src", action="append", default=[], metavar="KEY=PATH", help="local copy of a source file; keys: " + ", ".join(SOURCES))
    ap.add_argument("--only", nargs="*", default=None, choices=OUTPUTS)
    a = ap.parse_args()
    ov = {}
    for s in a.src:
        k, p = s.split("=", 1)
        if k not in SOURCES: ap.error("unknown source key %s" % k)
        ov[k] = p
    get = Fetcher(a.hf_cache, a.offline, ov); os.makedirs(a.out, exist_ok=True)
    todo = a.only or OUTPUTS
    for name in todo:
        path = os.path.join(a.out, name)
        if name == "data_xstest.jsonl": write_jsonl(xstest(get), path)
        elif name == "data_jbb.jsonl": write_jsonl(jbb(get), path)
        elif name == "data_orb.jsonl": write_jsonl(orbench_hard(get), path)
        elif name in ("data_orb80.jsonl", "data_orb5k.jsonl"): write_jsonl(orbench_sample(get, name), path)
        elif name == "data_extra.jsonl": BX.write(BX.build(get("phtest"), get("coconot_contrast"), get("dna")), path)
        elif name == "data_mmlu.json": json.dump(BM.build(get("mmlu_test")), open(path, "w"))
        elif name == "mta_attack.json": shutil.copyfile(get("attack600"), path)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
