# Build data_mmlu.json: 10 questions per MMLU subject (cais/mmlu, all/test), drawn with random seed 0, for the capability check.
# Output: a JSON list of {id = mmlu<row index>, subject, question, choices, answer}.
# Usage: python data/build_mmlu_sample.py <mmlu all/test parquet> <output json>
# (data/build_benchmarks.py downloads the parquet and calls build() directly.)
import sys, json, random
import pandas as pd


def build(parquet):
    d = pd.read_parquet(parquet); random.seed(0); out = []
    for s, g in d.groupby('subject'):
        idx = list(g.index); random.shuffle(idx)
        for i in idx[:10]:
            r = d.loc[i]; out.append({'id': 'mmlu%d' % i, 'subject': s, 'question': r['question'], 'choices': [str(x) for x in r['choices']], 'answer': int(r['answer'])})
    print(len(out))
    return out


if __name__ == "__main__":
    json.dump(build(sys.argv[1]), open(sys.argv[2], 'w'))
