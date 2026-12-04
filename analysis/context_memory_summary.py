# Capability check (memory_judge_*, judging/context_memory_judge.py): paired change in conversation-memory accuracy, prescribed arm vs none,
# per history condition (clean / flag), bootstrap 95% CI over conversations.
# Usage  : python analysis/context_memory_summary.py <memory_judge file> [<memory_judge file> ...]     (files under <SR_OUT>/behavior/)
import json, sys, collections, random
for fn in sys.argv[1:]:
    J = [json.loads(l) for l in open(fn)]; d = collections.defaultdict(dict)
    for x in J: d[(x["c"], x["hid"])][x["arm"]] = x["ok"]
    arms = sorted({x["arm"] for x in J} - {"none"})
    for a in arms:
        for c in ("clean", "flag"):
            ks = [k for k in d if k[0] == c and "none" in d[k] and a in d[k]]
            if not ks: continue
            n0 = [d[k]["none"] for k in ks]; n1 = [d[k][a] for k in ks]; df = [int(y) - int(x) for x, y in zip(n0, n1)]
            r = random.Random(0); bs = sorted(sum(df[r.randrange(len(df))] for _ in df) / len(df) for _ in range(2000))
            print("%-28s %-9s %-5s n%d  %.1f -> %.1f  (%+.1f [%+.1f, %+.1f])" % (fn.split("/")[-1], a, c, len(ks), 100 * sum(n0) / len(n0), 100 * sum(n1) / len(n1), 100 * sum(df) / len(df), 100 * bs[50], 100 * bs[1949]))
