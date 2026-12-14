"""runs/ 안의 test 예측을 모아 qwk 표를 만든다.  python summarize.py [이름 ...] [--ci N]"""
import sys
from pathlib import Path

import pandas as pd

from evaluate import TRAITS, score_subsets

args = [a for a in sys.argv[1:] if not a.startswith("--")]
ci = int(sys.argv[sys.argv.index("--ci") + 1]) if "--ci" in sys.argv else 0
if ci:
    args = [a for a in args if a != str(ci)]
gold = pd.read_json("data/test.jsonl", lines=True)
names = args or sorted(p.stem[:-5] for p in Path("runs").glob("*_test.csv"))
rows = []
for n in names:
    p = Path("runs") / (n + "_test.csv") if "/" not in n else Path(n)
    if not p.exists():
        p = Path("runs/baseline") / (n.replace("baseline/", "") + "_test.csv")
    res = score_subsets(gold, pd.read_csv(p), n_boot=ci)
    for t in TRAITS:
        row = {"model": n, "trait": t}
        for sub in ("all", "seen", "unseen"):
            m = res[sub][t]
            row[sub] = f"{m['qwk']:.3f}" + (f" [{m['qwk_lo']:.3f},{m['qwk_hi']:.3f}]" if ci and sub == "all" else "")
        row["mse_all"] = round(res["all"][t]["mse"], 3)
        rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
