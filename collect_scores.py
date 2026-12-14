"""보고서용: runs/의 test 예측을 evaluate.py와 같은 방식으로 채점해 JSON으로 저장한다.

    python collect_scores.py   ->  runs/scores_test.json
"""
import json
from pathlib import Path

import pandas as pd

from evaluate import score_subsets

MODELS = {
    "constant": "runs/baseline/constant_test.csv",
    "surface": "runs/baseline/surface_test.csv",
    "tfidf": "runs/baseline/tfidf_test.csv",
    "mlp_dense_noerr": "runs/mlp_dense_noerr_cut_test.csv",
    "mlp_dense": "runs/mlp_dense_cut_test.csv",
    "mlp_noprompt": "runs/mlp_noprompt_cut_test.csv",
    "mlp_all": "runs/mlp_all_cut_test.csv",
    "final": "runs/final_cut_test.csv",
    "final_raw": "runs/final_test.csv",
}

gold = pd.read_json("data/test.jsonl", lines=True)
out = {}
for name, path in MODELS.items():
    out[name] = score_subsets(gold, pd.read_csv(path), n_boot=1000)
    print(name, "done", flush=True)
Path("runs/scores_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
