"""특징을 한 번만 만들어 cache/에 저장한다 (몇 분 걸림)."""
import pickle
import time
from pathlib import Path

import pandas as pd

from features import FeatureBuilder

Path("cache").mkdir(exist_ok=True)
t0 = time.time()
train = pd.read_json("data/train.jsonl", lines=True)
fb = FeatureBuilder()
parts = {"train": fb.fit_transform(train)}
print("train done", round(time.time() - t0), "s", flush=True)
for s in ["val", "test"]:
    parts[s] = fb.transform(pd.read_json(f"data/{s}.jsonl", lines=True))
    print(s, "done", round(time.time() - t0), "s", flush=True)
with open("cache/features.pkl", "wb") as f:
    pickle.dump(parts, f)
print({k: (v["char"].shape, v["span"].shape, v["dense"].shape) for k, v in parts.items()})
