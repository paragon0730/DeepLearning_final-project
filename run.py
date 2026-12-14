"""NumPy MLP 실험. 예측은 runs/<이름>_{val,test}.csv 로 저장한다.

    python run.py --name mlp_all --seeds 0 1                  # 두 특성을 한 모델로
    python run.py --name final --single --seeds 0 1 2         # 특성마다 따로 (최종 모델)
    python run.py --name mlp_dense --use dense --hidden 64 32 # 밀집 특징만

--use 로 쓸 특징(span, word, char, dense)을 고른다. 기본값은 span word dense.
같은 이름으로 _cut_{val,test}.csv 도 저장한다 (val에서 맞춘 구간 경계로 정수화한 예측).
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from evaluate import TRAITS, score_subsets, table
from features import PROMPT_FEATS, select
from nn import MLP

OUT = Path("runs")


def to_int(p):
    return np.clip(np.floor(np.asarray(p) + 0.5), 1, 5).astype(int)


def mean_qwk(pred_int, raters):
    return np.mean([cohen_kappa_score(pred_int, raters[:, j].astype(int), weights="quadratic", labels=[1, 2, 3, 4, 5])
                    for j in range(raters.shape[1])])


def tune_cuts(pred, raters, rounds=3):
    """val에서 QWK가 가장 높아지는 구간 경계 4개를 좌표별로 찾는다."""
    cuts = np.array([1.5, 2.5, 3.5, 4.5])
    grid = np.arange(1.0, 5.01, 0.05)
    for _ in range(rounds):
        for k in range(4):
            lo = cuts[k - 1] + 0.05 if k else 1.0
            hi = cuts[k + 1] - 0.05 if k < 3 else 5.0
            best, arg = -1, cuts[k]
            for g in grid[(grid >= lo) & (grid <= hi)]:
                c = cuts.copy()
                c[k] = g
                q = mean_qwk(1 + np.searchsorted(c, pred), raters)
                if q > best:
                    best, arg = q, g
            cuts[k] = arg
    return cuts


def fit_predict(Xtr, Ytr, Xva, Yva, Xte, seeds, args):
    pv, pt = [], []
    for sd in seeds:
        net = MLP(Xtr.shape[1], hidden=tuple(args.hidden), n_out=Ytr.shape[1], dropout=args.dropout,
                  lr=args.lr, weight_decay=args.wd, seed=sd)
        best = net.fit(Xtr, Ytr, Xva, Yva, epochs=args.epochs, batch=args.batch, patience=args.patience, log=None)
        print(f"    seed {sd}: best val mse {best:.4f}", flush=True)
        pv.append(net.predict(Xva))
        pt.append(net.predict(Xte))
    return np.mean(pv, 0), np.mean(pt, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--use", nargs="+", default=["span", "word", "dense"])
    ap.add_argument("--drop", nargs="*", default=[], help="뺄 밀집 특징 이름")
    ap.add_argument("--no-prompt-feats", action="store_true", help="지시문 정보를 쓰는 특징을 뺀다")
    ap.add_argument("--single", action="store_true", help="특성마다 따로 학습")
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 32])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    parts = pickle.load(open("cache/features.pkl", "rb"))
    drop = list(args.drop) + (PROMPT_FEATS if args.no_prompt_feats else [])
    X = {s: select(parts[s], args.use, drop) for s in parts}
    df = {s: pd.read_json(f"data/{s}.jsonl", lines=True) for s in ["train", "val", "test"]}
    Y = {s: df[s][TRAITS].to_numpy(np.float32) for s in df}
    print(f"[{args.name}] 입력 {X['train'].shape[1]}차원", flush=True)

    t0 = time.time()
    groups = [[0], [1]] if args.single else [[0, 1]]
    pv = np.zeros((len(df["val"]), 2))
    pt = np.zeros((len(df["test"]), 2))
    for g in groups:
        print(f"  출력 {[TRAITS[i] for i in g]}", flush=True)
        v, t = fit_predict(X["train"], Y["train"][:, g], X["val"], Y["val"][:, g], X["test"], args.seeds, args)
        pv[:, g], pt[:, g] = v, t
    print(f"  학습 {time.time() - t0:.0f}초")

    # 구간 경계를 val에서 맞춰 정수 점수로 바꾼 것도 같이 저장
    raters_val = {t: np.array(df["val"][t + "_raters"].tolist()) for t in TRAITS}
    for tag, mode in (("", "raw"), ("_cut", "cut")):
        res = {}
        for s, P in (("val", pv), ("test", pt)):
            cols = {}
            for k, t in enumerate(TRAITS):
                p = np.clip(P[:, k], 1, 5)
                if mode == "cut":
                    cuts = tune_cuts(np.clip(pv[:, k], 1, 5), raters_val[t])
                    p = 1 + np.searchsorted(cuts, p).astype(float)
                cols[t] = p
            out = pd.DataFrame({"id": df[s].id, **cols})
            out.to_csv(OUT / f"{args.name}{tag}_{s}.csv", index=False)
            res[s] = score_subsets(df[s], out)
        print(f"\n== {args.name}{tag}")
        print(table({"val": res["val"], "test": res["test"]}))


if __name__ == "__main__":
    main()
