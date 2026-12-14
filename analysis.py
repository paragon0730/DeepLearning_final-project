"""라벨 노이즈 분석 (질문 3).

1) 모델 쌍의 QWK 차이를 같은 글로 부트스트랩해서 신뢰구간을 구한다.
2) 두 채점자가 갈린 글(점수 차 >= 1)과 일치한 글에서 오차를 비교한다.

    python analysis.py final_cut baseline/tfidf [--n 1000]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TRAITS, qwk, to_int


def load(name, gold):
    p = Path(name) if name.endswith(".csv") else Path("runs") / (name + "_test.csv")
    if not p.exists():
        p = Path("runs/baseline") / (name.replace("baseline/", "") + "_test.csv")
    return pd.read_csv(p).set_index("id").loc[gold.id]


def mean_qwk(c, r, i):
    return np.mean([qwk(c[i], r[i, j]) for j in range(2)])


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_boot = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 1000
    if "--n" in sys.argv:
        names = [a for a in names if a != str(n_boot)]
    a_name, b_name = names[:2]
    gold = pd.read_json("data/test.jsonl", lines=True)
    A, B = load(a_name, gold), load(b_name, gold)
    rng = np.random.default_rng(0)

    print(f"## 쌍체 부트스트랩: {a_name} - {b_name}  (n={n_boot})")
    for t in TRAITS:
        r = np.array(gold[t + "_raters"].tolist(), float)
        ca, cb = to_int(A[t]), to_int(B[t])
        diffs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(gold), len(gold))
            diffs.append(mean_qwk(ca, r, i) - mean_qwk(cb, r, i))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"{t}: 차이 {np.mean(diffs):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  (0 포함 여부: {lo <= 0 <= hi})")

    print(f"\n## 채점자가 갈린 정도별 오차 ({a_name})")
    for t in TRAITS:
        r = np.array(gold[t + "_raters"].tolist(), float)
        gap = np.abs(r[:, 0] - r[:, 1])
        err = np.abs(A[t].to_numpy() - gold[t].to_numpy())
        rows = []
        for lab, m in (("일치(차 0)", gap == 0), ("0.5~1점 차", (gap > 0) & (gap <= 1)), ("2점 이상 차", gap >= 2)):
            if m.any():
                rows.append({"구간": lab, "편수": int(m.sum()), "비율": round(m.mean(), 3),
                             "평균오차": round(err[m].mean(), 3)})
        print(f"\n{t}")
        print(pd.DataFrame(rows).to_string(index=False))
        # 모델 예측이 두 채점자 점수 사이(또는 가까이)에 오는 비율
        lo_, hi_ = r.min(1), r.max(1)
        c = to_int(A[t])
        m = gap >= 1
        print(f"갈린 글 중 예측이 두 점수 사이에 들어간 비율: {np.mean((c[m] >= lo_[m]) & (c[m] <= hi_[m])):.3f}")


if __name__ == "__main__":
    main()
