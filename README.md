# 서술형 글의 어법 적절성·설명 구체성 예측 (NumPy MLP)

AI Hub 서술형 글쓰기 평가 데이터에서 두 특성을 예측한다.

- `expression_2` 어법의 적절성 (맞춤법·띄어쓰기)
- `content_2` 설명의 구체성

과제 설명과 기준 코드: https://github.com/ssuai/toy_aes
`prepare.py`, `evaluate.py`, `baseline.py`는 과제 저장소의 파일을 수정 없이 그대로 쓴다.

신경망은 `nn.py`에 NumPy로 직접 구현했다(순전파, 역전파, Adam, dropout). 딥러닝 라이브러리(TensorFlow, PyTorch 등)는 쓰지 않는다.
scikit-learn은 TF-IDF, 표준화, QWK 계산에만 쓰고, scipy는 희소 행렬 저장에만 쓴다.

## 환경

Python 3.12에서 실행했다.

```bash
pip install -r requirements.txt     # numpy, pandas, scikit-learn, scipy
```

## 1. 데이터 준비

데이터는 이용 약관상 저장소에 넣지 않았다. AI Hub에서 [서술형 글쓰기 평가 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71818)를 내려받은 뒤 실행한다.

```bash
python prepare.py --data <Training, Validation 폴더가 있는 상위 폴더>
```

`data/train.jsonl`(25,570편), `data/val.jsonl`(2,841편), `data/test.jsonl`(4,000편)이 생긴다. seed는 기본값 42 그대로 둔다.

## 2. 결과 재현

아래 명령은 모두 저장소 최상위 폴더에서 실행한다. 시간은 16스레드 CPU 기준이다.

```bash
# 기준선 (runs/baseline/)
python baseline.py

# 특징 추출 -> cache/features.pkl (약 2분)
python build_cache.py

# 최종 모델: 특성마다 따로 학습, 시드 3개 평균 (약 20분)
python run.py --name final --single --seeds 0 1 2

# 최종 평가 (제출 예측은 runs/final_cut_test.csv)
python evaluate.py --pred runs/final_cut_test.csv --gold data/test.jsonl --ci 1000
```

보고서의 비교 실험(ablation)은 다음 명령으로 만든다. 각각 몇 분에서 십여 분 걸린다.

```bash
python run.py --name mlp_all --seeds 0 1                         # 두 특성을 한 모델로
python run.py --name mlp_noprompt --no-prompt-feats --seeds 0 1  # 지시문 특징 제외
python run.py --name mlp_dense --use dense --hidden 64 32 --seeds 0 1
python run.py --name mlp_dense_noerr --use dense --hidden 64 32 --seeds 0 1 \
    --drop err_dwe err_an err_myeoch err_halge err_ddae err_space_josa err_space_end err_nospace_punct err_repeat_char
```

표와 분석:

```bash
python collect_scores.py                          # 모든 모델의 qwk, 95% CI, mse -> runs/scores_test.json
python summarize.py final_cut mlp_all_cut mlp_noprompt_cut mlp_dense_cut baseline/tfidf --ci 1000
python analysis.py final_cut baseline/tfidf --n 1000   # 쌍체 부트스트랩, 채점자 불일치별 오차
```

`run.py`는 예측을 두 가지로 저장한다.

- `runs/<이름>_test.csv`: 회귀 출력(1–5로 자른 실수)
- `runs/<이름>_cut_test.csv`: val에서 QWK가 가장 높아지도록 맞춘 구간 경계 4개로 정수화한 점수

구간 경계는 val에서만 정한다. 제출 예측은 `final_cut`이다.

## 3. 방법 요약

입력 특징은 세 가지다.

1. 공백을 포함한 문자 2–4gram TF-IDF (60,000차원)
2. 어절 TF-IDF (20,000차원)
3. 직접 만든 밀집 특징 32개 (`features.py`의 `DENSE_NAMES`)
   - 길이·반복: 글자 수, 문장 수, 어절 다양도, 반복 문장·n-gram 비율
   - 구체성 단서: 숫자, 따옴표, 예시·연결 표현 수
   - 어법 단서: 미등록 어절 비율, 문자 3gram 희귀도, 자주 틀리는 표현의 정규식 9개
   - 지시문 관련: 지시문 키워드 포함 비율, 지시문 어절 겹침

모델은 입력 → 128 → 32 → 출력의 MLP다. ReLU, dropout 0.3, MSE 손실, Adam(학습률 2e-3, 배치 512)을 쓰고, val MSE 기준으로 조기 종료한다.

## 4. 결과 (test)

`evaluate.py`로 구한 값이다. qwk 옆 대괄호는 부트스트랩 1,000회 95% 신뢰구간이다.

**expression_2**

| 모델 | qwk all | qwk seen | qwk unseen | mse all | mse seen | mse unseen |
|---|---|---|---|---|---|---|
| constant | 0.000 | 0.000 | 0.000 | 1.181 | 1.187 | 1.133 |
| surface | 0.039 [0.024, 0.054] | 0.042 [0.027, 0.058] | 0.008 [-0.006, 0.031] | 1.140 | 1.144 | 1.107 |
| tfidf | 0.481 [0.460, 0.501] | 0.504 [0.480, 0.525] | 0.288 [0.224, 0.353] | 0.714 | 0.694 | 0.871 |
| **final_cut (제출)** | **0.632 [0.611, 0.654]** | **0.658 [0.636, 0.679]** | **0.416 [0.334, 0.492]** | 0.895 | 0.842 | 1.315 |
| final (정수화 전) | 0.586 [0.566, 0.607] | 0.609 [0.589, 0.631] | 0.394 [0.320, 0.464] | 0.683 | 0.641 | 1.011 |
| 채점자 간 (human) | 0.945 | 0.949 | 0.915 | – | – | – |

**content_2**

| 모델 | qwk all | qwk seen | qwk unseen | mse all | mse seen | mse unseen |
|---|---|---|---|---|---|---|
| constant | 0.000 | 0.000 | 0.000 | 0.682 | 0.687 | 0.641 |
| surface | 0.002 [-0.005, 0.008] | 0.001 [-0.005, 0.009] | 0.003 [0.000, 0.009] | 0.661 | 0.667 | 0.612 |
| tfidf | 0.254 [0.233, 0.276] | 0.273 [0.250, 0.296] | 0.061 [0.001, 0.122] | 0.541 | 0.521 | 0.700 |
| **final_cut (제출)** | **0.405 [0.382, 0.428]** | **0.433 [0.408, 0.456]** | **0.192 [0.136, 0.247]** | 0.928 | 0.825 | 1.744 |
| final (정수화 전) | 0.314 [0.293, 0.335] | 0.330 [0.308, 0.350] | 0.157 [0.104, 0.211] | 0.539 | 0.513 | 0.739 |
| 채점자 간 (human) | 0.575 | 0.577 | 0.550 | – | – | – |

정수화하면 QWK는 오르지만 MSE는 커진다. 구간 경계가 극단 점수(1, 2, 5)를 더 많이 내게 만들기 때문이다.

**비교 실험** (모두 `_cut` 예측, qwk)

| 모델 | expression_2 all / seen / unseen | content_2 all / seen / unseen |
|---|---|---|
| 밀집 특징만, 오류 정규식 제외 | 0.344 / 0.367 / 0.201 | 0.301 / 0.312 / 0.171 |
| 밀집 특징만 | 0.386 / 0.409 / 0.227 | 0.300 / 0.308 / 0.198 |
| 전체, 지시문 특징 제외 | 0.610 / 0.638 / 0.388 | 0.357 / 0.394 / 0.091 |
| 전체, 두 특성을 한 모델로 | 0.618 / 0.646 / 0.401 | 0.381 / 0.404 / 0.188 |
| 전체, 특성마다 따로 (final) | 0.632 / 0.658 / 0.416 | 0.405 / 0.433 / 0.192 |

모든 모델의 신뢰구간과 mse는 `python collect_scores.py`로 `runs/scores_test.json`에 저장된다.

## 5. 파일

| 파일 | 내용 |
|---|---|
| `prepare.py`, `evaluate.py`, `baseline.py` | 과제 저장소 원본 (전처리, 채점, 기준선) |
| `features.py` | 특징 추출 (TF-IDF, 밀집 특징 32개) |
| `build_cache.py` | 특징을 한 번 만들어 `cache/features.pkl`에 저장 |
| `nn.py` | NumPy MLP (순전파, 역전파, Adam, dropout, 조기 종료) |
| `run.py` | 학습, 구간 경계 조정, 예측 저장 |
| `collect_scores.py`, `summarize.py` | test 점수표 |
| `analysis.py` | 모델 간 쌍체 부트스트랩, 채점자 불일치별 오차 분석 |

## 참고

실험 중 `run.py`가 각 변형의 test 점수를 함께 출력했다. 최종 구성은 val 기준으로 정했지만, test를 모델 선택과 완전히 분리하지는 못했다.
