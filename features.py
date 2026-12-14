"""글 -> 특징 행렬.

희소 특징: 문자 1-3gram TF-IDF, 어절 1gram TF-IDF
밀집 특징: 길이/반복/구체성 신호, 어법 신호(미등록 어절, 문자 3gram 희귀도 등), 지시문 키워드 겹침
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

PUNCT = re.compile(r"[^\w가-힣]+")
EXAMPLE_WORDS = ["예를 들어", "예를들어", "예컨대", "예시", "예로", "가령", "처럼", "같은"]
CONNECT_WORDS = ["때문", "그래서", "따라서", "왜냐하면", "하지만", "그러나", "또한", "즉"]

# 흔한 맞춤법/띄어쓰기 오류 꼴 (정규식). 글 100자당 개수로 쓴다.
ERR_PATTERNS = {
    "err_dwe": r"됬|됀|되서|되요|안됀|안돼는",
    "err_an": r"않 ?[되돼]|안 ?(?:한다|했|하)|않(?:은|는) ?다",
    "err_myeoch": r"몇일|왠지|웬만|웬일|역활|희안|금새|어떻해|어떡게",
    "err_halge": r"[가-힣]{1,3}(?:할께|할려|갈께|올께|할지라두)|[가-힣]할 ?수 ?없|\bㅇ",
    "err_ddae": r"[가-힣]{2}때(?=[ ,.])|[가-힣]{2}것(?=[이은을도])|[가-힣]수(?=[있없])",
    "err_space_josa": r"[가-힣] (?:은|는|이|가|을|를|에|의|도|로|과|와)(?= |[.,])",
    "err_space_end": r"[가-힣] (?:이다|한다|된다|있다|없다|이며|하고)(?=[ .,])",
    "err_nospace_punct": r"[.!?,][가-힣A-Za-z]",
    "err_repeat_char": r"(.)\1{3,}",
}
ERR_NAMES = list(ERR_PATTERNS)
ERR_RE = {k: re.compile(v) for k, v in ERR_PATTERNS.items()}

DENSE_NAMES = [
    "log_len", "log_sents", "sent_len", "ttr", "dup_sent", "digits", "quotes",
    "example", "connect", "word_rep3", "char_rep5", "long_word_ratio", "mean_word_len",
    "no_end_punct", "jamo", "oov_word", "tri_mean", "tri_low", "tri_min",
    "kw_cover", "prompt_overlap", "double_space", "paren",
] + ERR_NAMES
# 지시문 정보를 쓰는 특징 (Q4 실험에서 빼고 비교)
PROMPT_FEATS = ["kw_cover", "prompt_overlap"]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def words_of(text):
    return [w for w in PUNCT.sub(" ", text).split() if w]


def clean_keywords(kws):
    """'인간(사람)' 같은 꼴은 앞뒤를 따로 키워드로 본다."""
    out = []
    for k in kws:
        out += [p for p in re.split(r"[()/,\s]+", k) if len(p) >= 1]
    return out


class Language:
    """train 글에서 어절 빈도와 문자 3gram 빈도를 센다.
    train 글 자신의 기여분은 빼고(leave-one-out) 점수를 매겨서 train만 유리해지지 않게 한다."""

    def __init__(self, texts):
        self.words = Counter()
        self.tri = Counter()
        for t in texts:
            ws, tr = self._count(t)
            self.words.update(ws)
            self.tri.update(tr)
        self.n_tri = sum(self.tri.values())

    @staticmethod
    def _count(text):
        ws = Counter(words_of(text))
        s = re.sub(r"\s+", " ", text)
        tr = Counter(s[i:i + 3] for i in range(len(s) - 2))
        return ws, tr

    def score(self, text, own):
        ws, tr = self._count(text)
        wtot = max(sum(ws.values()), 1)
        k = 1 if own else 0
        oov = sum(c for w, c in ws.items() if self.words[w] - k * c < 2) / wtot
        lp = []
        for g, c in tr.items():
            f = self.tri[g] - k * c
            lp += [np.log((f + 1) / (self.n_tri + 1))] * c
        lp = np.array(lp) if lp else np.zeros(1)
        return oov, lp.mean(), (lp < np.log(5 / self.n_tri)).mean(), np.percentile(lp, 5)


def dense_row(row, lang, own):
    text = row.text
    sents = sentences(text)
    ws = words_of(text)
    n_sent = max(len(sents), 1)
    n_w = max(len(ws), 1)
    oov, tri_mean, tri_low, tri_min = lang.score(text, own)

    w3 = [tuple(ws[i:i + 3]) for i in range(len(ws) - 2)]
    c5 = [text[i:i + 5] for i in range(len(text) - 4)]
    kws = clean_keywords(row.keywords)
    kw_cover = np.mean([k in text for k in kws]) if kws else 0.0
    pset = set(words_of(row.prompt))
    p_over = len(pset & set(ws)) / max(len(pset), 1)

    return [
        np.log1p(len(text)),
        np.log1p(n_sent),
        len(text) / n_sent,
        len(set(ws)) / n_w,
        1 - len(set(sents)) / n_sent,
        len(re.findall(r"\d+", text)),
        text.count("'") + text.count('"') + text.count("“"),
        sum(text.count(w) for w in EXAMPLE_WORDS),
        sum(text.count(w) for w in CONNECT_WORDS),
        1 - len(set(w3)) / max(len(w3), 1),
        1 - len(set(c5)) / max(len(c5), 1),
        np.mean([len(w) >= 9 for w in ws]) if ws else 0.0,
        np.mean([len(w) for w in ws]) if ws else 0.0,
        float(not re.search(r"[.!?]\s*$", text.strip())),
        len(re.findall(r"[ㄱ-ㅎㅏ-ㅣ]", text)),
        oov, tri_mean, tri_low, tri_min,
        kw_cover, p_over,
        text.count("  "),
        text.count("(") + text.count(")"),
    ] + [100 * len(ERR_RE[k].findall(text)) / max(len(text), 1) for k in ERR_NAMES]


def dense_matrix(df, lang, own):
    return np.array([dense_row(r, lang, own) for r in df.itertuples()], dtype=np.float64)


class FeatureBuilder:
    """train으로 어휘와 통계를 맞추고, 어느 분할이든 같은 변환을 적용한다."""

    def __init__(self, max_char=60000, max_word=20000):
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5,
                                    sublinear_tf=True, max_features=max_char, dtype=np.float32)
        self.word = TfidfVectorizer(analyzer="word", token_pattern=r"[가-힣A-Za-z0-9]+", min_df=5,
                                    sublinear_tf=True, max_features=max_word, dtype=np.float32)
        self.span = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=8,
                                    sublinear_tf=True, max_features=max_char, dtype=np.float32)
        self.scaler = StandardScaler()

    def fit_transform(self, train):
        self.lang = Language(train.text)
        c = self.char.fit_transform(train.text)
        w = self.word.fit_transform(train.text)
        sp = self.span.fit_transform(train.text)
        d = self.scaler.fit_transform(dense_matrix(train, self.lang, own=True))
        return self._pack(c, w, sp, d)

    def transform(self, df):
        c = self.char.transform(df.text)
        w = self.word.transform(df.text)
        sp = self.span.transform(df.text)
        d = self.scaler.transform(dense_matrix(df, self.lang, own=False))
        return self._pack(c, w, sp, d)

    @staticmethod
    def _pack(c, w, sp, d):
        d = np.clip(d, -5, 5).astype(np.float32)
        return {"char": c, "word": w, "span": sp, "dense": d}


def select(parts, use, drop_dense=()):
    """use: 'char', 'word', 'span', 'dense' 중 쓸 것. drop_dense: 뺄 밀집 특징 이름."""
    mats = []
    for u in use:
        if u == "dense":
            keep = [i for i, n in enumerate(DENSE_NAMES) if n not in drop_dense]
            mats.append(sparse.csr_matrix(parts["dense"][:, keep]))
        else:
            mats.append(parts[u])
    return sparse.hstack(mats, format="csr", dtype=np.float32)
