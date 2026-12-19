# -*- coding: utf-8 -*-
"""순수 NumPy 다층 신경망(MLP) + 경량 1D CNN 앙상블 — 차트 창 기반 자동 가중치 학습 엔진.

설계 원칙
---------
* numpy만 쓴다. PyTorch·scikit-learn·pandas 없음.
* app.py·analyst.py의 cold start를 지키려고 numpy는 모듈 최상단이 아니라
  각 함수 안에서 import한다(backend.md 규칙).
* 학습 결과(가중치 W1..W3·b1..b3, 표준화 평균/표준편차, 학습 표본 수, 검증 적중률,
  피처 중요도, 학습 일시)를 analyst.db의 meta 테이블('mlp_model')에 JSON+base64로
  저장한다. analyst.db만 복사해도 백엔드가 그대로 추론할 수 있다.

구조
----
  (1) MLP — 오늘 기준 요약 지표 18개
    Input(18) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Output(10)
    출력 1~5: D+1 · D+3 · D+5 · D+10 · D+20 상승 확률(Sigmoid)
    출력 6~10: D+1 · D+3 · D+5 · D+10 · D+20 기대수익률 %(Linear, 학습 시 1/10로 스케일)
    손실 = 5구간 (BCE + 0.5*MSE) 평균 + L2 weight decay,  optimizer = Adam
    마지막에 검증 구간 로짓으로 구간별 Platt 보정(sigmoid(a·z+b))을 맞춰
    확률을 실제 상승 빈도에 가깝게 조정
  (2) 1D CNN — 최근 20거래일 봉의 '모양'(수익률·고저폭·몸통비율·거래량비·
      5일선 이격·20일 위치 6채널)을 통째로 보는 가벼운 합성곱망
    Input(20 x 6) -> Conv1D(k=3, 10ch) -> ReLU -> GlobalAvg+MaxPool -> Dense(16)
    -> Output(10, MLP와 같은 5확률 + 5기대수익률). 순수 NumPy(im2col) 구현이라
    512MB 서버에서도 학습 10~25초·추론 수 ms로 끝난다.
  (3) 앙상블 — 검증셋에서 CNN 단독 D+5 AUC가 안전선(0.515)을 넘고 앙상블 AUC가
      MLP 단독보다 실제로 좋을 때만 CNN 비중(0.20~0.35)을 싣는다. 기준 미달이면
      cnn_weight=0.0으로 떨어져 MLP 100%가 그대로 쓰이고, CNN 점수는 참고용으로만
      화면에 남는다(안전장치).

피처(16개, 전부 스케일 없는 수치로 표준화)
    5·20·60일 수익률 / 5·20·60·112·224일선 이격도 / 20일선 기울기 /
    RSI(14) / 볼린저 %B·밴드폭 백분위 / ATR% / 거래량비 5·20 /
    양봉·음봉 거래량 매집비 / VWAP 이격도
    + 제리 신호 2개 — 뉴스·재료 신호(당일 뉴스·공시·리포트의 호재/악재)와
      제리 판단 신호(뉴스·수급·모멘텀·과열을 정리한 -1~+1). 둘 다 이미 -1~+1로
      정규화되어 있어 표준편차 대신 고정 스케일 1을 쓴다(뉴스가 드문 날 0에 몰려도
      표준화가 폭주하지 않게).
    (5·20·60 이평 수렴도는 세 이격도의 범위로 결정되므로 별도 입력 없이
     이격도 3개에서 신경망이 결합해 학습한다)
"""

import base64
import json
import time

META_KEY = "mlp_model"
VERSION = 6
REPLAY_WEIGHT = 3.0     # 채점이 끝난 실전 추천(목표 달성·손절 이탈) 표본의 학습 가중치
# 3단계 목표(1차 단타 D+1 · 2차 스윙 D+5 · 3차 중장기 D+10) 달성 표본은 그 구간을 더 무겁게
# 학습한다 — 신경망이 실제로 맞힌 단계의 확률을 키우고, 못 닿은 단계는 실패 사례로 남긴다.
STAGE_BOOST = {"day": 1.30, "swing": 1.30, "long": 1.40}
STAGE_MID = 1.10        # 단계 사이(D+3)에 걸치는 보정

# (키, 화면 표기) — 순서가 곧 입력 차원 순서다. 학습·추론이 같은 순서를 쓴다.
FEATURES = (
    ("ret5", "5일 수익률"),
    ("ret20", "20일 수익률"),
    ("ret60", "60일 수익률"),
    ("dev5", "5일선 이격도"),
    ("dev20", "20일선 이격도"),
    ("dev60", "60일선 이격도"),
    ("dev112", "112일선 이격도"),
    ("dev224", "224일선 이격도"),
    ("slope20", "20일선 기울기"),
    ("rsi", "RSI(14)"),
    ("bb_pctb", "볼린저 %B"),
    ("bb_bw", "밴드폭 백분위"),
    ("atr", "ATR% 변동성"),
    ("volr", "거래량비 5/20"),
    ("accum", "양봉/음봉 매집비"),
    ("vwap", "VWAP 이격도"),
    ("news_sig", "뉴스·재료 신호"),
    ("jerry_sig", "제리 판단 신호"),
)
FEATURE_KEYS = tuple(k for k, _ in FEATURES)
FEATURE_LABELS = dict(FEATURES)
N_IN = len(FEATURE_KEYS)
# 이미 -1~+1로 정규화된 제리 신호는 경험적 표준편차 대신 고정 스케일을 쓴다(0 근처에 몰려도 안전)
FIXED_SCALE = {"news_sig": 1.0, "jerry_sig": 1.0}

# 예측 구간(거래일). API·화면의 prob_d1/prob_d3/prob_d5/prob_d10/prob_d20, ret_d1~ret_d20 순서와 같다.
HORIZONS = (1, 3, 5, 10, 20)
N_H = len(HORIZONS)
ARCH = (N_IN, 32, 16, 2 * N_H)    # 상승 로짓 5개 + 기대수익률 5개(D+1·D+3·D+5·D+10·D+20)
WARMUP = 224          # 224일선까지 필요 → 224번째 봉부터 피처가 완성된다
LABEL_MAX = HORIZONS[-1]   # 가장 긴 라벨(D+20)이 있는 구간만 학습 표본으로 쓴다
RET_SCALE = 10.0      # 기대수익률 %를 1/10로 스케일해 회귀 안정화
VAL_RATIO = 0.2       # 시계열 기준 최근 20%를 검증셋으로
EPOCHS = 60
BATCH = 512
LR = 2e-3
WD = 1e-2             # L2 weight decay(검증 손실 기준으로 고른 값)
W_RET = 0.5           # 회귀 손실 가중
SEED = 42

# --------------------------------------------- 1D CNN(차트 모양) 설정
WIN = 20              # 입력 시퀀스 길이(거래일 봉)
SEQ_CH = 6            # 채널: 일간수익률·고저폭·몸통비율·거래량로그비·5일선이격·20일 위치
SEQ_NAMES = ("ret1", "range", "body", "volr", "dev5", "pos20")
SEQ_LABELS = {"ret1": "일간 수익률", "range": "고저 변동폭", "body": "캔들 몸통",
              "volr": "거래량 비율", "dev5": "5일선 이격", "pos20": "20일 위치"}
CNN_F = 10            # Conv1D 필터 수
CNN_K = 3             # 커널 크기
CNN_D = 16            # Dense 은닉 유닛
CNN_EPOCHS = 30
CNN_BATCH = 256
CNN_LR = 2e-3
CNN_WD = 2e-3         # L2(과적합 방지)
CNN_DROP = 0.20       # 드롭아웃(과적합 방지)
CNN_CLIP = 4.0        # 표준화 시퀀스 값 상한
CNN_MIN_AUC = 0.515   # 안전장치: 검증 D+5 AUC가 이보다 낮으면 CNN 비중 0
CNN_WEIGHTS = (0.20, 0.25, 0.30, 0.35)   # 앙상블에서 시도할 CNN 비중
CNN_MIN_GAIN = 0.001  # 앙상블 AUC가 MLP 단독보다 이만큼은 좋아야 실제 반영


def _np():
    import numpy as np
    return np


# --------------------------------------------------------------- 수치 시리즈
def _sma(x, w):
    np = _np()
    n = len(x)
    out = np.full(n, np.nan)
    if n >= w:
        cs = np.cumsum(np.insert(x, 0, 0.0))
        out[w - 1:] = (cs[w:] - cs[:-w]) / float(w)
    return out


def _rolling_std(x, w):
    np = _np()
    n = len(x)
    out = np.full(n, np.nan)
    if n >= w:
        cs = np.cumsum(np.insert(x, 0, 0.0))
        cs2 = np.cumsum(np.insert(x * x, 0, 0.0))
        m = (cs[w:] - cs[:-w]) / float(w)
        m2 = (cs2[w:] - cs2[:-w]) / float(w)
        out[w - 1:] = np.sqrt(np.maximum(m2 - m * m, 0.0))
    return out


def _shift_ret(x, k):
    """k일 수익률(%)."""
    np = _np()
    n = len(x)
    out = np.full(n, np.nan)
    if n > k:
        out[k:] = (x[k:] / np.maximum(np.abs(x[:-k]), 1e-9) - 1.0)
    return out


def _rsi_series(c, n=14):
    """Wilder RSI 시리즈(0~100)."""
    np = _np()
    m = len(c)
    out = np.full(m, np.nan)
    if m <= n:
        return out
    d = np.diff(c)
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    au = float(up[:n].mean())
    ad = float(dn[:n].mean())
    out[n] = 100.0 - 100.0 / (1.0 + au / (ad + 1e-9))
    for i in range(n + 1, m):
        au = (au * (n - 1) + up[i - 1]) / n
        ad = (ad * (n - 1) + dn[i - 1]) / n
        out[i] = 100.0 - 100.0 / (1.0 + au / (ad + 1e-9))
    return out


def _atr_series(h, l, c, n=14):
    """Wilder ATR 시리즈(가격 단위)."""
    np = _np()
    m = len(c)
    out = np.full(m, np.nan)
    if m <= n:
        return out
    prev = c[:-1]
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - prev), np.abs(l[1:] - prev)))
    a = float(tr[:n].mean())
    out[n] = a
    for i in range(n + 1, m):
        a = (a * (n - 1) + tr[i - 1]) / n
        out[i] = a
    return out


def _pct_rank(x, look):
    """각 값이 직전 look개 구간에서 갖는 백분위(0~100)."""
    np = _np()
    n = len(x)
    out = np.full(n, np.nan)
    start = look - 1
    for i in range(start, n):
        win = x[i - look + 1:i + 1]
        if not np.isfinite(win).all():
            continue
        out[i] = float((win <= x[i]).sum()) / float(look) * 100.0
    return out


def _roll_minmax(x, w):
    """각 값이 직전 w개(초반은 있는 만큼) 구간에서 갖는 최소·최대."""
    np = _np()
    n = len(x)
    lo = np.empty(n)
    hi = np.empty(n)
    for i in range(n):
        win = x[max(0, i - w + 1):i + 1]
        lo[i] = win.min()
        hi[i] = win.max()
    return lo, hi


# ------------------------------------------------------- 제리·재료 신호 피처
def _date_key(v):
    """날짜 문자열 앞 10자(YYYY-MM-DD). 봉·뉴스의 형식이 달라도 같은 날로 묶는다."""
    return str(v or "")[:10]


def _word_lists():
    """뉴스 호재/악재 키워드는 analyst와 같은 사전을 쓴다(화면 점수와 같은 기준)."""
    try:
        import analyst as _an
        return tuple(_an.POS_WORDS), tuple(_an.NEG_WORDS)
    except Exception:                                       # noqa: BLE001
        return (), ()


def news_signal_series(bars, news=None, disclosures=None, research=None):
    """봉 날짜별 뉴스·공시·리포트 호재/악재 신호(-1~+1).

    각 봉 날짜에 나온 제목만 세고, 그날 이후 자료가 그날 피처에 섞이지 않게 한다.
    하루짜리 스파이크를 줄이려고 직전 2봉까지 1 · 0.6 · 0.35로 이어 받는다.
    """
    np = _np()
    n = len(bars)
    out = np.zeros(n)
    if not n:
        return out
    pos, neg = _word_lists()
    if not pos and not neg:
        return out
    tally = {}                    # 날짜 → [호재 수, 악재 수]

    def _add(dt, title, bonus=0.0):
        k = _date_key(dt)
        if not k:
            return
        t = title or ""
        p = 1.0 if any(w in t for w in pos) else 0.0
        q = 1.0 if any(w in t for w in neg) else 0.0
        a = tally.setdefault(k, [0.0, 0.0])
        a[0] += p + bonus
        a[1] += q

    for it in news or []:
        _add(it.get("dt") or it.get("date"), it.get("title"))
    for it in disclosures or []:
        _add(it.get("dt") or it.get("date"), it.get("title"))
    for it in research or []:
        _add(it.get("dt") or it.get("date"), it.get("title"), bonus=0.3)

    raw = np.zeros(n)
    for i, b in enumerate(bars):
        a = tally.get(_date_key(b.get("d") or b.get("date")))
        if a:
            raw[i] = (a[0] - a[1]) / (a[0] + a[1] + 1.5)
    for i in range(n):
        v = raw[i]
        if i >= 1:
            v += 0.6 * raw[i - 1]
        if i >= 2:
            v += 0.35 * raw[i - 2]
        out[i] = max(-1.0, min(1.0, v))
    return out


def jerry_signal_series(bars, jerry_map=None, jerry_signal=None):
    """봉 날짜별 제리 판단 신호(-1~+1). 마지막 봉은 오늘의 제리 신호로 덮어쓸 수 있다."""
    np = _np()
    n = len(bars)
    out = np.zeros(n)
    if not n:
        return out
    jm = jerry_map or {}
    for i, b in enumerate(bars):
        v = jm.get(_date_key(b.get("d") or b.get("date")))
        if v is not None:
            out[i] = max(-1.0, min(1.0, float(v)))
    if jerry_signal is not None:
        out[n - 1] = max(-1.0, min(1.0, float(jerry_signal)))
    return out


# ------------------------------------------------------------- 피처 행렬 추출
def feature_matrix(bars, news=None, disclosures=None, research=None,
                   jerry_map=None, jerry_signal=None):
    """일봉 리스트 → (유효 인덱스 배열, 피처 행렬). 학습·추론 공용.

    news·disclosures·research는 그 종목의 자료 전체(날짜별로 알아서 맞춘다),
    jerry_map은 {날짜: -1~+1}, jerry_signal은 마지막 봉에 넣을 오늘의 제리 신호.
    """
    np = _np()
    n = len(bars)
    if n < WARMUP + 3:
        return None, None
    o = np.array([float(b.get("o") or 0) for b in bars], dtype=float)
    h = np.array([float(b.get("h") or 0) for b in bars], dtype=float)
    l = np.array([float(b.get("l") or 0) for b in bars], dtype=float)
    c = np.array([float(b.get("c") or 0) for b in bars], dtype=float)
    v = np.array([float(b.get("v") or 0) for b in bars], dtype=float)
    eps = 1e-9

    with np.errstate(divide="ignore", invalid="ignore"):
        sma = {w: _sma(c, w) for w in (5, 20, 60, 112, 224)}
        rets = {w: _shift_ret(c, w) * 100.0 for w in (5, 20, 60)}
        devs = {w: (c / np.maximum(sma[w], eps) - 1.0) * 100.0 for w in sma}
        slope20 = np.full(n, np.nan)
        slope20[5:] = (sma[20][5:] / np.maximum(sma[20][:-5], eps) - 1.0) * 100.0
        rsi = _rsi_series(c, 14)
        mid = sma[20]
        sd = _rolling_std(c, 20)
        upper = mid + 2.0 * sd
        lower = mid - 2.0 * sd
        pctb = (c - lower) / np.maximum(upper - lower, eps)
        bw = (upper - lower) / np.maximum(mid, eps) * 100.0
        bwr = _pct_rank(bw, 120)
        atr = _atr_series(h, l, c, 14) / np.maximum(c, eps) * 100.0
        volr = _sma(v, 5) / np.maximum(_sma(v, 20), eps)
        up_vol = np.where(c > o, v, 0.0)
        dn_vol = np.where(c < o, v, 0.0)
        accum = (_sma(up_vol, 20) + 1.0) / (_sma(dn_vol, 20) + 1.0)
        typ = (h + l + c) / 3.0
        vwap = _sma(typ * v, 20) / np.maximum(_sma(v, 20), eps)
        vdev = (c / np.maximum(vwap, eps) - 1.0) * 100.0

    def clip(a, lo, hi):
        return np.clip(a, lo, hi)

    cols = [
        clip(rets[5], -60.0, 60.0),
        clip(rets[20], -80.0, 80.0),
        clip(rets[60], -90.0, 90.0),
        clip(devs[5], -60.0, 120.0),
        clip(devs[20], -70.0, 150.0),
        clip(devs[60], -75.0, 200.0),
        clip(devs[112], -80.0, 250.0),
        clip(devs[224], -85.0, 300.0),
        clip(slope20, -25.0, 25.0),
        clip(rsi, 0.0, 100.0),
        clip(pctb, -1.0, 3.0),
        clip(bwr, 0.0, 100.0),
        clip(atr, 0.0, 30.0),
        clip(volr, 0.05, 20.0),
        clip(accum, 0.02, 30.0),
        clip(vdev, -60.0, 120.0),
        np.clip(news_signal_series(bars, news, disclosures, research), -1.0, 1.0),
        np.clip(jerry_signal_series(bars, jerry_map, jerry_signal), -1.0, 1.0),
    ]
    X = np.column_stack(cols)
    idx = np.arange(n)
    ok = (idx >= WARMUP - 1) & (c > 0) & np.isfinite(X).all(axis=1)
    return idx[ok], X[ok]


def feature_vector(bars, news=None, disclosures=None, research=None,
                   jerry_map=None, jerry_signal=None):
    """마지막 봉 시점의 피처 1행(추론용). 없으면 None."""
    if not bars:
        return None
    idx, X = feature_matrix(bars, news=news, disclosures=disclosures, research=research,
                            jerry_map=jerry_map, jerry_signal=jerry_signal)
    if X is None or not len(idx):
        return None
    if idx[-1] != len(bars) - 1:
        return None
    return X[-1]


# ------------------------------------------------------------- 시퀀스 행렬(CNN)
def sequence_matrix(bars):
    """일봉 → (n, WIN, SEQ_CH) 시퀀스 행렬 + 유효 마스크. 학습·추론 공용.

    i행은 i번째 봉까지의 최근 WIN거래일 흐름이며, 앞쪽이 모자란 행은 0으로 패딩하고
    마스크를 False로 둔다. 채널은 모두 '무차원'으로 줄여 종목·시장이 달라도 같은 척도다.
      ret1  일간 수익률 %(/4, ±12%에서 자름)   — 오늘 얼마나 움직였나
      range (고가−저가)/종가 %(/5)           — 하루 변동폭
      body  (종가−시가)/(고가−저가)          — 양봉·음봉의 세기(-1~+1)
      volr  log((거래량+1)/(20일 평균+1))     — 거래량이 터졌나·마르렀나
      dev5  (종가/5일선−1)%(/5)            — 짧은 이평에서 얼마나 떨어졌나
      pos20 (종가−20일 최저)/(20일 최고−최저)*2−1 — 20일 박스 안 어디(-1~+1)
    """
    np = _np()
    n = len(bars)
    if n < 1:
        return None, None
    o = np.array([float(b.get("o") or 0) for b in bars], dtype=float)
    h = np.array([float(b.get("h") or 0) for b in bars], dtype=float)
    l = np.array([float(b.get("l") or 0) for b in bars], dtype=float)
    c = np.array([float(b.get("c") or 0) for b in bars], dtype=float)
    v = np.array([float(b.get("v") or 0) for b in bars], dtype=float)
    eps = 1e-9
    prev = np.concatenate([c[:1], c[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1 = np.clip((c / np.maximum(np.abs(prev), eps) - 1.0) * 100.0, -12.0, 12.0) / 4.0
        rng = np.clip((h - l) / np.maximum(c, eps) * 100.0, 0.0, 20.0) / 5.0
        body = np.clip((c - o) / np.maximum(h - l, eps), -1.0, 1.0)
        v20 = _sma(v, 20)
        volr = np.log((v + 1.0) / np.maximum(np.where(np.isfinite(v20), v20, v) + 1.0, 1.0))
        volr = np.clip(np.where(np.isfinite(volr), volr, 0.0), -1.5, 1.5)
        ma5 = _sma(c, 5)
        dev5 = np.where(np.isfinite(ma5),
                        np.clip((c / np.maximum(ma5, eps) - 1.0) * 100.0, -15.0, 15.0) / 5.0, 0.0)
        lo20, hi20 = _roll_minmax(l, 20)
        hi_l, _ = _roll_minmax(h, 20)
        hi20 = np.maximum(hi20, hi_l)
        pos20 = np.where(hi20 - lo20 > eps,
                         (c - lo20) / np.maximum(hi20 - lo20, eps) * 2.0 - 1.0, 0.0)
    M = np.column_stack([ret1, rng, body, volr, dev5, pos20]).astype("float32")
    M[~np.isfinite(M)] = 0.0
    out = np.zeros((n, WIN, SEQ_CH), dtype="float32")
    for i in range(n):
        s = i - WIN + 1
        if s >= 0:
            out[i] = M[s:i + 1]
        else:
            out[i, -s:] = M[:i + 1]
    ok = np.arange(n) >= WIN - 1
    return out, ok


# ------------------------------------------------------------------ 데이터셋
def _safe_rows(conn, sql, code):
    """테이블이 없는 구버전 DB에서도 학습이 멈추지 않게."""
    try:
        return conn.execute(sql, (code,)).fetchall()
    except Exception:                                       # noqa: BLE001
        return []


def _jerry_map(conn, code):
    """그 종목의 날짜별 제리 판단 신호(-1~+1).

    실전 추천 기록(recommendation_history)과 저장된 현재 분석(analysis)의 종합 점수를
    50 중심으로 옮긴다. 기록이 없는 날은 0(중립)으로 둔다.
    """
    out = {}
    for r in _safe_rows(conn, "SELECT rec_date, score FROM recommendation_history "
                              "WHERE code=? AND score IS NOT NULL", code):
        v = _jerry_val(r[1])
        if v is not None and r[0]:
            out[_date_key(r[0])] = v
    for r in _safe_rows(conn, "SELECT trade_date, score FROM analysis WHERE code=?", code):
        v = _jerry_val(r[1])
        if v is not None and r[0]:
            out[_date_key(r[0])] = v
    return out


def _jerry_val(score):
    try:
        return max(-1.0, min(1.0, (float(score) - 50.0) / 50.0))
    except (TypeError, ValueError):
        return None


def build_dataset(conn, log=None):
    """analyst.db 일봉 → (X, 상승 라벨 (n,4), 수익률 (n,4), 날짜, 종목코드, 종목 수, 시퀀스).

    라벨 열 순서는 HORIZONS(D+1·D+3·D+5·D+10·D+20)와 같다. D+20 라벨이 있는 구간만 쓴다.
    시퀀스(마지막)는 1D CNN 입력 — X와 같은 행 순서·같은 표본이라 두 모델을 같은
    훈련/검증 분할로 비교할 수 있다.
    """
    np = _np()
    cols = "date,open,high,low,close,volume"
    codes = [r[0] for r in conn.execute("SELECT code FROM stocks ORDER BY code").fetchall()]
    Xs, yups, yrets, dates, d_codes, seqs = [], [], [], [], [], []
    used = 0
    for code in codes:
        rows = conn.execute("SELECT %s FROM bars WHERE code=? ORDER BY date" % cols,
                            (code,)).fetchall()
        bars = [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
                for r in rows]
        if len(bars) < WARMUP + LABEL_MAX + 3:
            continue
        # 제리 판단·재료 신호 — 그 종목의 당시 뉴스·공시·리포트와 기록된 제리 점수
        news = [{"dt": r[0], "title": r[1]} for r in _safe_rows(
            conn, "SELECT dt,title FROM news WHERE code=?", code)]
        discs = [{"dt": r[0], "title": r[1]} for r in _safe_rows(
            conn, "SELECT dt,title FROM disclosures WHERE code=?", code)]
        research = [{"dt": r[0], "title": r[1]} for r in _safe_rows(
            conn, "SELECT dt,title FROM research WHERE code=?", code)]
        jm = _jerry_map(conn, code)
        idx, X = feature_matrix(bars, news=news, disclosures=discs, research=research,
                                jerry_map=jm)
        if X is None or not len(idx):
            continue
        c = np.array([float(b["c"]) for b in bars], dtype=float)
        keep = idx <= len(bars) - 1 - LABEL_MAX            # 가장 긴 라벨(D+20)이 있는 구간만
        idx, X = idx[keep], X[keep]
        if not len(idx):
            continue
        base = np.maximum(c[idx], 1e-9)
        up = np.column_stack([(c[idx + h] > c[idx]).astype(float) for h in HORIZONS])
        ret = np.column_stack([(c[idx + h] / base - 1.0) * 100.0 for h in HORIZONS])
        seq, sok = sequence_matrix(bars)
        if seq is None:
            continue
        seqs.append(seq[idx])
        Xs.append(X)
        yups.append(up)
        yrets.append(ret)
        dates.extend(bars[i]["d"] for i in idx)
        d_codes.extend([code] * len(idx))
        used += 1
    if not Xs:
        return None, None, None, None, None, 0, None
    X = np.vstack(Xs)
    y_up = np.concatenate(yups)
    y_ret = np.concatenate(yrets)
    seq = np.concatenate(seqs)
    return X, y_up, y_ret, dates, d_codes, used, seq


def stage_weight_map(conn):
    """채점이 끝난 추천의 (종목, 추천일) → 구간별(D+1·D+3·D+5·D+10) 학습 가중치.

    성공·실패 모두 3배로 키우고, 3단계 목표를 실제로 달성한 구간은
    STAGE_BOOST만큼 더 무겁게 학습한다(1차 단타→D+1, 2차 스윙→D+5, 3차 중장기→D+10).
    전 종목 복기(universe)는 성공·실패만 같은 비중으로 쓰고, 만료는 싣지 않는다.
    반환: ({(code, rec_date): [w_d1, w_d3, w_d5, w_d10]}, 단계별 표본 수)
    """
    base = [REPLAY_WEIGHT] * N_H
    try:
        rows = conn.execute(
            "SELECT code, rec_date, status, hit_day, hit_swing, hit_long, "
            "mlp_prob, COALESCE(cause_tags, '') "
            "FROM recommendation_history WHERE status IN ('hit_target','hit_stop') "
            "OR (status='expired' AND source<>'universe')").fetchall()
    except Exception:                                       # noqa: BLE001 (구버전 DB)
        try:
            rows = [
                (*r, None, "") for r in conn.execute(
                    "SELECT code, rec_date, status, hit_day, hit_swing, hit_long "
                    "FROM recommendation_history WHERE status IN ('hit_target','hit_stop') "
                    "OR (status='expired' AND source<>'universe')").fetchall()
            ]
        except Exception:                                   # noqa: BLE001
            return {}, {}
    out, st = {}, {"n": 0, "day": 0, "swing": 0, "long": 0, "stop": 0, "hard_neg": 0}
    for code, rd, status, hd, hs, hl, mlp_prob, cause_tags in rows:
        if not code or not rd:
            continue
        hd, hs, hl = int(hd or 0), int(hs or 0), int(hl or 0)
        w = list(base)
        if hd:
            w[0] *= STAGE_BOOST["day"]
            w[1] *= STAGE_MID
        if hs:
            w[1] *= STAGE_MID
            w[2] *= STAGE_BOOST["swing"]
        if hl:
            w[3] *= STAGE_BOOST["long"]
        if status == "hit_stop":
            # 고확률 오답(신경망이 55%+ 상승을 봤는데 손절)은 1.6배 집중 재학습
            if mlp_prob is not None and float(mlp_prob) >= 55.0:
                w = [x * 1.6 for x in w]
                st["hard_neg"] += 1
            # 지수 급락 등 시장 역풍 동반 손절은 개별 종목 패턴 과적합을 막기 위해 0.6배 완화
            elif cause_tags and "시장 역풍" in cause_tags:
                w = [x * 0.6 for x in w]
        out[(code, rd)] = w
        st["n"] += 1
        st["day"] += hd
        st["swing"] += hs
        st["long"] += hl
        if status == "hit_stop":
            st["stop"] += 1
    return out, st


# ------------------------------------------------------------------ 신경망
def _init_params(np, rng):
    n1, n2, n3, n4 = ARCH
    return {
        "W1": rng.normal(0.0, (2.0 / n1) ** 0.5, (n1, n2)),
        "b1": np.zeros(n2),
        "W2": rng.normal(0.0, (2.0 / n2) ** 0.5, (n2, n3)),
        "b2": np.zeros(n3),
        "W3": rng.normal(0.0, 0.05, (n3, n4)),
        "b3": np.zeros(n4),
    }


def _forward(P, X):
    np = _np()
    z1 = X @ P["W1"] + P["b1"]
    a1 = np.maximum(z1, 0.0)
    z2 = a1 @ P["W2"] + P["b2"]
    a2 = np.maximum(z2, 0.0)
    z3 = a2 @ P["W3"] + P["b3"]
    return z1, a1, z2, a2, z3


def _sigmoid(x):
    np = _np()
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _losses(P, X, y_up, y_ret, idx=None, w=None):
    """(총손실, BCE, MSE, 확률행렬, 기대수익률%). idx는 구간, w는 표본 가중치.

    y_up·y_ret은 (n, 4) — 손실은 4개 구간의 평균이라 구간이 늘어도 epoch 손실 척도가 같다.
    """
    np = _np()
    if idx is not None:
        X, y_up, y_ret = X[idx], y_up[idx], y_ret[idx]
        if w is not None:
            w = w[idx]
    _, _, _, _, z3 = _forward(P, X)
    p = _sigmoid(z3[:, :N_H])
    bce_i = -(y_up * np.log(p + 1e-9) + (1.0 - y_up) * np.log(1.0 - p + 1e-9))
    mse_i = (z3[:, N_H:] - y_ret / RET_SCALE) ** 2
    if w is None:
        bce = float(np.mean(bce_i))
        mse = float(np.mean(mse_i))
    else:
        w = np.asarray(w, dtype=float)
        if w.ndim == 1:                         # 표본 가중치(모든 구간에 같은 무게)
            ws = float(np.sum(w)) or 1.0
            bce = float(np.sum(bce_i * w[:, None]) / ws)
            mse = float(np.sum(mse_i * w[:, None]) / ws)
        else:                                   # 구간별 가중치(n, 4) — 구간마다 따로 정규화
            ws = w.sum(axis=0)
            ws[ws <= 0] = 1.0
            bce = float(np.mean(np.sum(bce_i * w, axis=0) / ws))
            mse = float(np.mean(np.sum(mse_i * w, axis=0) / ws))
    l2 = WD * (float(np.sum(P["W1"] ** 2)) + float(np.sum(P["W2"] ** 2))
               + float(np.sum(P["W3"] ** 2)))
    return bce + W_RET * mse + l2, bce, mse, p, z3[:, N_H:] * RET_SCALE


def _grads(P, X, y_up, y_ret, w=None):
    np = _np()
    n = len(X)
    if w is None:
        w = np.ones(n)
    w = np.asarray(w, dtype=float)
    if w.ndim == 1:                             # 표본 가중치 → 모든 구간에 같은 무게
        ws = float(np.sum(w)) or 1.0
        wc = np.repeat((w / ws)[:, None], N_H, axis=1)
    else:                                       # 구간별 가중치 — 구간마다 따로 정규화
        ws = w.sum(axis=0)
        ws[ws <= 0] = 1.0
        wc = w / ws[None, :]
    z1, a1, z2, a2, z3 = _forward(P, X)
    p = _sigmoid(z3[:, :N_H])
    dz3 = np.empty_like(z3)
    dz3[:, :N_H] = (p - y_up) * wc
    dz3[:, N_H:] = W_RET * 2.0 * (z3[:, N_H:] - y_ret / RET_SCALE) * wc
    G = {}
    G["W3"] = a2.T @ dz3 + 2.0 * WD * P["W3"]
    G["b3"] = dz3.sum(axis=0)
    dz2 = (dz3 @ P["W3"].T) * (z2 > 0)
    G["W2"] = a1.T @ dz2 + 2.0 * WD * P["W2"]
    G["b2"] = dz2.sum(axis=0)
    dz1 = (dz2 @ P["W2"].T) * (z1 > 0)
    G["W1"] = X.T @ dz1 + 2.0 * WD * P["W1"]
    G["b1"] = dz1.sum(axis=0)
    return G


def _auc(y, p):
    np = _np()
    y = np.asarray(y, dtype=float)
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1, dtype=float)
    # 동점 보정(단순 평균 순위)
    ps = np.asarray(p)[order]
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _logits(P, X):
    """출력 2개(z[:,0]=상승 로짓, z[:,1]=기대수익률/10)만 돌려준다."""
    _, _, _, _, z3 = _forward(P, X)
    return z3


def _fit_platt(z, y):
    """검증 구간 로짓에 Platt 스케일링(sigmoid(a*z+b))을 IRLS로 맞춘다.

    확률을 실제 상승 빈도에 가깝게 보정한다(단조 변환이라 AUC/순서는 그대로).
    """
    np = _np()
    X = np.column_stack([z, np.ones(len(z))])
    w = np.array([1.0, 0.0])
    for _ in range(25):
        q = _sigmoid(X @ w)
        W = np.maximum(q * (1.0 - q), 1e-6)
        grad = X.T @ (q - y)
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(2)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        w = w - step
        if float(np.abs(step).max()) < 1e-7:
            break
    a = float(np.clip(w[0], 0.2, 5.0))
    b = float(np.clip(w[1], -5.0, 5.0))
    return a, b


def _metrics(P, X, y_up, y_ret, calib=None):
    """구간별(D+1·D+3·D+5·D+10) 검증 지표. 축약 키 acc·auc·rmse는 D+5 기준(기존 화면 호환).

    calib은 구간별 Platt (a, b) 리스트. y_up·y_ret은 (n, 4).
    """
    np = _np()
    if not len(X):
        return {}
    z3 = _logits(P, X)
    n_out = z3.shape[1]
    cal = list(calib or [(1.0, 0.0)] * N_H)
    per = {}
    for k, h in enumerate(HORIZONS):
        if n_out < 2 * N_H:
            break
        a, b = cal[k] if k < len(cal) else (1.0, 0.0)
        p = _sigmoid(a * z3[:, k] + b)
        ret = z3[:, N_H + k] * RET_SCALE
        yk, rk = y_up[:, k], y_ret[:, k]
        per["d%d" % h] = {
            "acc": round(float(((p > 0.5) == (yk > 0.5)).mean()) * 100.0, 1),
            "auc": round(_auc(yk, z3[:, k]) or 0.0, 3),
            "rmse": round(float(np.sqrt(np.mean((ret - rk) ** 2))), 2),
            "base": round(float(yk.mean() * 100.0), 1),
            "pred_up": round(float((p > 0.5).mean() * 100.0), 1),
            "brier": round(float(np.mean((p - yk) ** 2)), 4),
            "n": int(len(X)),
        }
    if not per:
        return {}
    out = dict(per.get("d5") or list(per.values())[-1])
    out["h"] = per
    return out


# --------------------------------------------------------- 1D CNN(경량, 순수 NumPy)
def _cnn_init(np, rng):
    kc = CNN_K * SEQ_CH
    return {
        "K": rng.normal(0.0, (2.0 / kc) ** 0.5, (kc, CNN_F)),
        "kb": np.zeros(CNN_F),
        "D": rng.normal(0.0, (2.0 / (2 * CNN_F)) ** 0.5, (2 * CNN_F, CNN_D)),
        "db": np.zeros(CNN_D),
        "O": rng.normal(0.0, 0.05, (CNN_D, 2 * N_H)),
        "ob": np.zeros(2 * N_H),
    }


def _im2col(X):
    """(N, T, C) → (N, T-K+1, K*C) — stride 1, padding 없음."""
    np = _np()
    N, T, C = X.shape
    L = T - CNN_K + 1
    cols = np.empty((N, L, CNN_K * C), dtype=X.dtype)
    for t in range(CNN_K):
        cols[:, :, t * C:(t + 1) * C] = X[:, t:t + L, :]
    return cols


def _cnn_forward(P, X, drop=None):
    """합성곱 → ReLU → GlobalAvg/MaxPool → Dense → 출력 8개까지 한 번에.

    drop은 학습 때만 넘기는 드롭아웃 마스크(은닉 유닛). 추론 때는 None.
    """
    np = _np()
    N = X.shape[0]
    cols = _im2col(X)
    z = cols @ P["K"] + P["kb"]                 # (N, L, F)
    a = np.maximum(z, 0.0)
    avg = a.mean(axis=1)                        # (N, F)
    arg = a.argmax(axis=1)                      # (N, F)
    mx = np.take_along_axis(a, arg[:, None, :], axis=1)[:, 0, :]
    h = np.concatenate([avg, mx], axis=1)       # (N, 2F)
    zd = h @ P["D"] + P["db"]
    hd = np.maximum(zd, 0.0)
    if drop is not None:
        hd = hd * drop
    zo = hd @ P["O"] + P["ob"]
    return cols, z, a, arg, avg, h, zd, hd, zo


def _cnn_losses(P, X, y_up, y_ret, w=None, drop=None):
    np = _np()
    _, _, _, _, _, _, _, _, zo = _cnn_forward(P, X, drop)
    p = _sigmoid(zo[:, :N_H])
    bce_i = -(y_up * np.log(p + 1e-9) + (1.0 - y_up) * np.log(1.0 - p + 1e-9))
    mse_i = (zo[:, N_H:] - y_ret / RET_SCALE) ** 2
    if w is None:
        bce = float(np.mean(bce_i))
        mse = float(np.mean(mse_i))
    else:
        w = np.asarray(w, dtype=float)
        if w.ndim == 1:                         # 표본 가중치(모든 구간에 같은 무게)
            ws = float(np.sum(w)) or 1.0
            bce = float(np.sum(bce_i * w[:, None]) / ws)
            mse = float(np.sum(mse_i * w[:, None]) / ws)
        else:                                   # 구간별 가중치(n, 4) — 구간마다 따로 정규화
            ws = w.sum(axis=0)
            ws[ws <= 0] = 1.0
            bce = float(np.mean(np.sum(bce_i * w, axis=0) / ws))
            mse = float(np.mean(np.sum(mse_i * w, axis=0) / ws))
    l2 = CNN_WD * (float(np.sum(P["K"] ** 2)) + float(np.sum(P["D"] ** 2))
                   + float(np.sum(P["O"] ** 2)))
    return bce + W_RET * mse + l2


def _cnn_grads(P, X, y_up, y_ret, w=None, drop=None):
    np = _np()
    N = X.shape[0]
    if w is None:
        w = np.ones(N)
    ws = float(np.sum(w)) or 1.0
    cols, z, a, arg, avg, h, zd, hd, zo = _cnn_forward(P, X, drop)
    p = _sigmoid(zo[:, :N_H])
    wc = (w / ws)[:, None]
    dzo = np.empty_like(zo)
    dzo[:, :N_H] = (p - y_up) * wc
    dzo[:, N_H:] = W_RET * 2.0 * (zo[:, N_H:] - y_ret / RET_SCALE) * wc
    G = {}
    G["O"] = hd.T @ dzo + 2.0 * CNN_WD * P["O"]
    G["ob"] = dzo.sum(axis=0)
    dhd = (dzo @ P["O"].T) * (zd > 0)
    if drop is not None:
        dhd = dhd * drop
    G["D"] = h.T @ dhd + 2.0 * CNN_WD * P["D"]
    G["db"] = dhd.sum(axis=0)
    dh = dhd @ P["D"].T
    F = CNN_F
    L = z.shape[1]
    da = np.zeros_like(a)
    da += (dh[:, :F] / float(L))[:, None, :]                    # 평균 풀링
    np.put_along_axis(da, arg[:, None, :], dh[:, F:][:, None, :], axis=1)   # 최대 풀링
    dz = da * (z > 0)
    G["K"] = cols.reshape(-1, CNN_K * SEQ_CH).T @ dz.reshape(-1, F) + 2.0 * CNN_WD * P["K"]
    G["kb"] = dz.sum(axis=(0, 1))
    return G


def _cnn_train(np, Str, ytr, rtr, wtr, Sv, yv, rv, log=None, epochs=None):
    """1D CNN 학습 — L2·드롭아웃·조기 종료로 과적합을 막는다. (P, hist, epoch) 반환."""
    say = log or (lambda *a: None)
    epochs = int(epochs or CNN_EPOCHS)
    rng = np.random.default_rng(SEED + 1)
    P = _cnn_init(np, rng)
    M = {k: np.zeros_like(v) for k, v in P.items()}
    Vv = {k: np.zeros_like(v) for k, v in P.items()}
    best = {k: v.copy() for k, v in P.items()}
    best_val = float("inf")
    patience = 0
    hist = []
    step = 0
    ep_used = 0
    for ep in range(1, epochs + 1):
        ep_used = ep
        order = rng.permutation(len(Str))
        for s in range(0, len(Str), CNN_BATCH):
            ix = order[s:s + CNN_BATCH]
            drop = (rng.random((len(ix), CNN_D)) > CNN_DROP) / (1.0 - CNN_DROP)
            G = _cnn_grads(P, Str[ix], ytr[ix], rtr[ix], wtr[ix], drop=drop)
            step += 1
            for k in P:
                M[k] = 0.9 * M[k] + 0.1 * G[k]
                Vv[k] = 0.999 * Vv[k] + 0.001 * (G[k] * G[k])
                mh = M[k] / (1.0 - 0.9 ** step)
                vh = Vv[k] / (1.0 - 0.999 ** step)
                P[k] -= CNN_LR * mh / (np.sqrt(vh) + 1e-8)
        va_loss = _cnn_losses(P, Sv, yv, rv)
        hist.append(round(float(va_loss), 4))
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best = {k: v.copy() for k, v in P.items()}
            patience = 0
        else:
            patience += 1
        if ep % 6 == 0 or ep == epochs:
            say("    CNN epoch %02d/%d  val %.4f" % (ep, epochs, va_loss))
        if patience >= 6:
            say("    CNN 조기 종료 (epoch %d, val 손실 개선 정체)" % ep)
            break
    return best, hist, ep_used


def _cnn_logits(P, S):
    _, _, _, _, _, _, _, _, zo = _cnn_forward(P, S)
    return zo


def _cnn_metrics(P, S, y_up, y_ret, calib=None):
    """CNN 단독 구간별 검증 지표(MLP의 _metrics와 같은 키)."""
    np = _np()
    if S is None or not len(S):
        return {}
    zo = _cnn_logits(P, S)
    cal = list(calib or [(1.0, 0.0)] * N_H)
    per = {}
    for k, h in enumerate(HORIZONS):
        a, b = cal[k] if k < len(cal) else (1.0, 0.0)
        p = _sigmoid(a * zo[:, k] + b)
        ret = zo[:, N_H + k] * RET_SCALE
        yk, rk = y_up[:, k], y_ret[:, k]
        per["d%d" % h] = {
            "acc": round(float(((p > 0.5) == (yk > 0.5)).mean()) * 100.0, 1),
            "auc": round(_auc(yk, zo[:, k]) or 0.0, 3),
            "rmse": round(float(np.sqrt(np.mean((ret - rk) ** 2))), 2),
            "base": round(float(yk.mean() * 100.0), 1),
            "pred_up": round(float((p > 0.5).mean() * 100.0), 1),
            "n": int(len(S)),
        }
    if not per:
        return {}
    out = dict(per.get("d5") or list(per.values())[-1])
    out["h"] = per
    return out


def _blend_probs(p_mlp, p_cnn, w):
    """두 모델의 보정된 확률을 비중대로 섞는다(0~1)."""
    return (1.0 - w) * p_mlp + w * p_cnn


def _val_probs(calib, z, drop=0):
    """로짓 (n,4) → Platt 보정된 확률 행렬 (n,4)."""
    np = _np()
    cols = []
    for k in range(N_H):
        a, b = calib[k] if k < len(calib) else (1.0, 0.0)
        cols.append(_sigmoid(a * z[:, k] + b))
    return np.column_stack(cols)


def _train_cnn_block(np, Str, ytr, rtr, wtr, Sv, yv, rv, p_mlp_val=None,
                     y_val=None, base_h=None, say=None):
    """시퀀스로 CNN을 학습하고, 안전장치(AUC 게이트)를 거쳐 저장용 dict를 만든다.

    반환 dict에는 가중치(base64)·시퀀스 표준화·Platt 보정·검증 AUC와
    최종 반영 비중(weight)·활성 여부(active)가 들어간다. 표본이 모자라면 None.
    """
    say = say or (lambda *a: None)
    if Str is None or Sv is None or len(Str) < 400 or len(Sv) < 100:
        say("    CNN 학습 건너뜀: 시퀀스 표본 부족 (train %s / val %s)" %
            (0 if Str is None else len(Str), 0 if Sv is None else len(Sv)))
        return None
    t0 = time.time()
    # 채널별 표준화 — 훈련 구간 통계만 쓰고, 값은 ±CNN_CLIP으로 자른다
    flat = Str.reshape(-1, SEQ_CH)
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0)
    sd[sd < 1e-6] = 1.0
    Str = np.clip((Str - mu) / sd, -CNN_CLIP, CNN_CLIP)
    Sv = np.clip((Sv - mu) / sd, -CNN_CLIP, CNN_CLIP)

    P, hist, ep_used = _cnn_train(np, Str, ytr, rtr, wtr, Sv, yv, rv, log=say)
    z_val = _cnn_logits(P, Sv)
    ccalib = [_fit_platt(z_val[:, k], yv[:, k]) for k in range(N_H)]
    cn_m = _cnn_metrics(P, Sv, yv, rv, ccalib)
    ch = cn_m.get("h") or {}
    p_cnn_val = _val_probs(ccalib, z_val)

    # ---- 안전장치: MLP 단독 / CNN 단독 / 앙상블 검증 AUC를 같은 검증셋에서 비교
    z_mlp = None
    if p_mlp_val is None or y_val is None:
        return None
    auc_mlp, auc_cnn, auc_ens = {}, {}, {}
    for k, h in enumerate(HORIZONS):
        yk = y_val[:, k]
        auc_mlp[h] = _auc(yk, p_mlp_val[:, k]) or 0.0
        auc_cnn[h] = _auc(yk, p_cnn_val[:, k]) or 0.0
        auc_ens[h] = {w: (_auc(yk, _blend_probs(p_mlp_val[:, k], p_cnn_val[:, k], w)) or 0.0)
                      for w in CNN_WEIGHTS}
    # CNN 단독 D+5 AUC가 안전선을 넘고, 앙상블이 MLP 단독보다 실제로 나을 때만 싣는다
    weight, active = 0.0, False
    if auc_cnn.get(5, 0.0) >= CNN_MIN_AUC:
        e5 = auc_ens.get(5) or {}
        best_auc = max(e5.values()) if e5 else 0.0
        # 최고점과 사실상 같은(0.0005 이내) 앙상블 중 '가장 작은 비중'을 고른다 —
        # 아래 CNN에 힘을 덜 실어 주는 쪽이 안전하다
        cand = [w for w in CNN_WEIGHTS if e5.get(w, 0.0) >= best_auc - 0.0005]
        best_w = min(cand) if cand else max(CNN_WEIGHTS, key=lambda w: e5.get(w, 0.0))
        if e5.get(best_w, 0.0) > auc_mlp.get(5, 0.0) + CNN_MIN_GAIN:
            weight, active = float(best_w), True
    say("    CNN 검증: D+5 AUC %.3f (MLP %.3f · 앙상블 %s) → CNN 비중 %s" % (
        auc_cnn.get(5, 0.0), auc_mlp.get(5, 0.0),
        "/".join("%.3f@%.2f" % (auc_ens.get(5, {}).get(w, 0.0), w) for w in CNN_WEIGHTS),
        "%.2f" % weight if active else "0(안전장치 대기)"))
    base_d5 = ((base_h or {}).get("d5") or {}).get("base")
    return {
        "v": 1,
        "hours": list(HORIZONS),
        "win": WIN, "ch": SEQ_CH, "names": list(SEQ_NAMES),
        "labels": {k: SEQ_LABELS[k] for k in SEQ_NAMES},
        "filters": CNN_F, "kernel": CNN_K, "dense": CNN_D,
        "w": {k: _encode(P[k]) for k in ("K", "kb", "D", "db", "O", "ob")},
        "mu": [round(float(x), 6) for x in mu],
        "sd": [round(float(x), 6) for x in sd],
        "calib": [[round(a, 4), round(b, 4)] for a, b in ccalib],
        "val": {k: v for k, v in cn_m.items() if k != "h"},      # 축약 = D+5
        "val_h": ch,
        "auc_mlp": {"d%d" % h: round(float(auc_mlp[h]), 3) for h in HORIZONS},
        "auc_cnn": {"d%d" % h: round(float(auc_cnn[h]), 3) for h in HORIZONS},
        "auc_ens": {"d%d" % h: {str(w): round(float(auc_ens[h][w]), 3) for w in CNN_WEIGHTS}
                    for h in HORIZONS},
        "min_auc": CNN_MIN_AUC,
        "weight": round(float(weight), 2),
        "active": bool(active),
        "base": base_d5,
        "n": int(len(Str)), "n_val": int(len(Sv)),
        "epochs": int(ep_used),
        "loss": {"hist": hist},
        "secs": round(time.time() - t0, 1),
    }


# -------------------------------------------------------------------- 학습
def train_from_db(conn, epochs=EPOCHS, log=None):
    """DB 일봉 시계열로 MLP를 실제 역전파 학습하고 meta에 저장한다."""
    np = _np()
    say = log or (lambda *a: None)
    t0 = time.time()
    X, y_up, y_ret, dates, d_codes, n_codes, seq = build_dataset(conn, log=say)
    if X is None or len(X) < 500:
        say("    MLP 학습 건너뜀: 표본 부족")
        return None

    # 오답 복기 — 채점이 끝난 실전 추천 표본을 3배 가중하고,
    # 3단계 목표(1차 단타·2차 스윙·3차 중장기)를 맞힌 구간은 그 구간을 더 무겁게 학습한다
    wmap, stage_stats = stage_weight_map(conn)
    if wmap:
        wm = np.array([wmap.get((c, d), [1.0] * N_H)
                       for c, d in zip(d_codes, dates)], dtype=float)
        w = wm.max(axis=1)                      # CNN은 표본 단위 가중치만 쓴다
    else:
        wm = np.ones((len(X), N_H), dtype=float)
        w = np.ones(len(X), dtype=float)

    # 시계열 분할 — 과거 80% 학습 / 최근 20% 검증(날짜 경계로 잘라 미래 정보 누출 방지)
    uniq = sorted(set(dates))
    cut = uniq[max(1, int(len(uniq) * (1.0 - VAL_RATIO)))]
    is_tr = np.array([d < cut for d in dates])
    Xtr, ytr = X[is_tr], y_up[is_tr]
    rtr, wtr = y_ret[is_tr], w[is_tr]
    wmtr = wm[is_tr]                            # MLP는 구간별(n, 4) 가중치로 학습한다
    Xv, yv = X[~is_tr], y_up[~is_tr]
    rv = y_ret[~is_tr]
    n_replay = int((w > 1.0).sum())
    if len(Xtr) < 400 or len(Xv) < 100:
        say("    MLP 학습 건너뜀: 분할 표본 부족 (train %d / val %d)" % (len(Xtr), len(Xv)))
        return None

    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-6] = 1.0
    for i, k in enumerate(FEATURE_KEYS):
        if k in FIXED_SCALE:            # 제리 신호는 이미 -1~+1 → 고정 스케일
            mu[i], sd[i] = 0.0, FIXED_SCALE[k]
    Xtr = (Xtr - mu) / sd
    Xv = (Xv - mu) / sd

    rng = np.random.default_rng(SEED)
    P = _init_params(np, rng)
    M = {k: np.zeros_like(v) for k, v in P.items()}
    Vv = {k: np.zeros_like(v) for k, v in P.items()}
    best = {k: v.copy() for k, v in P.items()}
    best_val = float("inf")
    patience = 0
    hist = []
    loss0 = None
    step = 0
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), BATCH):
            ix = order[s:s + BATCH]
            G = _grads(P, Xtr[ix], ytr[ix], rtr[ix], wmtr[ix])
            step += 1
            for k in P:
                M[k] = 0.9 * M[k] + 0.1 * G[k]
                Vv[k] = 0.999 * Vv[k] + 0.001 * (G[k] * G[k])
                mh = M[k] / (1.0 - 0.9 ** step)
                vh = Vv[k] / (1.0 - 0.999 ** step)
                P[k] -= LR * mh / (np.sqrt(vh) + 1e-8)
        tr_loss = _losses(P, Xtr, ytr, rtr, w=wmtr)[0]
        va_loss = _losses(P, Xv, yv, rv)[0]      # 조기 종료는 가중 없는 검증 손실로
        if loss0 is None:
            loss0 = tr_loss
        hist.append((ep, round(float(tr_loss), 4), round(float(va_loss), 4)))
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best = {k: v.copy() for k, v in P.items()}
            patience = 0
        else:
            patience += 1
        if ep % 10 == 0 or ep == epochs:
            vm = _metrics(P, Xv, yv, rv)
            hh = vm.get("h") or {}
            say("    MLP epoch %02d/%d  train %.4f  val %.4f  AUC D+1 %s · D+3 %s · D+5 %s · D+10 %s · D+20 %s" % (
                ep, epochs, tr_loss, va_loss,
                hh.get("d1", {}).get("auc"), hh.get("d3", {}).get("auc"),
                hh.get("d5", {}).get("auc"), hh.get("d10", {}).get("auc"),
                hh.get("d20", {}).get("auc")))
        if patience >= 10:
            say("    MLP 조기 종료 (epoch %d, val 손실 개선 정체)" % ep)
            break

    P = best
    # 검증 구간 로짓으로 구간별 Platt 보정 → 확률을 실제 상승 빈도에 맞춘다
    z_val = _logits(P, Xv)
    calib = [_fit_platt(z_val[:, k], yv[:, k]) for k in range(N_H)]
    tr_m = _metrics(P, Xtr, ytr, rtr, calib)
    va_m = _metrics(P, Xv, yv, rv, calib)
    va_raw = _metrics(P, Xv, yv, rv)

    # ------------------------------------------------ 1D CNN(20일 차트 모양) 학습
    cnn_model = _train_cnn_block(np, seq[is_tr], ytr, rtr, wtr, seq[~is_tr], yv, rv,
                                 p_mlp_val=_val_probs(calib, z_val),
                                 y_val=yv, base_h=(va_m.get("h") or {}), say=say)
    end_loss = float(_losses(P, Xtr, ytr, rtr, w=wtr)[0])
    imp_raw = np.abs(P["W1"]).sum(axis=1)
    tot = float(imp_raw.sum()) or 1.0
    imp = sorted(
        ({"k": FEATURE_KEYS[i], "label": FEATURE_LABELS[FEATURE_KEYS[i]],
          "pct": round(float(imp_raw[i]) / tot * 100.0, 1)} for i in range(N_IN)),
        key=lambda d: -d["pct"])

    model = {
        "v": VERSION,
        "base_rate": (va_m.get("base") or 50.0),
        "arch": list(ARCH),
        "hours": list(HORIZONS),
        "features": list(FEATURE_KEYS),
        "labels": {k: FEATURE_LABELS[k] for k in FEATURE_KEYS},
        "w": {k: _encode(P[k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3")},
        "mu": [round(float(x), 6) for x in mu],
        "sd": [round(float(x), 6) for x in sd],
        "n": int(len(X)),
        "n_train": int(len(Xtr)),
        "n_val": int(len(Xv)),
        "codes": int(n_codes),
        "split": cut,
        "period": [min(dates), max(dates)],
        "val": {k: v for k, v in va_m.items() if k != "h"},   # 축약 키 = D+5(기존 호환)
        "val_h": va_m.get("h") or {},                        # 구간별 적중률·AUC·RMSE
        "val_raw": {"acc": va_raw.get("acc"), "auc": va_raw.get("auc"),
                    "pred_up": va_raw.get("pred_up")},
        "calib": [[round(a, 4), round(b, 4)] for a, b in calib],
        "train": {k: v for k, v in tr_m.items() if k != "h"},
        "ret_scale": RET_SCALE,
        "loss": {"start": round(float(loss0 if loss0 is not None else 0.0), 4),
                 "end": round(end_loss, 4),
                 "history": hist[::5][:24]},
        "importance": imp,
        # 오답 복기: 채점이 끝난 실전 추천 표본을 3배 가중으로 다시 학습하고,
        # 3단계 목표를 맞힌 구간(1차 D+1 · 2차 D+5 · 3차 D+10)은 그 구간을 더 무겁게 본다
        "rec": {"n": int(n_replay), "w": REPLAY_WEIGHT,
                "cases": len(wmap), "map": ["%s|%s" % k for k in sorted(wmap)][:60],
                "stages": stage_stats, "boost": dict(STAGE_BOOST)},
        "cnn": cnn_model,          # 1D CNN(차트 모양) + AUC 안전장치 결과
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "secs": round(time.time() - t0, 1),
    }
    conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)",
                 (META_KEY, json.dumps(model, ensure_ascii=False)))
    conn.commit()
    return model


# ------------------------------------------------------------- 저장/불러오기
def _encode(arr):
    np = _np()
    return base64.b64encode(np.asarray(arr, dtype="float32").tobytes()).decode("ascii")


def _decode(txt, shape):
    np = _np()
    raw = base64.b64decode(txt.encode("ascii"))
    return np.frombuffer(raw, dtype="float32").astype(float).reshape(shape)


def load_model(conn):
    """meta에서 모델을 읽어 numpy 배열까지 풀어 둔 dict로 돌려준다."""
    if conn is None:
        return None
    try:
        row = conn.execute("SELECT v FROM meta WHERE k=?", (META_KEY,)).fetchone()
    except Exception:                                       # noqa: BLE001
        return None
    if not row or not row[0]:
        return None
    try:
        m = json.loads(row[0])
        np = _np()
        n1, n2, n3, n4 = m.get("arch") or ARCH
        m["_P"] = {
            "W1": _decode(m["w"]["W1"], (n1, n2)), "b1": _decode(m["w"]["b1"], (n2,)),
            "W2": _decode(m["w"]["W2"], (n2, n3)), "b2": _decode(m["w"]["b2"], (n3,)),
            "W3": _decode(m["w"]["W3"], (n3, n4)), "b3": _decode(m["w"]["b3"], (n4,)),
        }
        m["_mu"] = np.array(m["mu"], dtype=float)
        m["_sd"] = np.array(m["sd"], dtype=float)
        c = m.get("cnn") or {}
        if c.get("w"):
            f = int(c.get("filters") or CNN_F)
            d = int(c.get("dense") or CNN_D)
            kc = int(c.get("kernel") or CNN_K) * int(c.get("ch") or SEQ_CH)
            # 출력 폭은 저장된 가중치에서 직접 읽는다 — 구모델(4구간=8출력)도 안전하게 로드
            raw_o = base64.b64decode(c["w"]["O"].encode("ascii"))
            n_o = (len(raw_o) // 4 // d) if d else 2 * N_H
            if n_o < 2 or n_o % 2 != 0:
                n_o = 2 * N_H
            c["_P"] = {
                "K": _decode(c["w"]["K"], (kc, f)), "kb": _decode(c["w"]["kb"], (f,)),
                "D": _decode(c["w"]["D"], (2 * f, d)), "db": _decode(c["w"]["db"], (d,)),
                "O": _decode(c["w"]["O"], (d, n_o)),
                "ob": _decode(c["w"]["ob"], (n_o,)),
            }
            c["_n_out"] = n_o
            c["_mu"] = np.array(c["mu"], dtype=float)
            c["_sd"] = np.array(c["sd"], dtype=float)
            m["cnn"] = c
        return m
    except Exception:                                       # noqa: BLE001
        return None


def model_json(conn):
    """저장된 모델의 원문(JSON 문자열). 없으면 None."""
    try:
        row = conn.execute("SELECT v FROM meta WHERE k=?", (META_KEY,)).fetchone()
    except Exception:                                       # noqa: BLE001
        return None
    return row[0] if row else None


# -------------------------------------------------------------------- 추론
def signal_text(prob_pct):
    if prob_pct >= 62:
        return "강한 상승"
    if prob_pct >= 54:
        return "상승 우위"
    if prob_pct <= 38:
        return "하락 우위"
    if prob_pct <= 46:
        return "약한 하락"
    return "중립"


def predict(model, feats):
    """표준화 → 순전파 → 구간별 확률·기대수익률.

    반환: prob_d1/prob_d3/prob_d5/prob_d10/prob_d20(%), ret_d1~ret_d20(%),
          prob_up5·exp_ret10(기존 호환 = D+5·D+10), signal, score, base.
    저장된 모델의 hours/arch를 기준으로 계산하므로 구모델(D+1~D+10 4구간)도 그대로 추론한다.
    score는 D+5 확률을 검증 구간 상승 빈도 기준으로 50 중심에 옮긴 0~100 의견 점수다.
    """
    np = _np()
    if model is None or feats is None:
        return None
    P = model.get("_P") or model.get("P")
    if not P:
        return None
    mu = model.get("_mu")
    sd = model.get("_sd")
    if mu is None:
        mu = np.array(model["mu"], dtype=float)
        sd = np.array(model["sd"], dtype=float)
    x = (np.asarray(feats, dtype=float) - mu) / np.where(np.abs(sd) < 1e-6, 1.0, sd)
    z3 = _logits(P, x.reshape(1, -1))
    rs = float(model.get("ret_scale") or RET_SCALE)
    base = float(model.get("base_rate") or 50.0)
    ca = model.get("calib") or []
    out = {"base": round(base, 1)}
    try:
        hours = [int(h) for h in (model.get("hours") or [])]
    except (TypeError, ValueError):
        hours = []
    n_out = int(z3.shape[1])
    if hours and len(hours) * 2 == n_out:
        n_h = n_out // 2
        for k, h in enumerate(hours):
            pair = ca[k] if (isinstance(ca, list) and len(ca) > k
                             and isinstance(ca[k], (list, tuple))) else (1.0, 0.0)
            p = float(_sigmoid(float(pair[0]) * z3[0, k] + float(pair[1])))
            out["prob_d%d" % h] = int(round(p * 100.0))
            out["ret_d%d" % h] = round(float(z3[0, n_h + k]) * rs, 2)
        p5 = float(out.get("prob_d5", 50)) / 100.0
    else:
        # 구버전(2출력) 모델 호환 — D+5 확률·D+10 기대수익률만 제공
        pair = ca if (isinstance(ca, (list, tuple)) and len(ca) == 2
                      and not isinstance(ca[0], (list, tuple))) else (1.0, 0.0)
        p = float(_sigmoid(float(pair[0]) * z3[0, 0] + float(pair[1])))
        out["prob_d5"] = int(round(p * 100.0))
        out["ret_d10"] = round(float(z3[0, 1]) * rs, 2)
        p5 = p
        hours = [5, 10]
    out["prob_up5"] = out.get("prob_d5")
    out["exp_ret10"] = out.get("ret_d10")
    score = int(round(max(0.0, min(100.0, 50.0 + (p5 * 100.0 - base)))))
    out["score"] = score
    out["signal"] = "신경망 " + signal_text(score)
    # 구간별 0~100 점수 — 그 구간 검증 상승 빈도를 50으로 둔 상대값(평균 종목 = 50)
    vh = model.get("val_h") or {}
    hb = {}
    for h in hours:
        b = (vh.get("d%d" % h) or {}).get("base")
        if b is not None:
            hb["d%d" % h] = round(float(b), 1)
    if hb:
        out["hb"] = hb
    for h in hours:
        pv = out.get("prob_d%d" % h)
        if pv is None:
            continue
        bh = hb.get("d%d" % h)
        bh = float(bh) if bh is not None else base
        out["score_d%d" % h] = int(round(max(0.0, min(100.0, 50.0 + (float(pv) - bh)))))
    return out


def cnn_predict(model, bars, base=None):
    """마지막 봉 기준 1D CNN 단독 추론 — 20일 차트 모양만 보고 낸 확률·기대수익률.

    봉이 WIN개 미만이거나(신규상장주 등) 저장된 CNN 가중치가 없으면 None.
    반환: prob_d1/d3/d5/d10/d20(%), ret_d1~d20(%), score(MLP와 같은 0~100 기준).
    저장된 CNN의 출력 폭(구모델 8출력 포함)을 읽어 구간을 맞춘다.
    """
    np = _np()
    c = (model or {}).get("cnn") or {}
    P = c.get("_P")
    if not P or not bars:
        return None
    win = int(c.get("win") or WIN)
    if len(bars) < win:
        return None
    seq, ok = sequence_matrix(bars)
    if seq is None or not len(seq) or not bool(ok[-1]):
        return None
    mu = c.get("_mu")
    sd = c.get("_sd")
    if mu is None:
        mu = np.array(c["mu"], dtype=float)
        sd = np.array(c["sd"], dtype=float)
    x = np.clip((seq[-1:].astype(float) - mu) / np.where(np.abs(sd) < 1e-6, 1.0, sd),
                -CNN_CLIP, CNN_CLIP)
    zo = _cnn_logits(P, x)[0]
    rs = float(model.get("ret_scale") or RET_SCALE)
    ca = c.get("calib") or []
    n_out = int(len(zo))
    n_h = n_out // 2
    try:
        hours = [int(h) for h in (c.get("hours") or model.get("hours") or [])]
    except (TypeError, ValueError):
        hours = []
    if len(hours) * 2 != n_out:
        hours = list(HORIZONS[:n_h])
    out = {}
    for k, h in enumerate(hours):
        pair = ca[k] if (len(ca) > k and isinstance(ca[k], (list, tuple))) else (1.0, 0.0)
        p = float(_sigmoid(float(pair[0]) * zo[k] + float(pair[1])))
        out["prob_d%d" % h] = int(round(p * 100.0))
        out["ret_d%d" % h] = round(float(zo[n_h + k]) * rs, 2)
    b0 = base if base is not None else c.get("base")
    try:
        b0 = float(b0)
    except (TypeError, ValueError):
        b0 = 50.0
    out["base"] = round(b0, 1)
    out["score"] = int(round(max(0.0, min(100.0, 50.0 + (out.get("prob_d5", 50.0) - b0)))))
    return out


def predict_for_bars(bars, model, jerry_signal=None, news=None, disclosures=None,
                     research=None, jerry_map=None):
    """마지막 봉 기준 예측 — MLP(오늘 요약 18지표) + 1D CNN(20일 차트 모양) 앙상블.

    오늘의 제리 판단 신호(jerry_signal)와 뉴스·재료를 MLP에 함께 넣고, CNN은
    최근 20봉 모양만 본다. 안전장치(AUC 게이트)가 켜져 있을 때만 CNN 비중을 싞어
    prob_d1/d3/d5/d10·ret_d1~d10을 섞고, 아니면 MLP 100%를 그대로 둔다.
    반환에는 두 모델을 나란히 보여 줄 mlp_only(MLP 단독)와 cnn(참고·상태)이 붙는다.
    """
    if not model:
        return None
    fv = feature_vector(bars, news=news, disclosures=disclosures, research=research,
                        jerry_map=jerry_map, jerry_signal=jerry_signal)
    if fv is None:
        return None
    out = predict(model, fv)
    if out is None:
        return None
    if jerry_signal is not None:
        out["jerry_sig"] = round(float(jerry_signal), 2)
    if news or disclosures or research:
        try:
            out["news_sig"] = round(float(news_signal_series(
                bars, news, disclosures, research)[-1]), 2)
        except Exception:                                   # noqa: BLE001
            pass
    try:
        hours = [int(h) for h in (model.get("hours") or HORIZONS)]
    except (TypeError, ValueError):
        hours = list(HORIZONS)
    # MLP 단독 값은 화면의 '두 모델 판단 비교' 칸에 그대로 남긴다(앙상블 전 원본)
    out["mlp_only"] = {"score": out.get("score"), "signal": out.get("signal"),
                       "auc": (model.get("val") or {}).get("auc")}
    for h in hours:
        out["mlp_only"]["prob_d%d" % h] = out.get("prob_d%d" % h)
    # ------------------------------------------- 1D CNN(20일 차트 모양) + 안전장치
    c = model.get("cnn") or {}
    meta = {"active": False, "weight": 0.0, "auc": None, "score": None, "hint": ""}
    for h in hours:
        meta["prob_d%d" % h] = None
    if c:
        base5 = (out.get("hb") or {}).get("d5")
        cn = cnn_predict(model, bars, base=base5)
        meta["auc"] = (c.get("val") or {}).get("auc")
        if cn is None:
            meta["hint"] = "봉 %d개 미만 — CNN은 건너뜁니다" % int(c.get("win") or WIN)
        else:
            for h in hours:
                meta["prob_d%d" % h] = cn.get("prob_d%d" % h)
            meta["score"] = cn.get("score")
            w = float(c.get("weight") or 0.0) if c.get("active") else 0.0
            if w > 0:
                meta["active"] = True
                meta["weight"] = round(w, 2)
                meta["hint"] = "20일 차트 모양 반영 · 비중 %d%%" % int(round(w * 100.0))
                for h in hours:
                    pm = out.get("prob_d%d" % h)
                    pc = cn.get("prob_d%d" % h)
                    if pm is None or pc is None:
                        continue
                    rm = out.get("ret_d%d" % h)
                    rc = cn.get("ret_d%d" % h)
                    if rm is not None and rc is not None:
                        out["ret_d%d" % h] = round((1.0 - w) * float(rm) + w * float(rc), 2)
                    out["prob_d%d" % h] = int(round(
                        _blend_probs(float(pm) / 100.0, float(pc) / 100.0, w) * 100.0))
                hb = out.get("hb") or {}
                base5f = float(hb.get("d5") if hb.get("d5") is not None
                               else (out.get("base") or 50.0))
                p5 = float(out.get("prob_d5") or 0.0) / 100.0
                out["score"] = int(round(max(0.0, min(100.0, 50.0 + (p5 * 100.0 - base5f)))))
                out["signal"] = "신경망 " + signal_text(out["score"])
                for h in hours:
                    pv = out.get("prob_d%d" % h)
                    if pv is None:
                        continue
                    bh = hb.get("d%d" % h)
                    bh = float(bh if bh is not None else base5f)
                    out["score_d%d" % h] = int(round(
                        max(0.0, min(100.0, 50.0 + (float(pv) - bh)))))
                out["prob_up5"] = out.get("prob_d5")
                out["exp_ret10"] = out.get("ret_d10")
            else:
                mn = float(c.get("min_auc") or CNN_MIN_AUC)
                try:
                    au = float(meta["auc"])
                except (TypeError, ValueError):
                    au = 0.0
                if au >= mn + 1e-9:
                    meta["hint"] = "안전장치 대기 · 앙상블 개선 미달로 MLP 100%" 
                else:
                    meta["hint"] = "안전장치 대기 · CNN AUC %.3f < %.3f" % (au, mn)
    # 앙상블이 켜졌으면 '동전 던지기(0.52)' 판정도 앙상블 기준으로 다시 본다
    if meta.get("active"):
        ea = ((c.get("auc_ens") or {}).get("d5") or {}).get(str(c.get("weight")))
        if ea is not None:
            out["ens_auc"] = ea
            out["skill"] = bool(float(ea) >= 0.52)
    out["cnn"] = meta
    return out


def public_info(model, top=4):
    """화면·API용 모델 요약(가중치 제외)."""
    if not model:
        return None
    va = model.get("val") or {}
    tr = model.get("train") or {}
    imp = (model.get("importance") or [])[:top]
    loss = model.get("loss") or {}
    c = model.get("cnn") or {}
    cinfo = None
    if c:
        cinfo = {
            "v": c.get("v"), "active": bool(c.get("active")),
            "weight": c.get("weight"), "auc": (c.get("val") or {}).get("auc"),
            "min_auc": c.get("min_auc"), "win": c.get("win"), "ch": c.get("ch"),
            "names": c.get("names"), "labels": c.get("labels"),
            "val_h": c.get("val_h"), "auc_mlp": c.get("auc_mlp"),
            "auc_cnn": c.get("auc_cnn"), "auc_ens": c.get("auc_ens"),
            "n": c.get("n"), "n_val": c.get("n_val"),
            "epochs": c.get("epochs"), "secs": c.get("secs"),
        }
    return {
        "v": model.get("v"),
        "n": model.get("n"),
        "n_train": model.get("n_train"),
        "n_val": model.get("n_val"),
        "codes": model.get("codes"),
        "acc": va.get("acc"),
        "auc": va.get("auc"),
        "rmse": va.get("rmse"),
        "base": va.get("base"),
        "acc_train": tr.get("acc"),
        "hours": model.get("hours") or [],
        "val_h": model.get("val_h"),
        "split": model.get("split"),
        "period": model.get("period"),
        "trained_at": model.get("trained_at"),
        "loss_start": loss.get("start"),
        "loss_end": loss.get("end"),
        "calib": model.get("calib"),
        "rec": model.get("rec"),
        "acc_raw": (model.get("val_raw") or {}).get("acc"),
        "base_rate": model.get("base_rate"),
        "arch": model.get("arch"),
        "features": model.get("features"),
        "labels": model.get("labels"),
        "top": [{"label": x.get("label"), "pct": x.get("pct")} for x in imp],
        "importance": model.get("importance") or [],
        "cnn": cinfo,
    }
