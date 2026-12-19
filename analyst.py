# -*- coding: utf-8 -*-
"""AI 주식 애널리스트 - 분석 엔진.

build_db.py(배치 수집기)와 app.py(백엔드)가 함께 쓰는 순수 계산 모듈.
표준 라이브러리만 사용한다.

구성
  parse_fchart / sma / ema / macd        : 일봉 파싱·지표
  find_pivots / cluster_levels           : 스윙 고·저점(ZigZag), 지지·저항 군집
  elliott                                : 엘리엇 파동 추정 + 피보나치
  score_buffett / score_lynch / score_oneil : 대가 투자기법 스코어
  score_flow / score_news                : 수급·뉴스 모멘텀 스코어
  make_scenario                          : 매수/목표/손절 시나리오
  analyze_stock                          : 종합 리포트 조립
"""

import json
import math
import re
from datetime import date as _date

MA_WINDOWS = (5, 20, 60, 112, 224)

# 7단계 투자의견 표 (90~100 강력매수 / 80~89 매수 / 70~79 매수대기 /
# 50~69 중립 / 40~49 주의 / 20~39 매도 / 1~19 강력매도)
GRADE_TABLE = ((90, "강력매수"), (80, "매수"), (70, "매수대기"),
               (50, "중립"), (40, "주의"), (20, "매도"))


def grade_of(score):
    """점수를 7단계 투자의견 문구로 바꾼다 — 모든 화면·저장에 같은 표를 쓴다."""
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "강력매도"
    for cut, label in GRADE_TABLE:
        if s >= cut:
            return label
    return "강력매도"


def sync_stance(a):
    """report의 score와 scenario['stance']가 어긋나지 않게 7단계 표로 맞춘다."""
    if not isinstance(a, dict):
        return a
    sc = a.get("scenario")
    if isinstance(sc, dict):
        sc["stance"] = grade_of(a.get("score"))
    return a

_BAR_RE = re.compile(
    r'data="(\d{8})\|([^|"]+)\|([^|"]+)\|([^|"]+)\|([^|"]+)\|([^|"]+)"'
)


# --------------------------------------------------------------------- utils
def to_float(text, default=None):
    """'1,234', '-5.36%', '5.64배' 같은 문자열에서 숫자만 뽑는다."""
    if text is None:
        return default
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip().replace(",", "").replace(" ", "")
    if s in ("", "-", "N/A", "n/a", "None", "null"):
        return default
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return default
    try:
        return float(m.group(0))
    except ValueError:
        return default


def parse_amount(text):
    """'1,049조 4,070억' / '4조 1,901억' / '2,746,785' → 원 단위 float."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).replace(",", "").replace(" ", "").strip()
    if s in ("", "-", "N/A"):
        return None
    sign = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("+-")
    total = 0.0
    hit = False
    for unit, mult in (("조", 1e12), ("억", 1e8), ("만", 1e4)):
        m = re.search(r"(\d+(?:\.\d+)?)" + unit, s)
        if m:
            total += float(m.group(1)) * mult
            hit = True
    if not hit:
        m = re.search(r"\d+(?:\.\d+)?", s)
        return sign * float(m.group(0)) if m else None
    return sign * total


def tick_round(price, mode="nearest"):
    """한국 주식 호가 단위로 반올림.

    mode='up'/'down'은 하한·상한 보정용이다(예: 목표가는 현재가+5% 아래로
    내려가지 않게, 손절가는 기준가-3% 위로 올라가지 않게).
    """
    if price is None:
        return None
    p = float(price)
    if p < 2000:
        tick = 1
    elif p < 5000:
        tick = 5
    elif p < 20000:
        tick = 10
    elif p < 50000:
        tick = 50
    elif p < 200000:
        tick = 100
    elif p < 500000:
        tick = 500
    else:
        tick = 1000
    q = p / tick
    if mode == "up":
        q = math.ceil(q - 1e-9)
    elif mode == "down":
        q = math.floor(q + 1e-9)
    else:
        q = round(q)
    return int(q * tick)


def pct(a, b):
    if not b:
        return None
    return (a / b - 1.0) * 100.0


def clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, v))


def _has_jong(word):
    ch = word[-1] if word else ""
    if "\uac00" <= ch <= "\ud7a3":
        return (ord(ch) - 0xAC00) % 28 != 0
    return False


def josa(word, pair):
    """'삼성전자' + 은는 → '삼성전자는'."""
    return word + (pair[0] if _has_jong(word) else pair[1])


def rsi(closes, window=14):
    if len(closes) < window + 1:
        return None
    gains, losses = 0.0, 0.0
    for i in range(1, window + 1):
        d = closes[-i] - closes[-i - 1]
        if d > 0:
            gains += d
        else:
            losses -= d
    if losses == 0:
        return 100.0
    rs = (gains / window) / (losses / window)
    return 100.0 - 100.0 / (1 + rs)


# ------------------------------------------------------------------ 일봉/지표
def parse_fchart(raw):
    """fchart XML(EUC-KR) → [{d,o,h,l,c,v}] 오름차순."""
    if isinstance(raw, bytes):
        text = raw.decode("euc-kr", "replace")
    else:
        text = raw
    out = []
    for m in _BAR_RE.finditer(text):
        d = m.group(1)
        try:
            o, h, l, c, v = (float(m.group(2)), float(m.group(3)), float(m.group(4)),
                             float(m.group(5)), float(m.group(6)))
        except ValueError:
            continue
        out.append({"d": "%s-%s-%s" % (d[:4], d[4:6], d[6:8]),
                    "o": int(round(o)), "h": int(round(h)),
                    "l": int(round(l)), "c": int(round(c)), "v": int(v)})
    out.sort(key=lambda b: b["d"])
    dedup = []
    for b in out:
        if dedup and dedup[-1]["d"] == b["d"]:
            dedup[-1] = b
        else:
            dedup.append(b)
    return dedup


def sma(values, window):
    n = len(values)
    out = [None] * n
    total = 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            out[i] = total / window
    return out


def ema(values, window):
    k = 2.0 / (window + 1.0)
    out = []
    prev = None
    for v in values:
        prev = v if prev is None else v * k + prev * (1 - k)
        out.append(prev)
    return out


def macd(values):
    e12 = ema(values, 12)
    e26 = ema(values, 26)
    line = [a - b for a, b in zip(e12, e26)]
    sig = ema(line, 9)
    hist = [a - b for a, b in zip(line, sig)]
    return line, sig, hist


def atr_pct(bars, n=14):
    if len(bars) < 3:
        return 3.0
    trs = []
    for i in range(1, len(bars)):
        h, l, pc = bars[i]["h"], bars[i]["l"], bars[i - 1]["c"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    trs = trs[-n:]
    last = bars[-1]["c"] or 1
    return sum(trs) / len(trs) / last * 100.0


def ma_arrays(bars, windows=MA_WINDOWS):
    closes = [b["c"] for b in bars]
    return {str(w): [None if v is None else round(v, 1) for v in sma(closes, w)]
            for w in windows}


# ------------------------------------------------------- 멀티 타임프레임(MTF)
TF_MA = {
    "day": ((5, "5일"), (20, "20일"), (60, "60일"), (112, "112일"), (224, "224일")),
    "week": ((5, "5주"), (20, "20주"), (60, "60주"), (120, "120주")),
    "month": ((5, "5월"), (12, "12월"), (24, "24월"), (60, "60월")),
    "year": ((3, "3년"), (5, "5년"), (10, "10년")),
}
TF_LABEL = {"day": "일봉", "week": "주봉", "month": "월봉", "year": "년봉"}
TF_KEYS = ("day", "week", "month", "year")
TF_CORE = {"day": (5, 20, 60), "week": (5, 20, 60),
           "month": (5, 12, 24), "year": (3, 5, 10)}
TF_RANGE = {"day": 60, "week": 20, "month": 12, "year": 3}
TF_WEIGHT = {"year": 0.30, "month": 0.28, "week": 0.27, "day": 0.15}


def aggregate_monthly(bars):
    """일(또는 주)봉 → 월봉. 시가=첫 봉 시가, 종가=마지막 봉 종가, 거래량=합."""
    groups = []
    cur, key = None, None
    for b in bars or []:
        k = (b["d"] or "")[:7]
        if not k:
            continue
        if k != key:
            if cur:
                groups.append(cur)
            cur = {"d": k, "o": b["o"], "h": b["h"], "l": b["l"],
                   "c": b["c"], "v": b["v"]}
            key = k
        else:
            cur["h"] = max(cur["h"], b["h"])
            cur["l"] = min(cur["l"], b["l"])
            cur["c"] = b["c"]
            cur["v"] += b["v"]
    if cur:
        groups.append(cur)
    return groups


def aggregate_weekly(bars):
    """일봉 → 주봉(ISO 주 단위). 날짜는 그 주의 마지막 거래일."""
    groups, cur, key = [], None, None
    for b in bars or []:
        try:
            y, m, d = (int(x) for x in b["d"].split("-"))
            iso = _date(y, m, d).isocalendar()
            k = (iso[0], iso[1])
        except (ValueError, AttributeError, KeyError):
            continue
        if k != key:
            if cur:
                groups.append(cur)
            cur = {"d": b["d"], "o": b["o"], "h": b["h"], "l": b["l"],
                   "c": b["c"], "v": b["v"]}
            key = k
        else:
            cur["d"] = b["d"]
            cur["h"] = max(cur["h"], b["h"])
            cur["l"] = min(cur["l"], b["l"])
            cur["c"] = b["c"]
            cur["v"] += b["v"]
    if cur:
        groups.append(cur)
    return groups


def aggregate_yearly(month_bars):
    """월봉 → 년봉. 시가=첫 월 시가, 고가=최고, 저가=최저,
    종가=마지막 월 종가, 거래량=합. 날짜는 'YYYY'."""
    groups, cur, key = [], None, None
    for b in month_bars or []:
        k = (b["d"] or "")[:4]
        if not k:
            continue
        if k != key:
            if cur:
                groups.append(cur)
            cur = {"d": k, "o": b["o"], "h": b["h"], "l": b["l"],
                   "c": b["c"], "v": b["v"]}
            key = k
        else:
            cur["h"] = max(cur["h"], b["h"])
            cur["l"] = min(cur["l"], b["l"])
            cur["c"] = b["c"]
            cur["v"] += b["v"]
    if cur:
        groups.append(cur)
    return groups


def ma_arrays_for(bars, key):
    """타임프레임별 이동평균선 배열(차트용)."""
    closes = [b["c"] for b in bars or []]
    return {str(w): [None if v is None else round(v, 1) for v in sma(closes, w)]
            for w, _ in TF_MA.get(key, TF_MA["day"])}


def _slope(prev, cur):
    if not prev or prev <= 0 or cur is None:
        return None
    return (cur / prev - 1.0) * 100.0


def tf_state(bars, key):
    """한 타임프레임의 추세·이평선·지지저항·한 줄 요약을 판정한다."""
    bars = bars or []
    cfg = TF_MA[key]
    out = {"key": key, "label": TF_LABEL[key], "trend": "자료 부족",
           "score": 50, "ma": [], "core": "", "pos": "", "above": "",
           "support": None, "resistance": None, "breakout": False,
           "acc": False, "summary": "", "bars": len(bars),
           "change": None, "high": None, "low": None}
    if len(bars) < 3:
        out["summary"] = "%s 자료가 부족해 판정을 보류합니다." % TF_LABEL[key]
        return out

    closes = [b["c"] for b in bars]
    i = len(bars) - 1
    close = float(closes[i])
    smas = {w: sma(closes, w) for w, _ in cfg}

    def at(w, back=0):
        arr = smas.get(w)
        if not arr:
            return None
        j = i - back
        return arr[j] if 0 <= j < len(arr) else None

    sh, mid, lng = TF_CORE[key]
    s, m, l = at(sh), at(mid), at(lng)
    ma_rows = []
    for w, name in cfg:
        v = at(w)
        if v is None or v <= 0:
            continue
        ma_rows.append({"w": w, "name": name, "v": int(round(v)),
                        "pos": "위" if close >= v else "아래",
                        "gap": round((close / v - 1.0) * 100.0, 1)})
    out["ma"] = ma_rows
    above = [x["name"] for x in ma_rows if x["pos"] == "위"]
    out["above"] = "%d/%d" % (len(above), len(ma_rows)) if ma_rows else "-"

    # 추세 방향
    m_slope = _slope(at(mid, 2), m)
    s_slope = _slope(at(sh, 2), s)
    bull = bool(s and m and l and s > m > l)
    bear = bool(s and m and l and s < m < l)
    cross_up = cross_dn = False
    for k in range(1, 4):
        a1, b1 = at(sh, k), at(mid, k)
        a0, b0 = at(sh, k - 1), at(mid, k - 1)
        if None not in (a1, b1, a0, b0):
            if a1 <= b1 and a0 > b0:
                cross_up = True
            if a1 >= b1 and a0 < b0:
                cross_dn = True

    if bull and close > m and (m_slope or 0) > 0:
        trend = "상승"
    elif bear and close < m and (m_slope or 0) < 0:
        trend = "하락"
    elif cross_up and close > (m or close) * 0.995:
        trend = "전환"
    elif cross_dn and close < (m or close) * 1.005:
        trend = "전환"
    elif m and close > m and (s_slope or 0) > 0:
        trend = "상승"
    elif m and close < m and (s_slope or 0) < 0:
        trend = "하락"
    elif l and close > l and m and close < m:
        trend = "전환"
    elif l and close < l and m and close > m:
        trend = "전환"
    else:
        trend = "횡보"

    # 점수
    pts = 50.0
    if s:
        pts += 10 if close > s else -10
    if m:
        pts += 12 if close > m else -12
    if l:
        pts += 12 if close > l else -12
    if s and m:
        pts += 8 if s > m else -8
    if m and l:
        pts += 8 if m > l else -8
    if m_slope is not None:
        pts += 8 if m_slope > 0 else -8
    if s_slope is not None:
        pts += 4 if s_slope > 0 else -4

    # 지지·저항(직전 N봉 고저)과 돌파·매집
    win = TF_RANGE.get(key, 20)
    prior = bars[max(0, i - win):i] or bars[:-1]
    if prior:
        rh = max(b["h"] for b in prior)
        rl = min(b["l"] for b in prior)
        out["resistance"] = int(rh)
        out["support"] = int(rl)
        out["breakout"] = bool(close > rh * 1.001)
    vols = [b["v"] for b in bars]
    if len(vols) >= 8:
        rec = sum(vols[-5:]) / 5.0
        base = sum(vols[-20:-5]) / max(1, len(vols[-20:-5]))
        out["acc"] = bool(base and rec / base >= 1.15)

    # 이평선 배치 요약
    s_name = dict(cfg).get(sh, str(sh))
    m_name = dict(cfg).get(mid, str(mid))
    l_name = dict(cfg).get(lng, str(lng))
    if bull:
        core = "%s>%s>%s 정배열" % (s_name, m_name, l_name)
    elif bear:
        core = "%s<%s<%s 역배열" % (s_name, m_name, l_name)
    elif m:
        core = "%s %s · %s %s" % (m_name, "위" if close > m else "아래",
                                  l_name if l else "장기선",
                                  ("위" if (l and close > l) else "아래") if l else "-")
    else:
        core = "이평선 형성 전"
    out["core"] = core
    out["core_mid"] = mid
    out["core_long"] = lng
    out["pos"] = ("%s 위" % above[-1]) if above else "이평선 아래"
    out["trend"] = trend
    out["score"] = int(round(clamp(pts)))

    chg = None
    if len(closes) >= 2 and closes[-2]:
        chg = round((close / closes[-2] - 1.0) * 100.0, 1)
    out["change"] = chg
    out["high"] = int(max(b["h"] for b in bars[-TF_RANGE.get(key, 20) * 2:]))
    out["low"] = int(min(b["l"] for b in bars[-TF_RANGE.get(key, 20) * 2:]))
    out["close"] = int(round(close))

    extra = []
    if out["breakout"]:
        extra.append("직전 %d%s 고점 돌파" % (win, {"day": "일", "week": "주",
                                                    "month": "월", "year": "년"}[key]))
    if key in ("week", "month") and out["acc"]:
        extra.append("거래량 증가(매집 기미)")
    out["summary"] = "%s · %s 추세%s" % (
        core, trend, (" · " + ", ".join(extra)) if extra else "")
    return out


def _mtf_grade(tr, score=50):
    """4개 타임프레임 추세 조합 → 정합성 등급과 카드용 짧은 배지."""
    y, mo, w, d = tr["year"], tr["month"], tr["week"], tr["day"]
    up, dn, turn = "상승", "하락", "전환"
    n_up = sum(1 for x in (y, mo, w, d) if x == up)
    n_dn = sum(1 for x in (y, mo, w, d) if x == dn)
    if n_up == 4:
        return "4/4 상승 정배열", "일·주·월·년 일치"
    if n_dn == 4:
        return "4/4 하락 역배열", "전 구간 하락"
    long_up = y == up and mo == up
    long_dn = y == dn and mo == dn
    if long_up and w == dn and d == dn:
        return "장기 상승 · 주·일 눌림", "월·년↑ 주·일 눌림"
    if long_up and w == up:
        return "일·주·월 상승 · 일봉 조정", "월·주↑ 일 눌림"
    if long_up and d == up:
        return "장기 상승 · 주봉 조정", "월·년↑ 주 눌림"
    if long_up:
        return "장기 상승 · 단기 횡보", "월·년↑ 단기 혼조"
    if y == turn and mo == up and (w == up or d == up):
        return "월봉 상승 · 년봉 전환", "월↑ 년 전환"
    if y == up:
        if w == up or d == up:
            return "월봉 반등 · 년봉 상승", "월 반등·년↑"
        return "년봉만 상승 · 중단기 조정", "년↑ 단기 약세"
    if y != up and score >= 78 and (mo == up or w == up):
        return "상위봉 상승 · 단기 정렬", "상위봉↑ 정합 양호"
    if y != up and (mo in (turn, up) or w == turn) and score >= 55:
        return "바닥 전환 초입", "바닥 전환 초입"
    if long_dn and w == up and d == up:
        return "장기 하락 · 단기 반등", "장기↓ 단기 반등"
    if long_dn:
        return "장기 하락 우위", "장기 약세"
    if d == up and w != up:
        return "일봉만 반등 · 상위봉 약세", "일봉만 반등"
    if n_up >= 3:
        return "3/4 상승 우위", "3/4 상승"
    if score >= 70:
        return "상위봉 상승 · 단기 혼조", "상위봉↑ 단기 혼조"
    if score >= 52:
        return "혼조 (%d/4 상승)" % n_up, "혼조"
    return "혼조 · 약세 우위", "약세 우위"


def mtf_block(day_bars, week_bars=None, month_bars=None, year_bars=None):
    """일·주·월·년봉을 각각 판정하고 정합성 점수·등급을 낸다."""
    day_bars = day_bars or []
    if not week_bars:
        week_bars = aggregate_weekly(day_bars)
    if not month_bars:
        month_bars = aggregate_monthly(week_bars or day_bars)
    if not year_bars:
        year_bars = aggregate_yearly(month_bars)

    data = {"day": day_bars, "week": week_bars,
            "month": month_bars, "year": year_bars}
    frames = [tf_state(data[k], k) for k in TF_KEYS]
    tr = {f["key"]: f["trend"] for f in frames}

    score = sum(TF_WEIGHT[f["key"]] * f["score"] for f in frames)
    if tr["day"] == "상승" and tr["week"] == "상승" and tr["month"] == "상승" \
            and tr["year"] == "상승":
        score += 6
    if tr["day"] == "상승" and tr["month"] == "하락" and tr["year"] == "하락":
        score -= 10                      # 일봉만 반짝이는 종목
    if tr["year"] == "하락" and tr["month"] == "하락":
        score -= 4
    if tr["day"] == "하락" and tr["week"] == "하락" and tr["month"] == "하락" \
            and tr["year"] == "하락":
        score -= 6
    if tr["day"] == "하락" and tr["year"] == "상승" and tr["month"] == "상승":
        score -= 2                       # 장기 상승 속 단기 눌림(기회이나 정합성은 낮음)
    score = int(round(clamp(score)))
    grade, badge = _mtf_grade(tr, score)

    if score >= 78:
        tone = "큰 추세가 받쳐 주는 자리"
    elif score >= 62:
        tone = "상위 봉과 단기 흐름이 대체로 맞는 자리"
    elif score >= 45:
        tone = "타임프레임이 엇갈리는 자리"
    else:
        tone = "단기 흐름과 큰 추세가 어긋난 자리"

    return {"score": score, "grade": grade, "badge": badge, "tone": tone,
            "frames": frames,
            "weights": TF_WEIGHT,
            "up_count": sum(1 for x in tr.values() if x == "상승"),
            "summary": "%s — %s (정합성 %d점)" % (grade, tone, score)}


def mtf_summary_line(mtf):
    if not mtf:
        return ""
    parts = ["%s %s" % (f["label"], f["trend"]) for f in mtf.get("frames", [])]
    return "%s · %s" % (mtf.get("grade", ""), " / ".join(parts))


# ----------------------------------------------------------------- 스윙/지지저항
def find_pivots(bars, threshold_pct=None):
    """ZigZag 스윙 고·저점. 변동 임계값은 ATR 기반(4~12%)."""
    if len(bars) < 12:
        return []
    t = threshold_pct if threshold_pct else min(12.0, max(4.0, atr_pct(bars) * 2.2))
    head = min(20, len(bars))
    hi_i = max(range(head), key=lambda i: bars[i]["h"])
    lo_i = min(range(head), key=lambda i: bars[i]["l"])
    if hi_i == lo_i:
        return []
    direction = 1 if hi_i > lo_i else -1
    ext_i = lo_i if direction == 1 else hi_i
    ext = bars[ext_i]["l"] if direction == 1 else bars[ext_i]["h"]
    pivots = []
    for i in range(ext_i, len(bars)):
        b = bars[i]
        if direction == 1:
            if b["h"] >= ext:
                ext, ext_i = b["h"], i
            elif ext and (ext - b["l"]) / ext * 100.0 >= t:
                pivots.append({"i": ext_i, "date": bars[ext_i]["d"],
                               "price": ext, "type": "H"})
                direction, ext, ext_i = -1, b["l"], i
        else:
            if b["l"] <= ext:
                ext, ext_i = b["l"], i
            elif ext and (b["h"] - ext) / ext * 100.0 >= t:
                pivots.append({"i": ext_i, "date": bars[ext_i]["d"],
                               "price": ext, "type": "L"})
                direction, ext, ext_i = 1, b["h"], i
    return pivots


def cluster_levels(pivots, last_i, tol=0.022):
    """스윙 지점을 가격대(±2.2%)로 묶어 지지·저항 후보를 만든다."""
    pts = [p for p in pivots if p["i"] >= last_i - 300]
    clusters = []
    for p in pts:
        for c in clusters:
            if abs(p["price"] - c["price"]) / c["price"] <= tol:
                c["price"] = (c["price"] * c["n"] + p["price"]) / (c["n"] + 1)
                c["n"] += 1
                c["last_i"] = max(c["last_i"], p["i"])
                c["dates"].append(p["date"])
                break
        else:
            clusters.append({"price": p["price"], "n": 1, "last_i": p["i"],
                             "dates": [p["date"]]})
    for c in clusters:
        # 최근일수록, 많이 닿을수록 강한 지지·저항
        recency = max(0.0, 1.0 - (last_i - c["last_i"]) / 260.0)
        c["strength"] = round(min(100.0, c["n"] * 22.0 + recency * 40.0), 1)
        c["price"] = int(round(c["price"]))
    clusters.sort(key=lambda c: -c["strength"])
    return clusters


def levels_around(clusters, close, n=3):
    sup = [c for c in clusters if c["price"] < close * 0.995]
    res = [c for c in clusters if c["price"] > close * 1.005]
    sup.sort(key=lambda c: -c["price"])
    res.sort(key=lambda c: c["price"])
    sup = sup[:n]
    res = res[:n]
    for c in sup + res:
        c["dist_pct"] = round((c["price"] / close - 1.0) * 100.0, 1)
    return sup, res


# ------------------------------------------------------------------ 엘리엇 파동
WAVE_LABELS = {
    "w1": "1파 상승 초기", "w2": "2파 조정", "w3": "3파 상승",
    "w4": "4파 조정", "w5": "5파 상승 말기", "abc": "A-B-C 조정",
    "b": "B파 반등", "down": "하락 추세", "range": "박스권 등락",
    "unknown": "파동 불명확",
}

WAVE_SCORE = {"w3": 96, "w2": 84, "w1": 72, "w4": 62, "w5": 56,
              "b": 38, "abc": 30, "down": 22, "range": 46, "unknown": 45}


def elliott(pivots, close, bars):
    """ZigZag 스윙 구조로 현재 파동 위치를 추정한다(확정 아님).

    최근 6개 스윙 지점에서 '파동 시작점'(최저점 또는 최고점)을 잡고,
    그 뒤에 완성된 상승/하락 다리의 개수로 지금이 몇 파인지 센다.
    """
    seq = pivots[-6:]
    out = {"phase": "unknown", "label": WAVE_LABELS["unknown"], "desc": "",
           "pivots": [], "fib": {"retr": [], "ext": []}, "confidence": 40,
           "score": WAVE_SCORE["unknown"], "count": "", "warn": ""}
    if len(seq) < 3:
        out["desc"] = "스윙 구조가 아직 뚜렷하지 않아 파동 카운트를 보류합니다."
        return out

    out["pivots"] = [{"date": p["date"], "price": int(p["price"]), "type": p["type"]}
                     for p in seq]
    prices = [p["price"] for p in seq]
    hi_i = prices.index(max(prices))
    lo_i = prices.index(min(prices))
    amp = (max(prices) - min(prices)) / close if close else 0
    last = seq[-1]
    rising = close > last["price"] * 1.002
    falling = close < last["price"] * 0.998
    warn = ""

    if amp < 0.14:
        phase = "range"
    elif lo_i < hi_i:
        # 저점 → 고점 구조(상승). 저점 이후 완성된 고점 개수로 파동을 센다
        after = seq[lo_i:]
        n_h = sum(1 for p in after if p["type"] == "H")
        highs = [p["price"] for p in after if p["type"] == "H"]
        if last["type"] == "L" or rising:
            if n_h <= 0:
                phase = "w1"
            else:
                h_list = [p["price"] for p in after if p["type"] == "H"]
                l_list = [p["price"] for p in after if p["type"] == "L"]
                h_last = h_list[-1] if h_list else None
                l_last = l_list[-1] if l_list else None
                l_prev = l_list[-2] if len(l_list) >= 2 else None
                deep = False
                if h_last and l_last and l_prev:
                    rng = h_last - l_prev
                    deep = rng > 0 and (h_last - l_last) / rng > 0.78
                if n_h == 1:
                    phase = "w2" if (deep or close < (l_last + (h_last - l_last) * 0.45)) else "w3"
                elif n_h == 2:
                    phase = "w4" if (deep or close < (l_last + (h_last - l_last) * 0.35)) else "w5"
                else:
                    phase = "b"
                if deep:
                    warn = "직전 상승분을 78% 넘게 되돌려 파동 신뢰도가 낮습니다."
        else:
            phase = ("w2" if n_h <= 1 else "w4" if n_h == 2 else "abc")
        if len(highs) >= 2 and highs[-1] < highs[-2] * 0.97:
            warn = "고점이 낮아지고 있어 상승 파동 구조가 약해지고 있습니다."
            if phase in ("w3", "w5"):
                phase = "range"
    else:
        # 고점 → 저점 구조(하락). 반등 다리 개수로 조정 단계를 본다
        after = seq[hi_i:]
        n_up = 0
        for a, b in zip(after, after[1:]):
            if a["type"] == "L" and b["type"] == "H":
                n_up += 1
        if last["type"] == "L" and rising:
            phase = "b" if n_up <= 2 else "abc"
        elif n_up >= 2:
            phase = "abc"
        else:
            phase = "down"
        if amp > 0.45:
            warn = "낙폭이 큰 하락 추세입니다. 반등은 저항 확인용으로 보세요."

    # 기준 파동(피보나치 계산용): 최근의 가장 큰 상승 다리
    legs = [(a, b) for a, b in zip(seq, seq[1:]) if a["type"] == "L" and b["type"] == "H"]
    base = max(legs, key=lambda lg: lg[1]["price"] - lg[0]["price"]) if legs else None

    fib = {"retr": [], "ext": []}
    count_txt = ""
    if base:
        lo, hi = base[0]["price"], base[1]["price"]
        rng = hi - lo
        if rng > 0:
            for r in (0.236, 0.382, 0.5, 0.618, 0.786):
                fib["retr"].append({"ratio": r, "price": tick_round(hi - rng * r)})
            if phase in ("w1", "w3", "w5", "b") and last["type"] == "L":
                anchor = last["price"]
            else:
                anchor = lo
            for e in (1.272, 1.618, 2.0, 2.618):
                fib["ext"].append({"ratio": e, "price": tick_round(anchor + rng * e)})
            count_txt = "%s %s원 → %s %s원 상승파(%.0f%%)" % (
                base[0]["date"], format(int(lo), ","), base[1]["date"],
                format(int(hi), ","), rng / lo * 100.0)

    retr_txt = ""
    if base and last["type"] == "H" and base[1]["price"] > base[0]["price"]:
        rng = base[1]["price"] - base[0]["price"]
        drop = base[1]["price"] - close
        if rng > 0 and drop > 0:
            p = drop / rng
            retr_txt = "직전 상승분의 %.1f%% 되돌림(%s 부근)" % (
                p * 100.0,
                "0.382" if p < 0.45 else "0.5" if p < 0.55 else
                "0.618" if p < 0.7 else "0.786 이상")

    desc = {
        "w1": "저점에서 1파 상승이 진행 중인 구간입니다. 추세 전환의 첫 다리라 되돌림(2파) 위험이 큽니다.",
        "w2": "1파 상승 뒤 2파 조정 구간입니다. 0.5~0.618 되돌림에서 지지가 나오면 3파 진입 자리가 됩니다.",
        "w3": "3파 상승 구간입니다. 엘리엇 파동에서 가장 길고 강한 파동으로 추세 추종에 가장 유리한 자리입니다.",
        "w4": "3파 고점 뒤 4파 조정 구간입니다. 1파 고점 위에서 지지되면 5파 상승이 남아 있습니다.",
        "w5": "5파 상승 구간입니다. 목표 달성 뒤 A-B-C 조정으로 전환될 수 있어 분할 익절이 필요한 자리입니다.",
        "b": "상승 5파 이후 B파 반등으로 해석됩니다. 반등이 약하면 C파 하락이 이어질 수 있습니다.",
        "abc": "A-B-C 조정 국면으로 추정됩니다. 조정이 끝난 뒤 새 파동을 기다리는 자리입니다.",
        "down": "고점을 낮추는 하락 추세 구조입니다. 반등은 저항 확인용으로 보고 추세 전환 신호를 기다릴 자리입니다.",
        "range": "파동이라 부르기 어려운 박스권 등락 구간입니다. 박스 하단 지지와 상단 저항 사이에서 대응하는 자리입니다.",
        "unknown": "파동 구조가 뚜렷하지 않습니다.",
    }[phase]

    conf = {"w3": 70, "w2": 66, "w4": 64, "w1": 60, "w5": 58, "abc": 56,
            "b": 54, "down": 62, "range": 50, "unknown": 35}[phase]
    if warn:
        conf -= 10

    out.update({
        "phase": phase, "label": WAVE_LABELS[phase],
        "desc": desc + (" " + retr_txt if retr_txt else ""),
        "fib": fib, "confidence": int(clamp(conf, 20, 90)),
        "score": WAVE_SCORE[phase], "count": count_txt, "warn": warn,
    })
    return out


# --------------------------------------------------------------- 대가 투자기법
def _check(label, ok, value, note=""):
    return {"label": label, "ok": bool(ok), "value": value, "note": note}


def _grade(score):
    if score >= 85:
        return "S"
    if score >= 72:
        return "A"
    if score >= 60:
        return "B"
    if score >= 45:
        return "C"
    return "D"


def score_buffett(m, f):
    """워렌 버핏: 높은 ROE + 합리적 밸류에이션 + 재무 안정성."""
    checks = []
    s = 0.0
    roe = m.get("roe")
    if roe is None:
        checks.append(_check("ROE", False, "-", "재무 데이터 없음"))
    else:
        pts = 25 if roe >= 15 else 20 if roe >= 12 else 13 if roe >= 8 else 5 if roe > 0 else 0
        s += pts
        checks.append(_check("ROE 12% 이상", roe >= 12, "%.1f%%" % roe,
                             "자본으로 얼마나 버는가 — 버핏의 1순위 지표"))
    per = m.get("per")
    if per is None or per <= 0:
        checks.append(_check("PER", False, "-" if per is None else "적자",
                             "이익이 없으면 PER을 계산할 수 없습니다"))
    else:
        pts = 20 if per <= 10 else 16 if per <= 15 else 10 if per <= 20 else 4 if per <= 30 else 0
        s += pts
        checks.append(_check("PER 15배 이하", per <= 15, "%.1f배" % per,
                             "이익 대비 주가 — 낮을수록 싸다"))
    pbr = m.get("pbr")
    if pbr is None:
        checks.append(_check("PBR", False, "-", "재무 데이터 없음"))
    else:
        pts = 15 if 0 < pbr <= 1.0 else 12 if pbr <= 1.5 else 7 if pbr <= 2.5 else 3 if pbr <= 4 else 0
        s += pts
        checks.append(_check("PBR 1.5배 이하", 0 < pbr <= 1.5, "%.2f배" % pbr, "장부가치 대비 주가"))
    opm = m.get("op_margin")
    if opm is None:
        checks.append(_check("영업이익률", False, "-", "재무 데이터 없음"))
    else:
        pts = 15 if opm >= 15 else 12 if opm >= 10 else 7 if opm >= 5 else 3 if opm > 0 else 0
        s += pts
        checks.append(_check("영업이익률 10% 이상", opm >= 10, "%.1f%%" % opm, "가격 결정력(해자)의 증거"))
    debt = m.get("debt_ratio")
    if debt is None:
        checks.append(_check("부채비율", False, "-", "재무 데이터 없음"))
    else:
        pts = 15 if debt <= 50 else 11 if debt <= 100 else 6 if debt <= 150 else 3 if debt <= 200 else 0
        s += pts
        checks.append(_check("부채비율 100% 이하", debt <= 100, "%.1f%%" % debt, "빚으로 버티는 회사는 피한다"))
    ni = [y.get("net_income") for y in f.get("years", []) if y.get("net_income") is not None]
    stable = bool(ni) and all(abs(v) > 0 for v in ni) and len(ni) >= 2
    if ni:
        s += 10 if stable else 0
        checks.append(_check("3개년 연속 흑자", stable,
                             " / ".join("%s억" % format(int(v), ",") for v in ni[-3:]),
                             "이익의 꾸준함"))
    verdict = ("퀄리티와 가격이 모두 무난한 '버핏형 후보'입니다." if s >= 72 else
               "일부 지표는 좋지만 버핏 기준에선 가격이나 수익성이 아쉽습니다." if s >= 50 else
               "버핏 기준(높은 ROE·낮은 부채·합리적 가격)에서는 멀어 보입니다.")
    return {"score": int(round(clamp(s))), "grade": _grade(s), "checks": checks,
            "verdict": verdict, "style": "워렌 버핏"}


def score_lynch(m, f, market_cap_won):
    """피터 린치: 성장성 대비 저평가(PEG)."""
    checks = []
    s = 0.0
    g = m.get("eps_growth")
    per = m.get("per")
    peg = m.get("peg")
    if g is None:
        checks.append(_check("이익 성장률", False, "-", "성장률 산출 불가"))
    else:
        pts = 25 if g >= 30 else 20 if g >= 20 else 12 if g >= 10 else 5 if g > 0 else 0
        s += pts
        checks.append(_check("이익 성장률 20% 이상", g >= 20, "%+.1f%%" % g,
                             "PER보다 성장률이 높아야 린치의 '10루타' 후보"))
    if peg is None:
        checks.append(_check("PEG", False, "-", "성장률이 없어 PEG 계산 불가"))
    else:
        pts = 30 if peg <= 0.5 else 24 if peg <= 1.0 else 15 if peg <= 1.5 else 8 if peg <= 2.0 else 0
        s += pts
        checks.append(_check("PEG 1.0 이하", peg <= 1.0, "%.2f" % peg,
                             "PER÷성장률 — 1 이하면 성장 대비 저평가"))
    cns_per, per_ = m.get("cns_per"), m.get("per")
    ok_fwd = bool(cns_per and per_ and 0 < cns_per < per_)
    if cns_per:
        s += 15 if ok_fwd else 5
        checks.append(_check("추정PER < 현재PER", ok_fwd, "%.1f배 → %.1f배" % (per_ or 0, cns_per),
                             "앞으로 이익이 늘어 PER이 낮아지는 구간"))
    roe, pbr = m.get("roe"), m.get("pbr")
    if roe and pbr:
        quality = roe / max(pbr, 0.1)
        ok_q = quality >= 8
        s += 10 if ok_q else 4
        checks.append(_check("ROE/PBR 8 이상", ok_q, "%.1f" % quality,
                             "싼 가격에 좋은 수익성(린치의 품질-가격 균형)"))
    debt = m.get("debt_ratio")
    if debt is not None:
        ok_d = debt <= 100
        s += 10 if ok_d else 3 if debt <= 200 else 0
        checks.append(_check("부채비율 100% 이하", ok_d, "%.1f%%" % debt, "성장주도 재무가 받쳐줘야 한다"))
    if market_cap_won:
        cap = market_cap_won / 1e8  # 억원
        ok_c = 1000 <= cap <= 100000
        pts = 10 if ok_c else 6 if cap < 1000 else 3
        s += pts
        checks.append(_check("시총 1,000억~10조(성장 여력)", ok_c,
                             ("%.0f억" % cap) if cap < 10000 else "%.1f조" % (cap / 10000),
                             "린치는 작고 빠른 성장주에서 큰 수익을 냈다"))
    verdict = ("성장성 대비 가격이 매력적인 '린치형 성장주'입니다." if s >= 72 else
               "성장이나 가격 중 한쪽이 아쉬워 린치식 매수 근거는 보통입니다." if s >= 50 else
               "성장률·PEG 기준으로는 린치가 좋아할 자리가 아닙니다.")
    return {"score": int(round(clamp(s))), "grade": _grade(s), "checks": checks,
            "verdict": verdict, "style": "피터 린치"}


def score_oneil(m, flow, tech):
    """윌리엄 오닐 CANSLIM: 신고가 근접 + 거래량 + 수급 + 이익 성장."""
    checks = []
    s = 0.0
    price = m.get("price")
    hi52, lo52 = m.get("high52"), m.get("low52")
    if price and hi52:
        r = price / hi52
        pts = 30 if r >= 0.95 else 25 if r >= 0.90 else 20 if r >= 0.85 else 12 if r >= 0.75 else 5 if r >= 0.6 else 0
        s += pts
        checks.append(_check("52주 신고가 85% 이상", r >= 0.85,
                             "신고가 대비 %.0f%% (%s원)" % (r * 100, format(int(hi52), ",")),
                             "오닐은 신고가 근처의 강한 종목만 산다"))
    else:
        checks.append(_check("52주 신고가 근접", False, "-", "데이터 없음"))
    if price and lo52:
        up = (price / lo52 - 1) * 100
        pts = 15 if up >= 50 else 12 if up >= 30 else 7 if up >= 15 else 3 if up >= 5 else 0
        s += pts
        checks.append(_check("52주 저점 대비 +30%", up >= 30, "%+.0f%%" % up, "저점에서 얼마나 올라왔는가"))
    ma5, ma20, ma60 = tech["ma"].get("5"), tech["ma"].get("20"), tech["ma"].get("60")
    aligned = bool(ma5 and ma20 and ma60 and ma5 > ma20 > ma60)
    s += 15 if aligned else (8 if (ma60 and price and price > ma60) else 0)
    checks.append(_check("이동평균 정배열", aligned,
                         "5>20>60 정배열" if aligned else "역배열/혼조",
                         "상승 추세 확인"))
    vr = tech.get("vol_ratio60") or 0
    pts = 12 if vr >= 1.5 else 9 if vr >= 1.2 else 5 if vr >= 1.0 else 0
    s += pts
    checks.append(_check("거래량 60일 평균 대비 1.2배", vr >= 1.2, "%.2f배" % vr,
                         "돌파에는 거래량이 따라야 한다"))
    fnet = (flow.get("foreign_net20") or 0) + (flow.get("organ_net20") or 0)
    ok_f = fnet > 0
    s += 18 if ok_f and flow.get("streak", 0) >= 3 else 14 if ok_f else 0
    checks.append(_check("외국인·기관 순매수", ok_f,
                         "20일 합계 %s주" % format(int(fnet), ","),
                         "기관·외인 수급은 오닐이 중시한 확신의 근거"))
    eg = m.get("eps_growth")
    ok_e = bool(eg and eg > 0 and (m.get("cns_eps") or 0) >= (m.get("eps") or 0))
    s += 10 if ok_e else 4 if (eg and eg > 0) else 0
    checks.append(_check("이익 성장(C·A)", ok_e,
                         ("EPS 성장 %+.1f%%" % eg) if eg is not None else "-",
                         "CANSLIM의 C(분기)·A(연간) 이익 성장"))
    verdict = ("신고가·거래량·수급·실적이 모두 맞는 '오닐형 돌파 후보'입니다." if s >= 72 else
               "일부 조건은 맞지만 오닐의 돌파 매수 기준엔 부족합니다." if s >= 50 else
               "신고가와 거래량 조건에서 멀어 오닐식 돌파 매수 자리는 아닙니다.")
    return {"score": int(round(clamp(s))), "grade": _grade(s), "checks": checks,
            "verdict": verdict, "style": "윌리엄 오닐"}


# ------------------------------------------------------------------ 수급·뉴스
def score_flow(flow):
    """외국인·기관 수급 스코어."""
    s = 0.0
    checks = []
    fnet = flow.get("foreign_net20") or 0
    onet = flow.get("organ_net20") or 0
    total = fnet + onet
    vol20 = flow.get("avg_volume20") or 0
    if vol20:
        ratio = total / (vol20 * 20) * 100.0
        s += clamp(40 + ratio * 2.2, 0, 45)
        checks.append(_check("20일 순매수 / 거래량", ratio > 0,
                             "%+.2f%%" % ratio, "수급 강도"))
    streak = flow.get("streak", 0)
    s += min(25, streak * 6) if streak > 0 else 0
    checks.append(_check("연속 순매수", streak >= 3, "%d일" % streak if streak > 0 else "없음",
                         "외국인+기관 합산 연속 순매수"))
    fr = flow.get("foreign_rate")
    fr_chg = flow.get("foreign_rate_change")
    if fr is not None:
        ok = (fr_chg or 0) > 0
        s += 15 if ok else 6
        checks.append(_check("외국인 소진율 상승", ok,
                             "%.2f%% (%+.2f%%p)" % (fr, fr_chg or 0), "외국인 지분 확대"))
    if fnet > 0 and onet > 0:
        s += 15
        checks.append(_check("외국인·기관 동반 매수", True, "둘 다 순매수", "수급의 질"))
    elif fnet > 0 or onet > 0:
        s += 6
        checks.append(_check("외국인·기관 동반 매수", False,
                             "외국인만" if fnet > 0 else "기관만", "한쪽만 매수"))
    else:
        checks.append(_check("외국인·기관 동반 매수", False, "둘 다 순매도", "수급 이탈"))
    si = int(round(clamp(s)))
    verdict = ("외국인·기관이 함께 담는 구간입니다." if si >= 65 else
               "중립~약한 흐름입니다." if si >= 40 else
               "외국인·기관이 모두 순매도해 불리합니다.")
    return {"score": si, "grade": _grade(si), "checks": checks, "verdict": verdict}


POS_WORDS = ("수주", "계약", "공급", "최대 실적", "사상 최대", "흑자", "목표가 상향",
             "상향", "신고가", "수출", "증설", "투자", "협력", "인수", "자사주",
             "배당", "승인", "허가", "임상", "개발", "출시", "수혜", "반등", "급등",
             "매수", "비중 확대", "실적 개선", "어닝 서프라이즈")
NEG_WORDS = ("하향", "적자", "손실", "소송", "리콜", "횡령", "조사", "압수수색",
             "유상증자", "전환사채", "불성실", "감자", "상장폐지", "관리종목",
             "급락", "우려", "경고", "중단", "철수", "매도", "비중 축소", "실적 부진")


def score_news(news, disclosures, research, consensus, close):
    hits = {"pos": [], "neg": []}
    for it in (news or [])[:12]:
        t = it.get("title") or ""
        for w in POS_WORDS:
            if w in t:
                hits["pos"].append(w)
                break
        for w in NEG_WORDS:
            if w in t:
                hits["neg"].append(w)
                break
    disc_hits = []
    for d in (disclosures or [])[:6]:
        t = d.get("title") or ""
        for w in ("수주", "공급계약", "단일판매", "유상증자", "자사주", "합병", "분할",
                  "실적", "잠정", "투자", "취득", "매각"):
            if w in t:
                disc_hits.append(w)
                break
    s = 45.0
    s += min(28, len(set(hits["pos"])) * 7)
    s -= min(30, len(set(hits["neg"])) * 9)
    s += min(10, len(disc_hits) * 3)
    target = consensus.get("target")
    upside = None
    if target and close:
        upside = (target / close - 1) * 100.0
        if upside >= 25:
            s += 14
        elif upside >= 10:
            s += 9
        elif upside >= 0:
            s += 4
        else:
            s -= 6
    if research:
        s += 3
    recomm = consensus.get("recomm")
    if recomm:
        if recomm >= 4.3:
            s += 6
        elif recomm >= 3.8:
            s += 3
        elif recomm > 0 and recomm < 3:
            s -= 5
    s = clamp(s)
    words = []
    if hits["pos"]:
        words.append("호재 키워드 " + ", ".join(sorted(set(hits["pos"]))[:3]))
    if hits["neg"]:
        words.append("악재 키워드 " + ", ".join(sorted(set(hits["neg"]))[:3]))
    if upside is not None:
        words.append("컨센서스 목표가 %+.0f%%" % upside)
    verdict = ("뉴스·공시 흐름이 우호적입니다." if s >= 65 else
               "뉴스 모멘텀은 중립입니다." if s >= 45 else
               "악재성 뉴스가 많아 주의가 필요합니다.")
    return {"score": int(round(s)), "grade": _grade(s), "verdict": verdict,
            "hits": hits, "disc_hits": disc_hits, "upside": upside,
            "words": " · ".join(words)}


# -------------------------------------------------------------------- 기술 점수
def score_tech(bars, tech, clusters):
    s = 0.0
    checks = []
    close = tech["close"]
    ma = tech["ma"]
    aligned = ma.get("5") and ma.get("20") and ma.get("60") and ma["5"] > ma["20"] > ma["60"]
    s += 12 if aligned else 0
    checks.append(_check("5·20·60 정배열", aligned,
                         "정배열" if aligned else "역배열/혼조", "추세 방향"))
    above = 0
    for w in (20, 60, 112, 224):
        v = ma.get(w)
        if v and close > v:
            above += 1
    s += above * 5.0
    checks.append(_check("이평선 위 위치", above >= 3, "%d/4개 위" % above,
                         "20·60·112·224일선"))
    pos = tech.get("pos60") or 50
    s += clamp(pos / 100.0 * 12, 0, 12)
    checks.append(_check("60일 박스 상단권", pos >= 55, "상단 %.0f%%" % pos, "박스권 내 위치"))
    vr = tech.get("vol_trend") or 1.0
    s += 9 if vr >= 1.15 else 5 if vr >= 1.0 else 0
    checks.append(_check("거래량 추세 상승", vr >= 1.15, "20일/60일 %.2f배" % vr, "중기 수급 유입"))

    # 최근 20거래일 양봉 vs 음봉 거래량 매집비율 & 당일 거래대금
    recent20 = bars[-20:] if len(bars) >= 20 else bars
    up_vols = [b["v"] for b in recent20 if b["c"] >= b["o"] and b["v"] > 0]
    dn_vols = [b["v"] for b in recent20 if b["c"] < b["o"] and b["v"] > 0]
    up_avg = (sum(up_vols) / len(up_vols)) if up_vols else 0
    dn_avg = (sum(dn_vols) / len(dn_vols)) if dn_vols else 0
    vol_acc = (up_avg / dn_avg) if dn_avg > 0 else (1.5 if up_avg > 0 else 1.0)
    s += 8 if vol_acc >= 1.25 else 4 if vol_acc >= 1.0 else 0
    checks.append(_check("양봉 거래량 매집 우위", vol_acc >= 1.15,
                         "양/음 %.2f배" % vol_acc, "상승일 거래량 > 하락일 거래량"))
    tv_eok = (bars[-1]["c"] * bars[-1]["v"]) / 1e8 if bars else 0
    s += 5 if tv_eok >= 100 else 2 if tv_eok >= 30 else 0
    checks.append(_check("거래대금 유동성", tv_eok >= 100,
                         "%s억" % format(int(round(tv_eok)), ","), "100억 이상 우량 유동성"))
    hi52r = tech.get("hi52_ratio")
    if hi52r:
        s += clamp((hi52r - 0.7) / 0.3 * 10, 0, 10)
        checks.append(_check("52주 고점 근접", hi52r >= 0.85, "%.0f%%" % (hi52r * 100), "강도"))
    hist = tech.get("macd_hist")
    if hist is not None:
        ok_m = hist > 0
        s += 8 if ok_m else 0
        checks.append(_check("MACD 상승 모멘텀", ok_m, "%.0f" % hist, "12·26·9"))
    r = tech.get("rsi")
    if r is not None:
        pts = 9 if r <= 32 else 7 if 45 <= r <= 65 else 4 if r <= 75 else 0
        s += pts
        checks.append(_check("RSI 32 이하(과매도) 또는 45~65(건강)", r <= 32 or 45 <= r <= 65,
                             "%.0f" % r, "과열/침체 판단"))
    hh = tech.get("higher_low")
    s += 10 if hh else 0
    checks.append(_check("저점 상승 구조", bool(hh), "고저점 상승" if hh else "고점/저점 하락",
                         "스윙 구조"))
    # 지지선 위에서 눌림 중인지(진입 자리 품질)
    sup = tech.get("nearest_support")
    good_spot = bool(sup and 0 <= (close / sup - 1) * 100 <= 6)
    s += 8 if good_spot else 0
    checks.append(_check("지지선 위 눌림", good_spot,
                         ("지지 %s원" % format(int(sup), ",")) if sup else "지지선 없음",
                         "손절이 가까운 자리"))
    s = clamp(s)
    verdict = ("추세·거래량·자리가 모두 양호합니다." if s >= 70 else
               "추세는 중립입니다." if s >= 45 else
               "추세가 무너져 있어 차트만 보면 매수 자리가 아닙니다.")
    return {"score": int(round(s)), "grade": _grade(s), "checks": checks, "verdict": verdict}


# ---------------------------------------------------------------- 신규 지표들
def bollinger(closes, n=20, k=2.0, look=60):
    """볼린저밴드 · 밴드폭 수축(스퀴즈) · 상단 돌파."""
    if len(closes) < n + 2:
        return None

    def band_at(end):
        win = closes[end - n + 1:end + 1]
        mid = sum(win) / n
        sd = (sum((c - mid) ** 2 for c in win) / n) ** 0.5
        up, lo = mid + k * sd, mid - k * sd
        bw = (up - lo) / mid * 100.0 if mid else 0.0
        return mid, up, lo, bw

    mid, up, lo, bw = band_at(len(closes) - 1)
    _, p_up, _, _ = band_at(len(closes) - 2)
    hist = []
    start = max(n, len(closes) - look)
    for end in range(start, len(closes)):
        hist.append(band_at(end)[3])
    rank = (sum(1 for v in hist if v <= bw) / len(hist) * 100.0) if hist else 50.0
    close = closes[-1]
    return {
        "mid": round(mid, 1), "upper": round(up, 1), "lower": round(lo, 1),
        "bw": round(bw, 2), "bw_rank": round(rank),
        "squeeze": rank <= 25.0,
        "pct_b": round((close - lo) / (up - lo), 3) if up > lo else 0.5,
        "breakout": bool(close > up and closes[-2] <= p_up),
        "upper_break_zone": bool(close >= up * 0.985),
        "above_upper": bool(close > up),
    }


def rsi_escape(closes, floor=32.0, look=5):
    """최근 5일 안에 RSI가 floor 이하를 찍고 상향 돌파했는지."""
    if len(closes) < 20 + look:
        return None
    vals = []
    for back in range(look, -1, -1):
        v = rsi(closes[: len(closes) - back]) if back else rsi(closes)
        vals.append(v)
    vals = [v for v in vals if v is not None]
    if len(vals) < 3:
        return None
    cur, prev = vals[-1], vals[-2]
    low = min(vals[:-1])
    return {"cur": round(cur, 1), "low5": round(low, 1),
            "escaped": bool(low <= floor and cur > floor and cur > prev),
            "rising": bool(cur > prev)}


def ma_convergence(closes, windows=(5, 20, 60)):
    """5·20·60일선 수렴(압축)과 20·60일선 기울기 양전환."""
    if len(closes) < max(windows) + 12:
        return None

    def ma(end, w):
        seg = closes[end - w + 1:end + 1]
        return sum(seg) / w

    i = len(closes) - 1
    cur = [ma(i, w) for w in windows]
    prev = [ma(i - 5, w) for w in windows]
    close = closes[-1]

    def spread(vals):
        return (max(vals) - min(vals)) / close * 100.0 if close else 0.0

    sp, sp_prev = spread(cur), spread(prev)
    m20_now, m20_prev = cur[1], prev[1]
    m60_now, m60_prev = cur[2], prev[2]
    slope20 = (m20_now / m20_prev - 1) * 100.0 if m20_prev else 0.0
    slope60 = (m60_now / m60_prev - 1) * 100.0 if m60_prev else 0.0
    slope60_old = (prev[2] / ma(i - 10, 60) - 1) * 100.0 if ma(i - 10, 60) else 0.0
    return {
        "spread": round(sp, 2), "spread_prev": round(sp_prev, 2),
        "converging": bool(sp < sp_prev and sp <= 3.0),
        "slope20": round(slope20, 2), "slope60": round(slope60, 2),
        "turn_up": bool(slope20 > 0 and slope60 >= slope60_old),
        "aligned": bool(cur[0] > cur[1] > cur[2]),
    }


def atr_detail(bars, n=14):
    """ATR% 현재값·앞 구간 대비 수축/확대와 손절폭 검증용 값."""
    if len(bars) < n * 2 + 2:
        return None

    def atr_at(end):
        trs = []
        for i in range(end - n + 1, end + 1):
            if i <= 0:
                continue
            h, l, pc = bars[i]["h"], bars[i]["l"], bars[i - 1]["c"]
            trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        return sum(trs) / len(trs) if trs else 0.0

    i = len(bars) - 1
    cur = atr_at(i)
    prev = atr_at(i - n)
    close = bars[i]["c"]
    pct = cur / close * 100.0 if close else 0.0
    prev_pct = prev / close * 100.0 if close else 0.0
    ratio = (cur / prev) if prev else 1.0
    return {"pct": round(pct, 2), "prev_pct": round(prev_pct, 2),
            "ratio": round(ratio, 2),
            "contract": bool(ratio <= 0.85), "expand": bool(ratio >= 1.2)}


def volume_refill(vols, dry_days=10, recent=3, mult=1.5):
    """거래량 고갈 뒤 재유입 (직전 10일 감소 → 최근 1~3일 1.5배 이상)."""
    if len(vols) < 25:
        return None
    base_old = sum(vols[-20:-dry_days]) / max(1, len(vols[-20:-dry_days]))
    base = sum(vols[-dry_days:-2]) / max(1, len(vols[-dry_days:-2]))
    recent_max = max(vols[-recent:])
    recent_avg = sum(vols[-recent:]) / recent
    dry = bool(base_old and base <= base_old * 0.85)
    ratio = (recent_max / base) if base else 0.0
    refill = bool(dry and ratio >= mult)
    return {"dry": dry, "ratio": round(ratio, 2), "refill": refill,
            "recent_avg_ratio": round(recent_avg / base, 2) if base else 0.0}


def obv_flow(bars, n=20):
    """OBV 추세·다이버전스·양봉 매집/음봉 눌림 비율."""
    if len(bars) < n + 2:
        return None
    obv = [0.0]
    for i in range(1, len(bars)):
        v = bars[i]["v"]
        if bars[i]["c"] > bars[i - 1]["c"]:
            obv.append(obv[-1] + v)
        elif bars[i]["c"] < bars[i - 1]["c"]:
            obv.append(obv[-1] - v)
        else:
            obv.append(obv[-1])
    avg_v = sum(b["v"] for b in bars[-n:]) / n or 1.0
    slope = (obv[-1] - obv[-1 - n]) / (avg_v * n) if len(obv) > n else 0.0
    price_up = bars[-1]["c"] > bars[-1 - n]["c"]
    obv_up = obv[-1] > obv[-1 - n]
    div = (not price_up) and obv_up
    recent = bars[-n:]
    up_v = sum(b["v"] for b in recent if b["c"] >= b["o"] and b["v"] > 0)
    dn_v = sum(b["v"] for b in recent if b["c"] < b["o"] and b["v"] > 0)
    return {"slope": round(slope, 2), "rising": bool(obv_up),
            "divergence": bool(div),
            "accum_ratio": round(up_v / dn_v, 2) if dn_v else 0.0}


def volume_profile(bars, days=120, bins=12):
    """최근 120일 가격대별 거래량 매물대(상위 3구간 + POC)."""
    seg = bars[-days:] if len(bars) > days else bars
    if len(seg) < 30:
        return None
    lo = min(b["l"] for b in seg)
    hi = max(b["h"] for b in seg)
    if hi <= lo:
        return None
    step = (hi - lo) / bins
    vol = [0.0] * bins
    for b in seg:
        idx = min(bins - 1, max(0, int(((b["c"] - lo) / step))))
        vol[idx] += b["v"]
    total = sum(vol) or 1.0
    top = sorted(range(bins), key=lambda i: -vol[i])[:3]
    zones = [{"lo": int(lo + i * step), "hi": int(lo + (i + 1) * step),
              "share": round(vol[i] / total * 100, 1)} for i in top]
    poc = lo + (top[0] + 0.5) * step
    close = bars[-1]["c"]
    return {"poc": int(poc), "zones": zones,
            "above_poc": bool(close >= poc),
            "poc_dist_pct": round((close / poc - 1) * 100, 1) if poc else 0.0}


def vwap(bars, n=20):
    """20일 거래량가중평균가(VWAP)."""
    seg = bars[-n:] if len(bars) > n else bars
    pv = sum(((b["h"] + b["l"] + b["c"]) / 3.0) * b["v"] for b in seg)
    vv = sum(b["v"] for b in seg)
    if not vv:
        return None
    val = pv / vv
    close = bars[-1]["c"]
    return {"value": int(val), "above": bool(close >= val),
            "dist_pct": round((close / val - 1) * 100, 1) if val else 0.0}


def relative_strength(bars, index_closes, n=20):
    """시장(코스피/코스닥) 대비 상대강도(RS)."""
    if not index_closes or len(index_closes) < n + 1 or len(bars) < n + 1:
        return None
    stock_ret = (bars[-1]["c"] / bars[-1 - n]["c"] - 1) * 100.0
    idx_ret = (index_closes[-1] / index_closes[-1 - n] - 1) * 100.0
    return {"stock": round(stock_ret, 2), "market": round(idx_ret, 2),
            "rs": round(stock_ret - idx_ret, 2), "win": bool(stock_ret > idx_ret)}


def extra_signals(bars, closes, tech, flows, index_closes=None):
    """새 지표 묶음(볼린저·RSI탈출·이평수렴·ATR·거래량재유입·OBV·매물대·VWAP·RS)."""
    vols = [b["v"] for b in bars]
    return {
        "boll": bollinger(closes),
        "rsi_esc": rsi_escape(closes),
        "ma_conv": ma_convergence(closes),
        "atr": atr_detail(bars),
        "vol_refill": volume_refill(vols),
        "obv": obv_flow(bars),
        "vprofile": volume_profile(bars),
        "vwap": vwap(bars),
        "rs": relative_strength(bars, index_closes),
    }


# ---------------------------------------------------------------- 4대 타점 분류
SETUP_META = (("bounce", "바닥 반등", "🔁"), ("pre_rally", "상승 직전", "🚀"),
              ("breakout", "돌파 매매", "📈"), ("pullback", "눌림목", "🎯"))


def classify_setups(bars, tech, ind, wave=None, analog=None):
    """바닥 반등 · 상승 직전 · 돌파 매매 · 눌림목 판정과 0~100 점수."""
    close = tech["close"]
    ma = tech.get("ma") or {}
    ma5, ma20, ma60 = ma.get("5"), ma.get("20"), ma.get("60")
    pos60 = tech.get("pos60") or 50
    rsi_val = tech.get("rsi")
    high20 = max(b["h"] for b in bars[-20:]) if len(bars) >= 20 else close
    high60 = tech.get("high60") or close
    low60 = tech.get("low60") or close
    vol_ratio = tech.get("vol_ratio60") or 1.0
    vol_trend = tech.get("vol_trend") or 1.0
    boll = ind.get("boll") or {}
    resc = ind.get("rsi_esc") or {}
    conv = ind.get("ma_conv") or {}
    atr = ind.get("atr") or {}
    refill = ind.get("vol_refill") or {}
    obv = ind.get("obv") or {}
    vwap_d = ind.get("vwap") or {}
    rs = ind.get("rs") or {}
    win5 = ((analog or {}).get("win") or {}).get("d5")
    out = {}

    # 1) 바닥 반등: 저점권 + 과매도 탈출 + 저점 상승 + 거래량 재유입
    c, s = [], 0
    near_low = (close / low60 - 1) * 100 if low60 else 99
    s += 18 if (pos60 <= 30 or near_low <= 6) else 7 if pos60 <= 45 else 0
    c.append(_check("저점권 위치", pos60 <= 30 or near_low <= 6,
                    "박스 하단 %.0f%% · 60일 저점 %+.1f%%" % (pos60, near_low), "바닥권"))
    s += 16 if resc.get("escaped") else 0
    c.append(_check("RSI 과매도 탈출", bool(resc.get("escaped")),
                    "최저 %.0f → 현재 %.0f" % (resc.get("low5") or 0, rsi_val or 0), "32 이하 탈출"))
    s += 14 if tech.get("higher_low") else 0
    c.append(_check("저점 상승", bool(tech.get("higher_low")), "스윙 저점 비교", "이중바닥"))
    s += 12 if refill.get("refill") else 0
    c.append(_check("거래량 재유입", bool(refill.get("refill")),
                    "%.2f배" % (refill.get("ratio") or 0), "고갈 후 유입"))
    s += 10 if (boll.get("pct_b") is not None and boll["pct_b"] <= 0.25) else 0
    c.append(_check("볼린저 하단권", (boll.get("pct_b") or 0.5) <= 0.25,
                    "%%B %.2f" % (boll.get("pct_b") or 0.5), "하단 %%B"))
    s += 10 if conv.get("slope20", 0) > 0 else 0
    c.append(_check("20일선 기울기 양전", conv.get("slope20", 0) > 0,
                    "%+.2f%%" % (conv.get("slope20") or 0), "바닥 다지기"))
    s += 10 if (win5 or 0) >= 60 else 0
    c.append(_check("과거 유사패턴 5일 승률", (win5 or 0) >= 60,
                    "%.0f%%" % (win5 or 0), "백테스트"))
    out["bounce"] = {"key": "bounce", "label": "바닥 반등", "score": int(round(clamp(s))),
                     "checks": c, "summary": "저점권에서 과매도 탈출·거래량 유입이 겹친 자리"}

    # 2) 상승 직전: 이평 수렴 + 볼린저 스퀴즈 + 거래량 고갈 + MACD 개선
    c, s = [], 0
    s += 18 if conv.get("converging") else 7 if (conv.get("spread") or 9) <= 4 else 0
    c.append(_check("이동평균 수렴", bool(conv.get("converging")),
                    "이격 %.2f%% (직전 %.2f%%)" % (conv.get("spread") or 0, conv.get("spread_prev") or 0),
                    "에너지 압축"))
    s += 16 if boll.get("squeeze") else 0
    c.append(_check("볼린저 스퀴즈", bool(boll.get("squeeze")),
                    "밴드폭 %.2f%% · 하위 %d%%" % (boll.get("bw") or 0, boll.get("bw_rank") or 50),
                    "변동성 수축"))
    s += 14 if (refill.get("dry") or vol_trend <= 0.9) else 0
    c.append(_check("거래량 고갈", bool(refill.get("dry") or vol_trend <= 0.9),
                    "20/60일 %.2f배" % vol_trend, "조용한 매집"))
    hist_now = tech.get("macd_hist") or 0
    s += 12 if hist_now > 0 else 5 if hist_now > -1 else 0
    c.append(_check("MACD 개선", hist_now > 0, "%.1f" % hist_now, "모멘텀 반전"))
    s += 10 if (ma20 and ma5 and close >= ma20 and ma5 >= ma20) else 0
    c.append(_check("20일선 지지", bool(ma20 and close >= ma20), "MA20 %s" % format(int(ma20 or 0), ","), "추세 복귀"))
    s += 10 if (rsi_val is not None and 45 <= rsi_val <= 60) else 5 if (rsi_val or 0) < 45 else 0
    c.append(_check("RSI 중립대", bool(rsi_val and 45 <= rsi_val <= 60), "%.0f" % (rsi_val or 0), "과열 없는 자리"))
    s += 10 if (win5 or 0) >= 60 else 0
    c.append(_check("과거 유사패턴 5일 승률", (win5 or 0) >= 60, "%.0f%%" % (win5 or 0), "백테스트"))
    out["pre_rally"] = {"key": "pre_rally", "label": "상승 직전", "score": int(round(clamp(s))),
                        "checks": c, "summary": "이평·밴드가 압축된 채 거래량이 마른 상승 준비 구간"}

    # 3) 돌파 매매: 고점 돌파 + 거래량 폭증 + 상대강도
    c, s = [], 0
    new_high = close >= high60 * 0.995
    s += 20 if new_high else 10 if close >= high60 * 0.97 else 0
    c.append(_check("60일 고점 돌파", new_high,
                    "%s / 고점 %s" % (format(int(close), ","), format(int(high60), ",")), "신고가권"))
    s += 14 if boll.get("breakout") or boll.get("above_upper") else 0
    c.append(_check("볼린저 상단 돌파", bool(boll.get("breakout") or boll.get("above_upper")),
                    "상단 %s원" % format(int(boll.get("upper") or 0), ","), "밴드 워크"))
    s += 16 if vol_ratio >= 1.5 else 8 if vol_ratio >= 1.15 else 0
    c.append(_check("거래량 폭증", vol_ratio >= 1.5, "60일 평균 대비 %.2f배" % vol_ratio, "수급 폭발"))
    s += 14 if hist_now > 0 else 0
    c.append(_check("MACD 양전", hist_now > 0, "%.1f" % hist_now, "추세 가속"))
    s += 12 if (rs.get("rs") or 0) > 0 else 0
    c.append(_check("시장 대비 상대강도", (rs.get("rs") or 0) > 0,
                    "%+.1f%%p" % (rs.get("rs") or 0), "주도주"))
    s += 10 if pos60 >= 80 else 0
    c.append(_check("박스 상단 안착", pos60 >= 80, "%.0f%%" % pos60, "60일 박스"))
    s += 8 if (rsi_val is not None and 55 <= rsi_val <= 74) else 0
    c.append(_check("RSI 과열 전", bool(rsi_val and 55 <= rsi_val <= 74), "%.0f" % (rsi_val or 0), "여력"))
    s += 10 if (win5 or 0) >= 60 else 0
    c.append(_check("과거 유사패턴 5일 승률", (win5 or 0) >= 60, "%.0f%%" % (win5 or 0), "백테스트"))
    out["breakout"] = {"key": "breakout", "label": "돌파 매매", "score": int(round(clamp(s))),
                       "checks": c, "summary": "고점을 거래량과 함께 뚫는 추세 가속 자리"}

    # 4) 눌림목: 정배열 상승 중 얕은 조정 + 거래량 감소
    c, s = [], 0
    uptrend = bool(ma5 and ma20 and ma60 and ma5 > ma20 > ma60)
    s += 18 if uptrend else 8 if (ma20 and ma60 and ma20 > ma60) else 0
    c.append(_check("정배열 상승", uptrend, "5·20·60일선 배열", "추세 지속"))
    pull = (high20 / close - 1) * 100 if close else 0
    s += 16 if 2 <= pull <= 8 else 8 if pull <= 12 else 0
    c.append(_check("얕은 조정(2~8%)", 2 <= pull <= 8, "고점 대비 -%.1f%%" % pull, "눌림 깊이"))
    near20 = bool(ma20 and abs(close / ma20 - 1) * 100 <= 3)
    s += 14 if near20 else 0
    c.append(_check("20일선 부근", near20, "MA20 %s" % format(int(ma20 or 0), ","), "지지 확인"))
    s += 12 if vol_trend <= 1.0 else 0
    c.append(_check("조정 중 거래량 감소", vol_trend <= 1.0, "20/60일 %.2f배" % vol_trend, "매물 소화"))
    s += 10 if (rsi_val is not None and 40 <= rsi_val <= 58) else 0
    c.append(_check("RSI 40~58", bool(rsi_val and 40 <= rsi_val <= 58), "%.0f" % (rsi_val or 0), "과열 해소"))
    s += 10 if hist_now > 0 else 0
    c.append(_check("MACD 양전 유지", hist_now > 0, "%.1f" % hist_now, "추세 유효"))
    s += 8 if vwap_d.get("above") else 0
    c.append(_check("VWAP 위", bool(vwap_d.get("above")), "VWAP %s" % format(int(vwap_d.get("value") or 0), ","), "평균단가 우위"))
    s += 10 if (win5 or 0) >= 60 else 0
    c.append(_check("과거 유사패턴 5일 승률", (win5 or 0) >= 60, "%.0f%%" % (win5 or 0), "백테스트"))
    out["pullback"] = {"key": "pullback", "label": "눌림목", "score": int(round(clamp(s))),
                       "checks": c, "summary": "상승 추세 안에서 거래량을 줄이며 20일선까지 눌린 자리"}

    best = max(out.values(), key=lambda x: x["score"])
    return {"best": best["key"], "best_label": best["label"],
            "scores": {k: v["score"] for k, v in out.items()},
            "items": [out[k] for k, _, _ in SETUP_META]}


# ------------------------------------------------------- 과거 유사 패턴 백테스트
def pattern_vector(bars, end, win=20):
    """창 끝(end) 기준 20일 정규화 패턴(시작가=0%)과 거래량 배율."""
    seg = bars[end - win + 1:end + 1]
    base = seg[0]["c"] or 1
    vec = [round((b["c"] / base - 1) * 100.0, 2) for b in seg]
    avg = sum(b["v"] for b in seg) / win or 1.0
    volr = round((seg[-1]["v"] / avg), 2)
    return vec, volr


def analog_stats(rows, vec, win_note=None, limit=40):
    """후보 창들을 20차원 패턴 거리로 정렬해 최대 40개 통계를 만든다."""
    scored = []
    for r in rows:
        pv = r.get("vec") or []
        if len(pv) != len(vec):
            continue
        d = 0.0
        for a, b in zip(pv, vec):
            d += (a - b) ** 2
        scored.append((d, r))
    scored.sort(key=lambda x: x[0])
    picked = scored[:limit]
    if not picked:
        return None
    n = len(picked)
    d1 = [r["d1"] for _, r in picked if r.get("d1") is not None]
    d3 = [r["d3"] for _, r in picked if r.get("d3") is not None]
    d5 = [r["d5"] for _, r in picked if r.get("d5") is not None]
    d10 = [r["d10"] for _, r in picked if r.get("d10") is not None]
    d20 = [r["d20"] for _, r in picked if r.get("d20") is not None]
    hit8 = [r["hit8"] for _, r in picked if r.get("hit8") is not None]
    hit10 = [r["hit10"] for _, r in picked if r.get("hit10") is not None]
    stop5 = [r["stop5"] for _, r in picked if r.get("stop5") is not None]

    def win_rate(vals):
        return round(sum(1 for v in vals if v > 0) / len(vals) * 100) if vals else None

    def mean(vals):
        return round(sum(vals) / len(vals), 2) if vals else None

    def median(vals):
        if not vals:
            return None
        s = sorted(vals)
        m = len(s) // 2
        return round(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2, 2)

    w1, w3, w5 = win_rate(d1), win_rate(d3), win_rate(d5)
    hit_rate = round(sum(hit8) / len(hit8) * 100) if hit8 else None
    hit10_rate = round(sum(hit10) / len(hit10) * 100) if hit10 else None
    stop_rate = round(sum(stop5) / len(stop5) * 100) if stop5 else None
    base = (0.45 * (w5 or 0) + 0.25 * (w3 or 0) + 0.30 * (w1 or 0)) / 100.0
    score = clamp(100 * (0.72 * base + 0.28 * ((hit_rate or 50) / 100.0))
                  - max(0.0, ((stop_rate or 40) - 40)) * 0.45)
    samples = []
    dims = max(1, len(vec))
    for dist, r in picked[:6]:
        rms = (max(0.0, dist) / dims) ** 0.5          # 20개 시점 평균 오차(%p)
        sim = clamp(100.0 - rms * 12.0)
        samples.append({"name": r.get("name") or r.get("code"), "code": r.get("code"),
                        "date": r.get("date"), "sim": round(sim),
                        "d5": r.get("d5"), "d20": r.get("d20")})
    comment = ""
    if (w5 or 0) >= 65 and (stop_rate or 0) <= 30:
        comment = "유사 구간 대부분이 5일 안에 반등했고 손절 이탈도 적었습니다."
    elif (hit_rate or 0) >= 55:
        comment = "목표(+8%) 도달 사례가 절반을 넘지만 흔들림이 있어 분할 접근이 안전합니다."
    elif (stop_rate or 0) >= 55:
        comment = "유사 구간에서 -5% 이탈이 절반을 넘었습니다. 손절가를 좁게 잡고 추격 금지."
    else:
        comment = "유사 구간 반응이 평범해 단독 신호로 쓰기보다 다른 지표 확인이 필요합니다."
    return {
        "n": n, "win": {"d1": w1, "d3": w3, "d5": w5},
        "avg": {"d3": mean(d3), "d5": mean(d5), "d10": mean(d10), "d20": mean(d20)},
        "median": {"d3": median(d3), "d10": median(d10), "d20": median(d20)},
        "hit8": hit_rate, "hit10": hit10_rate, "stop5": stop_rate,
        "score": int(round(score)),
        "comment": comment, "samples": samples,
        "note": win_note or "160종목 × 500일 일봉에서 20일 정규화 패턴이 가장 비슷한 과거 구간",
    }


# ------------------------------------------------------------------ 매매 시나리오
POSITION_GUIDE = {
    "상승 추세": {"tranche": 40, "rounds": 3, "stop": 7,
               "note": "추세를 따라가되 1회 비중을 크게 싣고, 20일선 이탈 시 기계적 축소"},
    "혼조": {"tranche": 30, "rounds": 3, "stop": 6,
           "note": "방향이 없을 때는 1회 비중을 줄여 3회로 나누고 목표가·손절가를 좁게"},
    "조정 국면": {"tranche": 20, "rounds": 4, "stop": 5,
              "note": "반등 실패가 잦으므로 소액 4회 분할, 지지선 확인 뒤 추가"},
    "하락 추세": {"tranche": 10, "rounds": 5, "stop": 4,
              "note": "신규 매수는 최소화하고 현금 비중을 우선. 예외는 신고가 종목만"},
}


def position_guide(regime, score, sc):
    """시장 국면별 비중 가이드 + 이 종목의 3단 분할 계획."""
    rows = []
    for name, g in POSITION_GUIDE.items():
        rows.append({"regime": name, "tranche": g["tranche"],
                     "rounds": g["rounds"], "stop": g["stop"],
                     "now": name == regime})
    cur = POSITION_GUIDE.get(regime) or POSITION_GUIDE["혼조"]
    base = cur["tranche"]
    tranche = base
    note = cur["note"]
    # 종목 자체 점수가 낮으면 한 단계 보수적으로
    if score is not None and score < 58:
        tranche = max(10, tranche - 10)
        note += " · 종합 점수 %d점으로 1회 비중을 10%%p 줄입니다" % score
    buy_hi, buy_lo = sc.get("buy_hi"), sc.get("buy_lo")
    entry, stop = sc.get("entry"), sc.get("stop")
    third = tick_round(((buy_lo or entry or 0) + (stop or 0)) / 2.0) if (buy_lo or entry) else None
    share3 = max(0, min(tranche, 100 - tranche * 2))
    plan = []
    if buy_hi:
        plan.append({"step": "1차", "price": buy_hi, "share": tranche,
                     "when": "지금가 부근 — 추세 유지 확인 후"})
    if buy_lo:
        plan.append({"step": "2차", "price": buy_lo, "share": tranche,
                     "when": "지지선 되돌림 — 손절가와의 거리 확인"})
    if third and share3:
        plan.append({"step": "3차", "price": third, "share": share3,
                     "when": "손절가 위 마지막 분할 — 이탈하면 전량 정리"})
    return {"regime": regime or "혼조", "rows": rows, "tranche": tranche,
            "base": base, "rounds": cur["rounds"], "stop_pct": cur["stop"], "note": note,
            "plan": plan,
            "summary": "%s 기준 1회 분할 %d%% 이내%s · 최대 %d회 · 손절 %d%%" % (
                regime or "혼조", tranche,
                (" (기본 %d%%)" % base) if tranche != base else "",
                cur["rounds"], cur["stop"])}


def levels_table(sup, res, close, stop=None, target1=None):
    """주요 지지·저항 가격대 표."""
    rows = []
    for i, c in enumerate(res[:3]):
        dist = round((c["price"] / close - 1) * 100, 1)
        if dist > 25:
            continue
        rows.append({"kind": "저항", "rank": i + 1, "price": c["price"],
                     "dist": dist,
                     "strength": c.get("strength"), "touches": c.get("n"),
                     "last": (c.get("dates") or [""])[-1],
                     "note": _level_note(c, "저항", target1)})
    for i, c in enumerate(sup[:3]):
        dist = round((c["price"] / close - 1) * 100, 1)
        if dist < -25:
            continue
        rows.append({"kind": "지지", "rank": i + 1, "price": c["price"],
                     "dist": dist,
                     "strength": c.get("strength"), "touches": c.get("n"),
                     "last": (c.get("dates") or [""])[-1],
                     "note": _level_note(c, "지지", stop)})
    rows.sort(key=lambda r: -r["price"])
    return rows


def fallback_levels(close, tech, sc):
    """스윙 지지·저항이 없을 때 이동평균·52주 고저로 표를 채운다."""
    ma = tech.get("ma") or {}
    cands = []
    for w, label in ((20, "20일선"), (60, "60일선"), (112, "112일선"), (224, "224일선")):
        v = ma.get(str(w)) or ma.get(w)
        if v:
            cands.append((label, float(v)))
    if tech.get("high52"):
        cands.append(("52주 고점", float(tech["high52"])))
    if tech.get("low52"):
        cands.append(("52주 저점", float(tech["low52"])))
    if sc.get("target1"):
        cands.append(("목표가", float(sc["target1"])))
    if sc.get("stop"):
        cands.append(("손절가", float(sc["stop"])))
    rows = []
    over = sorted([(l, p) for l, p in cands if p > close * 1.005], key=lambda x: x[1])[:3]
    under = sorted([(l, p) for l, p in cands if p < close * 0.995], key=lambda x: -x[1])[:3]
    for i, (l, p) in enumerate(over):
        d = (p / close - 1) * 100
        if d <= 25:
            rows.append({"kind": "저항", "rank": i + 1, "price": int(round(p)),
                         "dist": round(d, 1), "strength": None, "touches": 0,
                         "last": "", "note": l})
    for i, (l, p) in enumerate(under):
        d = (p / close - 1) * 100
        if d >= -25:
            rows.append({"kind": "지지", "rank": i + 1, "price": int(round(p)),
                         "dist": round(d, 1), "strength": None, "touches": 0,
                         "last": "", "note": l})
    rows.sort(key=lambda r: -r["price"])
    return rows


def _level_note(c, kind, ref):
    strength = c.get("strength") or 0
    bits = []
    if strength >= 70:
        bits.append("강한 벽")
    elif strength >= 45:
        bits.append("보통")
    else:
        bits.append("약한 벽")
    if ref:
        if abs(c["price"] - ref) / ref <= 0.02:
            bits.append("목표가" if kind == "저항" else "손절선")
    return " · ".join(bits)


def make_scenario(close, tech, wave, sup, res, consensus, total):
    """분할 매수가·목표가·손절가·손익비."""
    ma = tech["ma"]
    cands = []
    for c in sup[:2]:
        cands.append(("지지선", c["price"]))
    for w in (20, 60, 112):
        v = ma.get(w)
        if v:
            cands.append(("%d일선" % w, v))
    for f in wave.get("fib", {}).get("retr", [])[:4]:
        cands.append(("피보 %s" % f["ratio"], f["price"]))
    below = sorted({int(round(p)) for _, p in cands if p and p < close * 0.995},
                   reverse=True)
    if below:
        buy_hi = below[0]
        second = below[1] if len(below) > 1 else buy_hi * 0.96
        buy_lo = min(buy_hi * 0.985, max(second, buy_hi * 0.945))
    else:
        buy_hi = close * 0.99
        buy_lo = close * 0.955
    buy_hi = tick_round(min(buy_hi, close))
    buy_lo = tick_round(max(buy_lo, buy_hi * 0.93))
    entry = tick_round((buy_hi + buy_lo) / 2.0)

    stop_cands = [p for p in below if buy_lo * 0.90 <= p <= buy_lo * 0.99]
    stop = tick_round(max(stop_cands) if stop_cands else buy_lo * 0.97)
    if stop >= entry * 0.985:
        stop = tick_round(entry * 0.96)
    if (entry - stop) / entry > 0.09:
        stop = tick_round(entry * 0.93)
    if (entry - stop) / entry < 0.035:
        wider = [p for p in below if entry * 0.90 <= p <= entry * 0.958]
        stop = tick_round(max(wider) if wider else entry * 0.955)
    # 손절가는 분할 매수 하단(buy_low)과 현재가 모두에서 최소 3% 아래여야 한다.
    stop_ceiling = tick_round(min(buy_lo, close) * 0.97, "down")
    if stop > stop_ceiling:
        stop = stop_ceiling
    risk_pct = (entry - stop) / entry * 100.0

    tgt_cands = []
    for c in res[:2]:
        tgt_cands.append(("저항선", c["price"]))
    for f in wave.get("fib", {}).get("ext", []):
        if f["ratio"] in (1.618, 1.272):
            tgt_cands.append(("피보 확장 %s" % f["ratio"], f["price"]))
    ct = consensus.get("target")
    if ct and ct <= close * 1.6:
        tgt_cands.append(("컨센서스", ct))
    h52 = tech.get("high52") or 0
    if h52 and h52 <= close * 1.35:
        tgt_cands.append(("52주 고점", h52))
    floor = entry * 1.045
    ceiling = entry * 1.28
    ups = sorted({int(round(p)) for _, p in tgt_cands if p and floor < p <= ceiling})
    target1 = ups[0] if ups else tick_round(entry * 1.10)
    # 목표가는 눌림목 진입가가 아니라 '지금 사도 남는' 수준이어야 한다:
    # 현재가 대비 최소 +5%를 하한선으로 두고, 저항선·피보 확장·컨센서스가 더 위면 그대로 쓴다.
    min_target = tick_round(close * 1.05, "up")
    if target1 < min_target:
        higher = [p for p in ups if p >= min_target]
        target1 = higher[0] if higher else min_target
    target1 = max(tick_round(target1), min_target)      # 호가 단위 반올림 뒤에도 하한선 유지
    target2 = max([p for p in ups if p > target1 * 1.05],
                  default=tick_round(target1 * 1.08, "up"))
    target2 = max(tick_round(target2), tick_round(target1 * 1.05, "up"))

    ret = (target1 / entry - 1) * 100.0
    rr = ((target1 - entry) / max(1, entry - stop))
    stance = grade_of(total)
    return {
        "buy_lo": buy_lo, "buy_hi": buy_hi, "entry": entry,
        "target1": target1, "target2": target2, "stop": stop,
        "expected_return": round(ret, 1), "risk_pct": round(risk_pct, 1),
        "rr": round(rr, 2), "stance": stance,
        "target2_return": round((target2 / entry - 1) * 100.0, 1),
        "from_now": round((target1 / close - 1) * 100.0, 1),
    }


def jerry_signal(bars, flows, news, disclosures, research, consensus):
    """신경망 입력용 제리 판단 신호(-1~+1) — 재료·수급·모멘텀·과열을 한 값으로 정리한다.

    MLP를 돌리기 전에 나오는 값이라 신경망 출력과 순환하지 않는다.
    뉴스·공시·리포트 점수 50%, 수급 점수 30%, 30일 모멘텀 20%에
    단기 과열(RSI 75 이상)/침체(RSI 30 이하) 보정을 더한다.
    """
    if not bars:
        return 0.0
    try:
        close = float(bars[-1].get("c") or 0)
    except (TypeError, ValueError):
        return 0.0
    if close <= 0:
        return 0.0
    ns = score_news(news, disclosures, research, consensus, close).get("score") or 50.0
    fs = 50.0
    if flows:
        try:
            fs = score_flow(_flow_summary(flows, close)).get("score") or 50.0
        except Exception:                                   # noqa: BLE001 (수급 자료 없는 시장)
            fs = 50.0
    mom = 0.0
    if len(bars) >= 31:
        try:
            base = float(bars[-31].get("c") or 0)
        except (TypeError, ValueError):
            base = 0.0
        if base > 0:
            mom = max(-1.0, min(1.0, (close / base - 1.0) / 0.15))
    sig = (0.50 * math.tanh((float(ns) - 50.0) / 18.0) +
           0.30 * math.tanh((float(fs) - 50.0) / 18.0) + 0.20 * mom)
    r = rsi([float(b.get("c") or 0) for b in bars])
    if r is not None:
        if r >= 75:
            sig -= 0.15          # 단기 과열 — 추격 매수 신호는 깎는다
        elif r <= 30:
            sig += 0.15          # 과매도 — 반등 여지는 더한다
    return round(max(-1.0, min(1.0, sig)), 3)


# --------------------------------------------------------- 제리 예상 상승 시점
# D+1·D+3·D+5·D+10 확률·기대수익률 + 4대 타점 + 수급 + ATR + 뉴스로 '며칠 내 상승' 판정
RISE_TABLE = {
    1: ("1일 내 단기 반등", "1일"),
    3: ("1~3일 내 탄력", "1~3일"),
    5: ("3~5일 내 돌파 시도", "3~5일"),
    10: ("5~10일 중기 흐름", "5~10일"),
}
RISE_WAIT = "조정/관망 대기"
RISE_TONE = {1: "단기 반등", 3: "반등 탄력", 5: "돌파 시도", 10: "중기 흐름"}


def _hbase(mlp, h):
    """D+h 구간의 검증 상승 빈도(%) — 확률을 '평균 종목 대비'로 읽기 위한 기준선."""
    v = (mlp.get("hb") or {}).get("d%d" % h)
    if v is None:
        v = ((mlp.get("model") or {}).get("val_h") or {}).get("d%d" % h, {}).get("base")
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _h_edge(mlp, h, analog):
    """D+h 구간의 '검증 평균 종목 대비' 우위(0 = 평균, +면 상승 우위).

    새 모델의 score_dN이 있으면 그것을, 없으면 확률−검증 상승 빈도, 마지막으로
    과거 유사패턴 승률을 쓴다. 확률 자체는 구간마다 기준선이 달라(상승 빈도 39~46%)
    그대로 비교할 수 없으므로 기준선을 빼서 같은 척도로 맞춘다.
    """
    sc = mlp.get("score_d%d" % h)
    if sc is not None:
        return float(sc) - 50.0
    p = mlp.get("prob_d%d" % h)
    base = _hbase(mlp, h)
    if p is None and h == 5:
        p, base = mlp.get("prob_up5"), (mlp.get("base") or base)
    if p is not None:
        base = float(base) if base is not None else 45.0
        return float(p) - base
    w = (analog.get("win") or {}).get("d%d" % h)
    if w is not None:
        return float(w) - 45.0
    return None


def rise_forecast(a):
    """제리 예상 상승 시점 — 신경망 4구간 확률·기대수익률 + 차트 타점 + 수급·변동성·재료.

    반환: rise_window(문구) · rise_days_est(1일/1~3일/3~5일/5~10일/관망) ·
          rise_reason(1줄 근거) · rise_tone · rise_score(0~100) · rise_h(일)
    """
    a = a or {}
    mlp = a.get("mlp") or {}
    analog = a.get("analog") or {}
    su = a.get("setups") or {}
    flow = a.get("flow") or {}
    news = a.get("news") or {}
    atr = (a.get("signals") or {}).get("atr") or {}
    try:
        atr_pct = float(atr.get("pct")) if atr.get("pct") is not None else None
    except (TypeError, ValueError):
        atr_pct = None

    edges = {}
    for h in (1, 3, 5, 10):
        e = _h_edge(mlp, h, analog)
        if e is not None:
            edges[h] = max(-40.0, min(40.0, e))
    if not edges:
        return {}

    items = su.get("items") or []
    best = max(items, key=lambda x: x.get("score") or 0) if items else {}
    best_s = float(best.get("score") or 0)
    best_k = best.get("key") or ""
    best_label = best.get("label") or ""

    def _num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    flow_s = _num(flow.get("score"))
    news_s = _num(news.get("score"))

    peak = max(edges.values())
    # 차트 타점·수급은 '오늘이 살 자리인가'를 보태는 보정 — 어느 구간인지는 신경망이 정한다
    setup_bonus = 0.5 * min(2.0, max(0.0, (best_s - 65.0) / 10.0)) if best_s else 0.0
    flow_bonus = (0.3 * min(1.5, max(0.0, (flow_s - 55.0) / 15.0))
                  if flow_s is not None else 0.0)
    peak_t = peak + setup_bonus + flow_bonus
    # 차트가 '상승 직전·바닥 반등'을 강하게 가리키면 더 이른 구간을 인정한다
    bias = 0.7 if (best_s >= 70 and best_k in ("pre_rally", "bounce")) else 0.0
    chosen = None
    if peak >= 1.0 and peak_t >= 1.5:      # 신경망이 최소한 평균보다 유리하고, 종합 우위가 문턱을 넘을 때
        target = max(0.8, peak - 1.0 - bias)     # 정점에 가까운 가장 이른 구간
        for h in (1, 3, 5, 10):
            if edges.get(h) is not None and edges[h] >= target:
                chosen = h
                break

    win_label, days = RISE_TABLE.get(chosen, (RISE_WAIT, "관망"))
    bits = []
    if chosen:
        p = mlp.get("prob_d%d" % chosen)
        bb = _hbase(mlp, chosen)
        if p is not None and bb is not None:
            bits.append("D+%d 상승확률 %d%%(평균 %d%%)" % (chosen, int(round(p)), int(round(bb))))
        elif p is not None:
            bits.append("D+%d 상승확률 %d%%" % (chosen, int(round(p))))
        w = (analog.get("win") or {}).get("d%d" % chosen)
        if p is None and w is not None:
            bits.append("유사패턴 D+%d 승률 %d%%" % (chosen, int(round(w))))
    else:
        p = mlp.get("prob_d5") or mlp.get("prob_up5")
        if p is not None:
            bb = ((mlp.get("base")) or 45.0)
            bits.append("D+5 상승확률 %d%%(평균 %d%%)" % (int(round(p)), int(round(float(bb)))))
    if best_s >= 55 and best_label:
        bits.append("%s %d점" % (best_label, int(round(best_s))))
    # 1D CNN(20일 차트 모양)이 안전장치를 통과해 앙상블에 섞였을 때만 근거에 붙인다
    cnn = mlp.get("cnn") or {}
    if cnn.get("active") and cnn.get("score") is not None:
        bits.append("차트 흐름 CNN %d점(비중 %d%%)" % (
            int(round(float(cnn["score"]))), int(round(float(cnn.get("weight") or 0) * 100))))
    if flow_s is not None:
        if flow_s >= 55:
            bits.append("수급 %d점" % int(round(flow_s)))
        elif flow_s <= 40:
            bits.append("수급 이탈" if not chosen else "수급은 아직 약함")
    if atr_pct:
        bits.append("ATR %.1f%%" % atr_pct)
    if news_s is not None and news_s >= 60:
        bits.append("재료 %d점" % int(round(news_s)))

    concl = {
        1: "내일 바로 반등을 노릴 자리",
        3: "1~3일 안에 반등이 붙을 자리",
        5: "3~5일 안에 저항 돌파를 시도할 자리",
        10: "5~10일 걸쳐 중기 흐름을 이어갈 자리",
    }.get(chosen, "확률이 엇갈려 조정을 지켜볼 자리")
    reason = "%s — %s입니다" % (" · ".join(bits[:5] if cnn.get("active") else bits[:4]), concl) if bits else concl + "입니다"
    return {
        "rise_window": win_label,
        "rise_days_est": days,
        "rise_reason": reason,
        "rise_tone": "up" if chosen else "wait",
        "rise_score": int(round(max(0.0, min(100.0, 50.0 + peak * 2.0)))),
        "rise_h": chosen,
    }


# --------------------------------------------------- 정량·재무 분석 (펀더멘털)
def _money_kr(v):
    """원 → '23.5조' / '1,234억' (리포트·칩용 압축 표기)."""
    if v is None:
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    sign = "-" if f < 0 else ""
    f = abs(f)
    if f >= 1e12:
        return "%s%.1f조" % (sign, f / 1e12)
    if f >= 1e8:
        return "%s%s억" % (sign, format(int(round(f / 1e8)), ","))
    return sign + format(int(round(f)), ",")


def _sgn_pct(v, dec=0):
    """+36% / -2.1% / -."""
    if v is None:
        return "-"
    return ("%+." + str(dec) + "f%%") % v


def _year_opm(y):
    """연간 행의 OPM(없으면 영업이익/매출로 계산)."""
    if not y:
        return None
    opm = y.get("op_margin")
    if opm is not None:
        return to_float(opm)
    rev, op = y.get("revenue"), y.get("op_income")
    if rev and op is not None:
        return op / rev * 100.0
    return None


def opm_trend_of(values):
    """영업이익률 추이 → '개선' / '유지' / '둔화'."""
    vals = [float(v) for v in values if v is not None]
    if len(vals) >= 3:
        if vals[-1] > vals[-2] > vals[-3]:
            return "개선"
        if vals[-1] < vals[-2] < vals[-3]:
            return "둔화"
    if len(vals) >= 2:
        d = vals[-1] - vals[-2]
        if d >= 0.5:
            return "개선"
        if d <= -0.5:
            return "둔화"
    return "유지"


def _is_fin_industry(name):
    """은행·보험·증권 등 금융업은 부채비율이 구조적으로 높아 별도 기준을 쓴다."""
    return any(k in (name or "") for k in
               ("은행", "보험", "증권", "금융", "카드", "자산운용", "캐피탈", "저축은행"))


def quant_block(fundamentals, metrics, market=None, price=None, industry=None):
    """네이버 금융 연간·분기 재무로 기업 정량 요약(quant)을 만든다.

    매출 성장(YoY·QoQ) · 영업이익률과 추이 · 부채비율·유보율·당좌비율(건전성) ·
    PER/PBR/선행 PER(밸류)을 한 블록에 담고, 리포트·칩에 쓸 1줄 요약과 리스크를
    함께 만든다. 값이 없으면 그 항목만 빠지고 예외로 리포트를 막지 않는다.
    """
    f = fundamentals or {}
    m = metrics or {}
    years = [y for y in (f.get("years") or []) if not y.get("forecast")]
    if not years:
        return None
    cur = years[-1] or {}
    prev = years[-2] if len(years) >= 2 else {}
    rev, prev_rev = cur.get("revenue"), prev.get("revenue")
    rev_yoy = pct(rev, prev_rev) if (rev and prev_rev and prev_rev > 0) else None
    op = cur.get("op_income")
    opm = _year_opm(cur)
    opm_prev = _year_opm(prev)
    opm_trend = opm_trend_of([_year_opm(y) for y in years[-3:]])

    # 최근 분기(네이버 finance/summary) — 직전분기 대비 성장과 분기 OPM
    qs = [q for q in (f.get("quarters") or [])
          if not q.get("forecast") and q.get("revenue") is not None]
    rev_qoq = pct(qs[-1]["revenue"], qs[-2]["revenue"]) if (
        len(qs) >= 2 and qs[-2].get("revenue")) else None
    rev_qyoy = (pct(qs[-1]["revenue"], qs[-5]["revenue"])
                if (len(qs) >= 5 and qs[-5].get("revenue")) else None)
    opm_q = None
    if qs and qs[-1].get("op_income") is not None and qs[-1].get("revenue"):
        opm_q = qs[-1]["op_income"] / qs[-1]["revenue"] * 100.0

    fin_ind = _is_fin_industry(industry)
    debt = to_float(cur.get("debt_ratio"))
    retain = to_float(cur.get("retained_ratio"))
    current_ratio = to_float(cur.get("current_ratio"))
    roe = to_float(cur.get("roe")) if cur.get("roe") is not None else to_float(m.get("roe"))

    warns, cauts, goods = [], [], []
    if op is not None and op <= 0:
        warns.append("영업적자")
    if debt is not None and not fin_ind:
        if debt >= 200:
            warns.append("부채 %d%%" % int(round(debt)))
        elif debt >= 100:
            cauts.append("부채 %d%%" % int(round(debt)))
        else:
            goods.append("부채 %d%%" % int(round(debt)))
    if retain is not None:
        if retain < 100:
            cauts.append("유보율 %d%%" % int(round(retain)))
        elif retain >= 300:
            goods.append("유보율 %s%%" % format(int(round(retain)), ","))
    if current_ratio is not None and current_ratio < 100:
        cauts.append("당좌비율 %d%%" % int(round(current_ratio)))
    health = "주의" if warns else ("보통" if cauts else ("양호" if goods else None))
    health_note = " · ".join((warns + cauts + goods)[:2])
    debt_grade = None
    if debt is not None and not fin_ind:
        debt_grade = "주의" if debt >= 200 else ("보통" if debt >= 100 else "양호")

    risks = []
    if op is not None and op <= 0:
        risks.append("영업적자 지속")
    if rev_yoy is not None and rev_yoy <= -3:
        risks.append("매출 %s 역성장" % _sgn_pct(rev_yoy))
    if (opm is not None and opm_prev is not None and opm_trend == "둔화"
            and opm - opm_prev <= -0.5):
        risks.append("OPM %.0f%%p 둔화" % abs(opm - opm_prev))
    if debt is not None and debt >= 200 and not fin_ind:
        risks.append("부채 부담")
    if retain is not None and retain < 50:
        risks.append("유보율 부족")
    risk_1l = " · ".join(risks[:2]) or None

    per = to_float(m.get("per"))
    pbr = to_float(m.get("pbr"))
    fwd = to_float(m.get("cns_per"))
    if fwd is None:
        fwd = to_float((f.get("forecast") or {}).get("per"))

    vbits = []
    if per and per > 0:
        vbits.append("PER %.1f배" % per)
    if fwd and fwd > 0 and (not per or abs(fwd - per) > 0.3):
        vbits.append("선행 %.1f배" % fwd)
    if pbr and pbr > 0:
        vbits.append("PBR %.1f배" % pbr)
    rel = ""
    if per and fwd and per > 0 and fwd > 0:
        if fwd <= per * 0.9:
            rel = "이익 성장 반영"
        elif fwd >= per * 1.1:
            rel = "이익 감소 우려"
        else:
            rel = "밸류 유지"
    elif roe is not None and pbr and pbr > 0:
        if roe >= 15:
            rel = "ROE %d%% 성장 프리미엄" % int(round(roe))
        elif roe < 8 and pbr >= 2:
            rel = "ROE %d%% 대비 밸류 부담" % int(round(roe))
        else:
            rel = "ROE %d%% 수준" % int(round(roe))
    val_note = " · ".join(vbits) + ((" — " + rel) if rel else "")

    bits = []
    if rev_yoy is not None:
        bits.append("매출 %s" % _sgn_pct(rev_yoy))
    elif rev_qoq is not None:
        bits.append("매출 QoQ %s" % _sgn_pct(rev_qoq))
    if op is not None and op <= 0:
        bits.append("영업적자")
    elif opm is not None:
        bits.append("OPM %.1f%%(%s)" % (opm, opm_trend))
    if debt is not None:
        bits.append(("부채 %d%%" % int(round(debt))) if fin_ind
                    else ("부채 %d%%(%s)" % (int(round(debt)), debt_grade or "-")))
    summary_1l = " · ".join(bits)

    chips = []
    if rev_yoy is not None:
        chips.append({"l": "매출", "v": _sgn_pct(rev_yoy), "s": "YoY",
                      "t": "u" if rev_yoy >= 0 else "d"})
    elif rev_qoq is not None:
        chips.append({"l": "매출", "v": _sgn_pct(rev_qoq), "s": "QoQ",
                      "t": "u" if rev_qoq >= 0 else "d"})
    if op is not None and op <= 0:
        chips.append({"l": "영업이익", "v": "적자", "s": "흑자전환 필요", "t": "d"})
    elif opm is not None:
        chips.append({"l": "OPM", "v": "%.1f%%" % opm, "s": opm_trend,
                      "t": "u" if opm_trend == "개선" else (
                          "d" if opm_trend == "둔화" else "n")})
    if debt is not None:
        chips.append({"l": "부채", "v": "%d%%" % int(round(debt)),
                      "s": "" if fin_ind else (debt_grade or ""),
                      "t": "n" if fin_ind else ("d" if debt >= 200 else "n")})
    elif retain is not None:
        chips.append({"l": "유보율", "v": "%s%%" % format(int(round(retain)), ","),
                      "s": "자본 여력", "t": "n"})
    if per and per > 0:
        chips.append({"l": "PER", "v": "%.1f배" % per,
                      "s": ("선행 %.1f배" % fwd) if (fwd and fwd > 0) else "", "t": "n"})

    return {
        "src": "네이버 금융 연간·분기",
        "fy": cur.get("title") or "",
        "rev": rev, "rev_text": _money_kr(rev * 1e8) if rev is not None else "-",
        "rev_yoy": round(rev_yoy, 1) if rev_yoy is not None else None,
        "rev_qoq": round(rev_qoq, 1) if rev_qoq is not None else None,
        "rev_qyoy": round(rev_qyoy, 1) if rev_qyoy is not None else None,
        "op": op, "op_text": _money_kr(op * 1e8) if op is not None else "-",
        "opm": round(opm, 1) if opm is not None else None,
        "opm_prev": round(opm_prev, 1) if opm_prev is not None else None,
        "opm_trend": opm_trend,
        "opm_q": round(opm_q, 1) if opm_q is not None else None,
        "debt_ratio": round(debt, 1) if debt is not None else None,
        "retained_ratio": round(retain, 1) if retain is not None else None,
        "current_ratio": round(current_ratio, 1) if current_ratio is not None else None,
        "roe": round(roe, 1) if roe is not None else None,
        "per": per, "pbr": pbr, "fwd_per": fwd,
        "health": health, "health_note": health_note,
        "val_note": val_note,
        "summary_1l": summary_1l, "risk_1l": risk_1l,
        "chips": chips[:4],
    }


# ------------------------------------------------------------------- 종합 조립
def _unified_sector(stock):
    """종목의 업종을 실전 연관 섹터(로봇·제약·바이오·2차전지 …)로 통일한다.

    sectors.py가 analyst를 쓰므로 순환 import를 피해 여기서만 지연 import한다.
    이름이 바뀔 때만 새 dict를 만들어 원본 종목 dict는 건드리지 않는다.
    """
    ind_no = stock.get("industry_no") or ""
    ind_nm = stock.get("industry_name") or ""
    try:
        import sectors as _sectors                     # noqa: PLC0415
        sec_no, sec_nm = _sectors.resolve(ind_no, stock.get("code"), ind_nm,
                                          stock.get("name") or "")
    except Exception:                                   # noqa: BLE001
        return stock
    if sec_no == ind_no and sec_nm == ind_nm:
        return stock
    out = dict(stock)
    out["industry_no"], out["industry_name"] = sec_no, sec_nm
    return out


def analyze_stock(stock, bars, metrics, fundamentals, flows, news, disclosures,
                  research, consensus, index_bars=None, regime=None,
                  weekly=None, monthly=None, yearly=None, analog=None,
                  index_closes=None, mlp=None, review_rules=None):
    """한 종목의 전체 리포트를 만든다. 없는 값은 안전하게 건너뛴다.

    배치 스캔은 60일 이상만 모으지만(퀄리티), 라이브 단일 종목은 신규상장주도
    볼 수 있게 일봉 5개부터 받는다 — 긴 지표·유사패턴·MLP는 데이터가 모자라면
    스스로 '자료 부족'으로 빠진다.
    """
    if len(bars) < 5:
        return None
    stock = _unified_sector(stock)        # 업종 46~79개 → 실전 16개 연관 섹터
    closes = [b["c"] for b in bars]
    highs = [b["h"] for b in bars]
    lows = [b["l"] for b in bars]
    vols = [b["v"] for b in bars]
    i = len(bars) - 1
    close = float(closes[i])
    prev = float(closes[i - 1]) if i > 0 else close

    series = {w: sma(closes, w) for w in MA_WINDOWS}
    ma = {w: series[w][i] for w in MA_WINDOWS}
    m_line, m_sig, m_hist = macd(closes)
    win20 = vols[max(0, i - 20):i] or [vols[i]]
    win60 = vols[max(0, i - 60):i] or [vols[i]]
    avg20 = sum(win20) / len(win20)
    avg60 = sum(win60) / len(win60)
    high60 = max(highs[max(0, i - 59):i + 1])
    low60 = min(lows[max(0, i - 59):i + 1])
    pos60 = (close - low60) / (high60 - low60) * 100.0 if high60 > low60 else 50.0

    r_val = rsi(closes)
    pivots = find_pivots(bars)
    clusters = cluster_levels(pivots, i)
    sup, res = levels_around(clusters, close)
    wave = elliott(pivots, close, bars)

    high52 = metrics.get("high52") or max(highs[max(0, i - 245):i + 1])
    low52 = metrics.get("low52") or min(lows[max(0, i - 245):i + 1])
    higher_low = False
    pl = [p for p in pivots if p["type"] == "L"][-3:]
    if len(pl) >= 2:
        higher_low = pl[-1]["price"] > pl[-2]["price"]

    tech = {
        "close": close, "ma": ma, "pos60": round(pos60, 1),
        "high60": int(high60), "low60": int(low60),
        "high52": int(high52), "low52": int(low52),
        "vol_ratio60": round(vols[i] / avg60, 2) if avg60 else 1.0,
        "vol_trend": round(avg20 / avg60, 2) if avg60 else 1.0,
        "hi52_ratio": round(close / high52, 3) if high52 else None,
        "rsi": round(r_val, 1) if r_val is not None else None,
        "macd_hist": round(m_hist[i], 1) if i < len(m_hist) else None,
        "macd_line": round(m_line[i], 1) if i < len(m_line) else None,
        "higher_low": higher_low,
        "nearest_support": sup[0]["price"] if sup else None,
    }

    # 이익 성장률 / PEG
    years = (fundamentals or {}).get("years", [])
    eps_growth = None
    per = metrics.get("per")
    if len(years) >= 2:
        cur = years[-1].get("eps")
        prev_eps = years[-2].get("eps")
        if cur and prev_eps and prev_eps > 0 and cur > 0:
            eps_growth = (cur / prev_eps - 1) * 100.0
        if eps_growth is None:
            ni_cur, ni_prev = years[-1].get("net_income"), years[-2].get("net_income")
            if ni_cur and ni_prev and ni_prev > 0:
                eps_growth = (ni_cur / ni_prev - 1) * 100.0
    if eps_growth is None and metrics.get("eps") and metrics.get("cns_eps"):
        e, ce = metrics["eps"], metrics["cns_eps"]
        if e > 0:
            eps_growth = (ce / e - 1) * 100.0
    peg = round(per / eps_growth, 2) if (per and per > 0 and eps_growth and eps_growth > 0) else None

    m = dict(metrics)
    m.update({"price": close, "eps_growth": eps_growth, "peg": peg,
              "high52": high52, "low52": low52,
              "roe": metrics.get("roe"), "op_margin": metrics.get("op_margin"),
              "debt_ratio": metrics.get("debt_ratio"),
              "cns_per": metrics.get("cns_per"), "cns_eps": metrics.get("cns_eps")})

    # 기업 정량·재무 요약(매출 성장·OPM 추이·건전성·밸류) — 리포트·칩·노트가 함께 쓴다
    quant = quant_block(fundamentals or {}, m, market=stock.get("market"), price=close,
                        industry=stock.get("industry_name") or "")

    # 정배열/이평 시세 데이터
    ma_out = {str(w): (round(ma[w], 1) if ma[w] else None) for w in MA_WINDOWS}

    # 최근 60일 고저 (신고가 판정 보조)
    tech["ma"] = ma_out

    cap_won = (stock.get("market_value") or 0) * 1e8
    buffett = score_buffett(m, fundamentals or {})
    lynch = score_lynch(m, fundamentals or {}, cap_won)
    oneil = score_oneil(m, metrics.get("flow") or _flow_summary(flows, close), tech)
    tech_score = score_tech(bars, tech, clusters)
    flow_score = score_flow(_flow_summary(flows, close))
    news_score = score_news(news, disclosures, research, consensus, close)

    # 새 지표군 · 4대 타점 · 과거 유사패턴(호출자가 넘겨 준 백테스트 결과)
    ind = extra_signals(bars, closes, tech, flows, index_closes=index_closes)
    setups = classify_setups(bars, tech, ind, wave=wave, analog=analog)
    analog_score = (analog or {}).get("score")

    fund = 0.4 * buffett["score"] + 0.35 * oneil["score"] + 0.25 * lynch["score"]
    mtf = mtf_block(bars, weekly, monthly, yearly)
    base_total = (0.20 * tech_score["score"] + 0.14 * wave["score"] + 0.24 * fund +
                  0.14 * flow_score["score"] + 0.12 * news_score["score"] +
                  0.16 * mtf["score"])
    # 다요인 평균으로 50 부근에 몰리는 분산을 복원하고, 유사패턴·신경망은 중심(45/50) 대비 가감으로 반영
    analog_adj = ((analog_score - 45.0) * 0.18) if analog_score is not None else 0.0
    MLP_WEIGHT = 0.10
    mlp_score = mlp.get("score") if mlp else None
    mlp_adj = ((mlp_score - 50.0) * 0.30) if mlp_score is not None else 0.0
    total = 50.0 + (base_total - 50.0) * 1.35 + analog_adj + mlp_adj

    # 제리 예상 상승 시점 — D+1·D+3·D+5·D+10 확률·기대수익률에 차트 타점·수급·ATR·재료를 더한다
    rise = rise_forecast({"mlp": mlp or {}, "setups": setups, "signals": ind,
                          "flow": flow_score, "news": news_score, "analog": analog})
    mlp_out = None
    if mlp:
        mlp_out = dict(mlp, weight=MLP_WEIGHT)
        mlp_out.update({k: rise[k] for k in ("rise_window", "rise_days_est", "rise_reason")
                        if rise.get(k)})
    # 한 달(20거래일) 뒤 예상 주가 — 신경망 D+20 기대수익률 + 20일 변동성 범위
    f20 = forecast_20d(close, mlp, bars=bars,
                       atr_pct=((ind.get("atr") or {}).get("pct")),
                       us=is_us_market(stock.get("market")))

    scenario = make_scenario(close, tech, wave, sup, res, consensus, total)
    rev_delta, rev_notes = 0.0, []
    if review_rules:
        try:
            import review_learner
            rev_delta, rev_notes = review_learner.apply_rules(
                bars, scenario.get("stop"), close, review_rules)
            if rev_delta:
                total = clamp(total + rev_delta)
        except Exception:                                   # noqa: BLE001
            rev_delta, rev_notes = 0.0, []
    final_score = int(round(clamp(total)))
    scenario["stance"] = grade_of(final_score)
    guide = position_guide(regime, final_score, scenario)
    levels = levels_table(sup, res, close, scenario["stop"], scenario["target1"])
    if not levels:
        levels = fallback_levels(close, tech, scenario)

    # 태그 · 한 줄 요약
    tags = []
    if abs(rev_delta) >= 1.5:
        tags.append("복기학습 %+.0f점" % rev_delta)
    if wave["phase"] in ("w3", "w2"):
        tags.append("엘리엇 " + wave["label"])
    elif wave["phase"] == "w5":
        tags.append("엘리엇 5파 말기")
    fs = flow_score["score"]
    if fs >= 65:
        st = metrics.get("flow", {}).get("streak") or 0
        tags.append(("외국인·기관 %d일 연속 순매수" % st) if st >= 2 else "외국인·기관 동반 매수")
    elif fs <= 30:
        tags.append("수급 이탈")
    best = max((("버핏", buffett["score"]), ("린치", lynch["score"]), ("오닐", oneil["score"])),
               key=lambda x: x[1])
    tags.append("%s %d점" % (best[0], best[1]))
    up = news_score.get("upside")
    if up is not None and up >= 10:
        tags.append("목표가 여력 %+.0f%%" % up)
    if tech["hi52_ratio"] and tech["hi52_ratio"] >= 0.95:
        tags.append("52주 신고가 근접")
    if setups["items"]:
        best_setup = max(setups["items"], key=lambda x: x["score"])
        if best_setup["score"] >= 60:
            tags.append("%s %d점" % (best_setup["label"], best_setup["score"]))
    if analog and (analog.get("win") or {}).get("d5") is not None and analog["win"]["d5"] >= 60:
        tags.append("유사패턴 5일 승률 %d%%" % analog["win"]["d5"])

    summary = " · ".join(tags[:3])

    comment = _comment(stock, close, wave, buffett, lynch, oneil, flow_score,
                       news_score, scenario, tech_score, mtf)
    if analog and analog.get("comment"):
        comment = comment + " 과거 유사 패턴 " + str(analog["n"]) + "건: " + analog["comment"]

    return {
        "code": stock["code"], "name": stock["name"], "market": stock.get("market"),
        "industry": stock.get("industry_name") or "",
        "industry_no": stock.get("industry_no") or "",
        "price": int(close),
        "change_pct": round((close / prev - 1) * 100.0, 2) if prev else 0.0,
        "trade_date": bars[i]["d"],
        "score": int(round(clamp(total))),
        "scores": {"total": int(round(clamp(total))), "tech": tech_score["score"],
                   "wave": wave["score"], "fund": int(round(fund)),
                   "flow": flow_score["score"], "news": news_score["score"],
                   "analog": analog_score,
                   "mlp": (int(round(mlp_score)) if mlp_score is not None else None)},
        "summary": summary, "tags": tags,
        "chart": {
            "ma": ma_out,
            "supports": sup, "resistances": res,
            "pos60": tech["pos60"], "high52": int(high52), "low52": int(low52),
            "vol_ratio": tech["vol_ratio60"], "vol_trend": tech["vol_trend"],
            "macd": tech["macd_hist"], "rsi": tech["rsi"], "verdict": tech_score["verdict"],
            "checks": tech_score["checks"], "score": tech_score["score"],
            "grade": tech_score["grade"],
        },
        "mtf": mtf,
        "wave": wave,
        "masters": {"buffett": buffett, "lynch": lynch, "oneil": oneil},
        "flow": dict(_flow_summary(flows, close), score=flow_score["score"],
                     grade=flow_score["grade"], verdict=flow_score["verdict"],
                     checks=flow_score["checks"],
                     days=[{"d": f["date"], "f": f.get("foreign"), "o": f.get("organ"),
                            "i": f.get("individual")} for f in (flows or [])[:20]]),
        "news": {"score": news_score["score"], "grade": news_score["grade"],
                 "verdict": news_score["verdict"], "words": news_score["words"],
                 "hit_pos": sorted(set(news_score["hits"]["pos"])),
                 "hit_neg": sorted(set(news_score["hits"]["neg"])),
                 "items": (news or [])[:8], "disclosures": (disclosures or [])[:5],
                 "research": (research or [])[:5], "consensus": consensus},
        "scenario": scenario,
        "signals": ind,
        "setups": setups,
        "analog": analog,
        "rise": (rise or None),
        "mlp": mlp_out,
        "forecast_20d": f20,
        **forecast_flat(f20),
        "review_adj": ({"delta": rev_delta, "notes": rev_notes} if rev_notes else None),
        "risk": {"guide": guide, "levels": levels},
        "quant": quant,
        "comment": comment,
    }


def _flow_summary(flows, close):
    flows = flows or []
    fnet = sum(int(f.get("foreign") or 0) for f in flows[:20])
    onet = sum(int(f.get("organ") or 0) for f in flows[:20])
    vol = sum(int(f.get("volume") or 0) for f in flows[:20])
    swift = 0
    for f in flows:
        if (int(f.get("foreign") or 0) + int(f.get("organ") or 0)) > 0:
            swift += 1
        else:
            break
    fr = flows[0].get("foreign_rate") if flows else None
    fr_prev = flows[-1].get("foreign_rate") if flows else None
    return {
        "foreign_net20": fnet, "organ_net20": onet,
        "avg_volume20": (vol / len(flows[:20])) if flows else 0,
        "streak": swift,
        "foreign_rate": fr,
        "foreign_rate_change": (round(fr - fr_prev, 2)
                                if (fr is not None and fr_prev is not None) else None),
    }


def _comment(stock, close, wave, buffett, lynch, oneil, flow, news, sc, tech, mtf=None):
    best = max((("버핏", buffett["score"]), ("린치", lynch["score"]),
                ("오닐", oneil["score"])), key=lambda x: x[1])
    bits = []
    bits.append("%s 현재 %s원, %s 구간입니다." % (
        josa(stock["name"], "은는"), format(int(close), ","), wave["label"]))
    if mtf:
        bits.append("일·주·월·년봉 종합은 %d점으로 %s입니다." % (
            mtf["score"], mtf["grade"]))
    bits.append("차트는 %d점(%s)으로 %s" % (tech["score"], tech["grade"], tech["verdict"]))
    bits.append("대가 기법은 버핏 %d · 린치 %d · 오닐 %d점이고 가장 강한 축은 %s %d점입니다." % (
        buffett["score"], lynch["score"], oneil["score"], best[0], best[1]))
    bits.append("수급은 " + flow["verdict"])
    if news.get("words"):
        bits.append("뉴스·공시는 " + news["words"] + "입니다.")
    bits.append("매수 구간 %s~%s원, 목표 %s원(기대 %+.1f%%), 손절 %s원, 손익비 %.2f로 지금은 '%s' 의견입니다." % (
        format(sc["buy_lo"], ","), format(sc["buy_hi"], ","), format(sc["target1"], ","),
        sc["expected_return"], format(sc["stop"], ","), sc["rr"], sc["stance"]))
    return " ".join(bits)


# ----------------------------------------- 종합 판단 · 단기/중장기 목표가 노트
def is_us_market(market):
    """시장 이름이 한글(코스피·코스닥)이 아니면 미국 시장으로 보고 달러로 표기한다."""
    m = (market or "").strip()
    return bool(m) and all(ord(ch) < 128 for ch in m)


def _target_money(v, us):
    """목표가 표기: 한국은 원화 정수, 미국은 달러 소수 2자리(1달러 미만 4자리)."""
    if v is None:
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    if us:
        return ("$" + format(f, ",.2f")) if abs(f) >= 1 else ("$" + format(f, ",.4f"))
    return format(int(round(f)), ",") + "원"


# ----------------------------------------- 한 달(20거래일) 뒤 예상 주가
FORECAST_HORIZON = "20거래일(약 1개월)"
FORECAST_NOTICE = "과거 차트·수급 패턴 기반 통계적 기대가(참고용)"


def _forecast_band_pct(bars=None, atr_pct=None):
    """20거래일 예상 범위의 한쪽 폭(%) — 최근 20일 일간수익률 표준편차(또는 ATR) 기준.

    σ20 = 일간 변동성 × √20. 일봉이 있으면 종가 일간수익률 표준편차를 쓰고, 없으면
    ATR%를 일간 변동성 대용으로 쓴다. 너무 좁거나 넓지 않게 3~40%로 자른다.
    """
    daily = None
    if bars and len(bars) >= 6:
        cs = [float(b.get("c") or 0) for b in bars[-21:]]
        rs = [(cs[i] / cs[i - 1] - 1.0) for i in range(1, len(cs)) if cs[i - 1] > 0]
        if len(rs) >= 5:
            m = sum(rs) / len(rs)
            v = sum((x - m) ** 2 for x in rs) / (len(rs) - 1)
            daily = v ** 0.5
    try:
        ap = float(atr_pct) / 100.0 if atr_pct is not None else None
    except (TypeError, ValueError):
        ap = None
    if ap and ap > 0:
        daily = max(daily or 0.0, ap * 0.7)
    if not daily or daily <= 0:
        return 8.0
    band = daily * (20.0 ** 0.5) * 100.0
    return max(3.0, min(40.0, band))


def forecast_20d(price, mlp, bars=None, atr_pct=None, us=None):
    """한 달(20거래일) 뒤 예상 주가 — 신경망 D+20 기대수익률·상승확률 + 변동성 범위.

    반환: {"horizon","price","ret","low","high","band_pct","prob","base_price",
           "basis","notice"} / 예측 불가면 None.
      · price = 현재가 × (1 + ret_d20/100) — 한국 정수 원 · 미국 소수 2자리 달러
      · low/high = 현재가 × (1 + (ret_d20 ∓ band_pct)/100) — 20일 변동성(√20) 범위
      · prob = prob_d20 (%)
    """
    try:
        px = float(price or 0)
    except (TypeError, ValueError):
        px = 0.0
    if px <= 0 or not mlp:
        return None
    try:
        ret = float(mlp.get("ret_d20"))
    except (TypeError, ValueError):
        return None
    if ret != ret:                       # NaN
        return None
    ret = max(-40.0, min(40.0, ret))
    try:
        prob = (int(round(float(mlp.get("prob_d20"))))
                if mlp.get("prob_d20") is not None else None)
    except (TypeError, ValueError):
        prob = None
    band = _forecast_band_pct(bars, atr_pct)
    if us is None:
        us = False
    if us:
        def rf(x):
            return round(float(x), 2)
        floor = 0.01
    else:
        def rf(x):
            return int(tick_round(float(x)))
        floor = 1
    pred = px * (1.0 + ret / 100.0)
    low = px * (1.0 + (ret - band) / 100.0)
    high = px * (1.0 + (ret + band) / 100.0)
    return {
        "horizon": FORECAST_HORIZON,
        "base_price": (round(px, 2) if us else int(round(px))),
        "price": rf(max(pred, floor)),
        "ret": round(ret, 2),
        "low": rf(max(low, floor)),
        "high": rf(max(high, floor)),
        "band_pct": round(band, 1),
        "prob": prob,
        "basis": "신경망 D+20 기대수익률·20일 변동성(√20)",
        "notice": FORECAST_NOTICE,
    }


def forecast_flat(f20):
    """리포트 최상위에 펼쳐 넣는 한 달 뒤 예상가 필드 5개."""
    f = f20 or {}
    return {
        "pred_20d_price": f.get("price"),
        "pred_20d_ret": f.get("ret"),
        "pred_20d_low": f.get("low"),
        "pred_20d_high": f.get("high"),
        "prob_d20": f.get("prob"),
    }


def compute_day_target(a):
    """⚡ 당일 단타(당일 장중) 목표가와 타이트한 당일 손절가.

    ATR(변동성)·VWAP·단기 피봇 저항·거래량 모멘텀·수급을 함께 보고 현재가 대비
    +2.0~+4.5% 목표와 -1.5~-2.5% 손절을 계산한다. 저장된 리포트(dict a)만 쓴다.
    반환: {"label","horizon","price","pct","stop","stop_pct","rr","basis",
          "basis_items","basis_brief","tag","from_now"} 또는 {}
    """
    a = a or {}
    try:
        close = float(a.get("price") or 0)
    except (TypeError, ValueError):
        close = 0.0
    if close <= 0:
        return {}
    us = is_us_market(a.get("market"))
    sig = a.get("signals") or {}
    chart = a.get("chart") or {}
    flow = a.get("flow") or {}
    scores = a.get("scores") or {}
    setup = (a.get("setups") or {}).get("scores") or {}

    def numv(v, d=0.0):
        try:
            f = float(v)
            return f if f == f else d
        except (TypeError, ValueError):
            return d

    def fm(v):
        return _target_money(v, us)

    def mp(v, mode="nearest"):
        if v is None:
            return None
        return tick_round(float(v), mode) if us else int(tick_round(float(v), mode))

    atrp = max(0.6, numv((sig.get("atr") or {}).get("pct"), 2.0))
    flow_s = numv(scores.get("flow"), numv(flow.get("score"), 50.0))
    brk = numv(setup.get("breakout"))
    prr = numv(setup.get("pre_rally"))
    momentum = max(brk, prr)
    vwap = sig.get("vwap") or {}
    vwap_above = bool(vwap.get("above"))
    vol_ratio = numv(chart.get("vol_ratio"), 1.0) or 1.0

    # ---- 목표 %: ATR로 기본 폭을 잡고 거래량·타점·수급 모멘텀으로 가감
    tgt_pct = 1.55 + 0.42 * atrp
    if vol_ratio >= 1.4:
        tgt_pct += 0.40
    elif vol_ratio >= 1.15:
        tgt_pct += 0.20
    elif vol_ratio <= 0.75:
        tgt_pct -= 0.30
    if momentum >= 68:
        tgt_pct += 0.35
    elif momentum >= 50:
        tgt_pct += 0.18
    if flow_s >= 70:
        tgt_pct += 0.25
    elif flow_s <= 45:
        tgt_pct -= 0.20
    tgt_pct += 0.15 if vwap_above else -0.10

    # 단기 피봇 저항이 당일 목표 범위 안이면 그 직전에서 익절한다
    pivot = None
    for r in chart.get("resistances") or []:
        p = numv(r.get("price"))
        if close * 1.015 < p <= close * 1.06:
            pivot = p if pivot is None else min(pivot, p)
    pivot_used = False
    if pivot:
        cap_pct = (pivot / close - 1) * 100.0 - 0.15
        if cap_pct >= 2.0:
            tgt_pct = min(tgt_pct, cap_pct)
            pivot_used = True
    tgt_pct = max(2.0, min(4.5, tgt_pct))

    # ---- 손절 %: ATR의 절반 남짓 + 완충, 단기 지지선이 가까우면 그 아래로
    stop_pct = -(0.55 * atrp + 0.60)
    sup = None
    for s in chart.get("supports") or []:
        p = numv(s.get("price"))
        if close * 0.972 <= p < close * 0.986:
            sup = p if sup is None else max(sup, p)
    if sup:
        stop_pct = (sup / close - 1) * 100.0 - 0.25
    stop_pct = max(-2.5, min(-1.5, stop_pct))

    def _in(v, lo, hi):
        p = (v / close - 1) * 100.0
        return lo - 1e-9 <= p <= hi + 1e-9

    day_val = mp(close * (1 + tgt_pct / 100.0))
    stop_val = mp(close * (1 + stop_pct / 100.0))
    # 호가 단위 반올림 뒤에도 약속한 범위(+2.0~4.5% · -1.5~-2.5%)를 지킨다
    if not _in(day_val, 2.0, 4.5):
        day_val = (mp(close * 1.02, "up") if day_val / close < 1.02
                   else mp(close * 1.045, "down"))
        if not _in(day_val, 2.0, 4.5):      # 호가 폭이 넓어 경계에도 못 들어가는 종목
            day_val = round(close * 1.03, 2) if us else int(round(close * 1.03))
    if not _in(stop_val, -2.5, -1.5):
        stop_val = (mp(close * 0.985, "down") if stop_val / close > 0.985
                    else mp(close * 0.975, "up"))
        if not _in(stop_val, -2.5, -1.5):
            stop_val = round(close * 0.98, 2) if us else int(round(close * 0.98))
    day_pct = round((day_val / close - 1) * 100.0, 1)
    stop_p = round((stop_val / close - 1) * 100.0, 1)
    rr = round(day_pct / abs(stop_p), 2) if stop_p else None

    items = ["ATR %.1f%% 변동성" % atrp]
    if pivot_used:
        items.append("피봇 저항 %s 직전 익절" % fm(pivot))
    elif pivot:
        items.append("피봇 저항 %s 돌파 전제" % fm(pivot))
    if vol_ratio >= 1.15:
        items.append("거래량 20일 평균 %.1f배" % vol_ratio)
    elif vol_ratio <= 0.75:
        items.append("거래량 20일 평균 %.1f배로 고갈" % vol_ratio)
    if momentum >= 50:
        items.append("%s %d점" % ("돌파" if brk >= prr else "상승 직전", int(round(momentum))))
    if flow_s >= 55:
        items.append("수급 %d점" % int(round(flow_s)))
    items.append("VWAP " + ("위" if vwap_above else "아래"))

    kws = ["ATR 변동성"]
    if pivot_used:
        kws.append("피봇 저항")
    if vol_ratio >= 1.15:
        kws.append("거래량 모멘텀")
    if momentum >= 50:
        kws.append("타점")
    if flow_s >= 55:
        kws.append("수급")
    brief = "·".join(kws) + " 종합"

    tags = []
    if momentum >= 55:
        tags.append("돌파" if brk >= prr else "상승직전")
    if flow_s >= 60:
        tags.append("수급")
    if vol_ratio >= 1.3:
        tags.append("거래량")
    if atrp >= 3.5:
        tags.append("고변동")
    tag = "+".join(tags[:2]) or ("변동성 %.1f%%" % atrp)

    return {
        "label": "⚡ 당일 단타", "horizon": "당일",
        "price": day_val, "pct": day_pct,
        "stop": stop_val, "stop_pct": stop_p,
        "rr": rr,
        "basis": " · ".join(items[:3]), "basis_items": items,
        "basis_brief": brief, "tag": tag,
        "from_now": day_pct,
    }


NOTE_DISC_NOISE = ("주식선물", "가격제한폭", "시장조성", "유동성공급", "주주명부",
                   "사업보고서", "분기보고서", "반기보고서", "증권신고서", "투자설명서",
                   "조회공시", "풍문", "권리락", "의결권", "주식매수선택권", "기업설명회")
NOTE_DISC_MAP = (
    (("단일판매", "공급계약", "수주", "납품"), "수주·공급계약 공시"),
    (("자사주", "소각"), "자사주 매입·소각"),
    (("배당",), "배당 공시"),
    (("증설", "신설", "공장"), "증설·투자 공시"),
    (("합병", "분할", "인수", "매각"), "지배구조 공시"),
    (("특허", "승인", "허가", "임상"), "기술·승인 공시"),
    (("최대주주", "지분"), "지분 변동 공시"),
    (("흑자", "영업이익", "매출", "실적"), "실적 공시"),
    (("협약", "MOU", "제휴"), "제휴·협약"),
)
NOTE_THEMES = (
    ("AI", ("AI", "인공지능", "생성형", "LLM", "데이터센터", "클라우드", "보안")),
    ("반도체", ("반도체", "HBM", "D램", "파운드리", "메모리", "웨이퍼", "칩")),
    ("수주", ("수주", "공급계약", "단일판매", "납품", "수혜")),
    ("로봇", ("로봇", "자동화", "휴머노이드")),
    ("방산", ("방산", "국방", "미사일", "함정")),
    ("조선", ("조선", "선박", "LNG선")),
    ("원전", ("원전", "원자력", "SMR", "송전", "전력망", "변압기")),
    ("2차전지", ("2차전지", "배터리", "양극재", "음극재", "전고체")),
    ("바이오", ("바이오", "신약", "임상", "헬스케어", "의료기기", "제약")),
    ("주주환원", ("자사주", "소각", "배당", "주주환원")),
    ("실적", ("실적", "어닝", "영업이익", "흑자", "턴어라운드", "수익성", "이익")),
    ("성장", ("성장", "확장", "다변화", "신사업", "증설", "모멘텀")),
)
NOTE_NEG_GENERIC = ("우려", "주의", "리스크", "변동성", "부담", "논란", "risk", "concern")
NOTE_US_KO = {
    "beat": "실적 상회", "beats": "실적 상회", "growth": "성장", "deal": "계약·인수",
    "upgrade": "투자의견 상향", "upgrades": "투자의견 상향", "record": "사상 최대",
    "surge": "급등", "jump": "급등", "rally": "반등", "profit": "이익 개선",
    "buyback": "자사주 매입", "dividend": "배당", "approval": "승인", "contract": "계약",
    "partnership": "제휴", "ai": "AI", "chip": "반도체", "chips": "반도체",
    "raises": "목표가 상향", "raise": "목표가 상향", "wins": "수주", "forecast": "전망",
    "earnings": "실적", "revenue": "매출", "margin": "마진", "expansion": "확장",
    "loss": "손실", "miss": "실적 하회", "sinks": "급락", "falls": "하락",
    "lawsuit": "소송", "probe": "조사", "cut": "감축", "layoffs": "감원",
    "slump": "급락", "bearish": "약세론", "plunge": "급락", "drop": "하락",
    "warn": "경고", "downgrade": "투자의견 하향", "weak": "약세", "selloff": "매도세",
}


def _nv(v, d=0.0):
    try:
        f = float(v)
        return f if f == f else d
    except (TypeError, ValueError):
        return d


def _themes(text, limit=2):
    out = []
    t = str(text or "")
    for label, keys in NOTE_THEMES:
        if label in out:
            continue
        if any(k.lower() in t.lower() for k in keys):
            out.append(label)
        if len(out) >= limit:
            break
    return out


def _clean_title(s, lim=30):
    """리포트·기사 제목을 자를 때는 단어 경계에서 끊어 읽기 좋게 만든다."""
    s = " ".join(str(s or "").split())
    if len(s) > lim:
        cut = s[:lim - 1].rstrip()
        sp = cut.rfind(" ")
        if sp >= int(lim * 0.55):
            cut = cut[:sp].rstrip(" ,·ㆍ-")
        s = cut + "…"
    return s


def _disc_label(title):
    t = str(title or "")
    for keys, label in NOTE_DISC_MAP:
        if any(k in t for k in keys):
            return label
    return ""


def _first_disc(discs, trade_date=None):
    """의미 있는 최근 공시 하나 — 잡음(주식선물·가격제한폭)과 오래된 공시는 건너뛴다."""
    import datetime as _dt
    try:
        base = _dt.date.fromisoformat(str(trade_date)[:10]) if trade_date else None
    except ValueError:
        base = None
    for d in discs or []:
        t = str(d.get("title") or "")
        if not t or any(k in t for k in NOTE_DISC_NOISE):
            continue
        label = _disc_label(t)
        if not label:
            continue
        dt = str(d.get("dt") or "")
        md = ""
        if len(dt) >= 10 and dt[4] == "-":
            try:
                md = "%d/%d" % (int(dt[5:7]), int(dt[8:10]))
                if base:
                    age = (base - _dt.date.fromisoformat(dt[:10])).days
                    if age > 45:
                        continue
            except ValueError:
                md = ""
        return md, label
    return None


def _first_research(res_list):
    """증권가 리포트 중 테마가 읽히는 제목을 먼저 고른다."""
    items = [(str(r.get("title") or "").strip(), str(r.get("broker") or "").strip())
             for r in (res_list or []) if str(r.get("title") or "").strip()]
    if not items:
        return None
    for t, b in items:
        if _themes(t, 1):
            return t, b
    return items[0]


def _flow_weak(us, flow):
    if us:
        b, s = _nv(flow.get("buy_vol20")), _nv(flow.get("sell_vol20"))
        if b and s:
            return (b / s) <= 0.88
        return _nv(flow.get("score"), 50.0) <= 40
    f20, o20 = _nv(flow.get("foreign_net20")), _nv(flow.get("organ_net20"))
    if f20 or o20:
        return f20 <= 0 and o20 <= 0
    return _nv(flow.get("score"), 50.0) <= 40


def _flow_strong(us, flow):
    if us:
        b, s = _nv(flow.get("buy_vol20")), _nv(flow.get("sell_vol20"))
        if b and s:
            return (b / s) >= 1.12
        return _nv(flow.get("score"), 50.0) >= 65
    f20, o20 = _nv(flow.get("foreign_net20")), _nv(flow.get("organ_net20"))
    if f20 or o20:
        return f20 > 0 and o20 > 0
    return _nv(flow.get("score"), 50.0) >= 65


def _rot(items, seed, n):
    """실제로 확인된 근거 중 n개를 종목마다 다른 조합으로 골라 문장이 반복되지 않게 한다."""
    if not items:
        return []
    off = sum(ord(ch) for ch in str(seed or "")) % len(items)
    out = [items[off]]
    i = off + 1
    while len(out) < min(n, len(items)):
        out.append(items[i % len(items)])
        i += 1
    return out


def analyst_note_paras(c):
    """종목 리포트 3문단 — 칩 숫자를 옮겨 적지 않고 실제 근거로 해석해 짧게 쓴다.

    1) 투자의견 + 현재가·밴드 위치 + 밸류·실적/수급 1줄 판단
    2) 공시·증권가 리포트·뉴스 모멘텀(왜 주목받는지) + 그 종목에 실제로 걸린 리스크
    3) 투자의견과 같은 방향의 단기·중장기 전략 + 스윙·중장기 목표가·손절가
    """
    us = bool(c.get("us"))
    name = str(c.get("name") or "")
    industry = str(c.get("industry") or "")
    close = _nv(c.get("close"))
    score = _nv(c.get("score"), 50.0)
    fm = c["fm"]
    q = c.get("q") or {}
    news = c.get("news") or {}
    flow = c.get("flow") or {}
    chart = c.get("chart") or {}
    analog = c.get("analog") or {}
    mtf = c.get("mtf") or {}
    masters = c.get("masters") or {}
    rise = c.get("rise") or {}
    rating = str(c.get("rating") or "")
    buy_lo, buy_hi = c.get("buy_lo"), c.get("buy_hi")
    stop = c.get("stop")
    short_val, short_pct = c.get("short_val"), _nv(c.get("short_pct"))
    mid_val, mid_pct = c.get("mid_val"), _nv(c.get("mid_pct"))
    ct = _nv(c.get("ct"))
    rsi = _nv(c.get("rsi"), 50.0)
    reduce = score < 45
    hold = 45 <= score < 58
    buy = score >= 68

    # ---------------------------------------------------- 재무 해석 (숫자 나열 대신)
    per = _nv(q.get("per"))
    fwd = _nv(q.get("fwd_per"))
    pbr = _nv(q.get("pbr"))
    roe = _nv(q.get("roe"))
    op = q.get("op")
    rev_yoy = q.get("rev_yoy")
    opm = q.get("opm")
    opm_prev = q.get("opm_prev")
    opm_trend = str(q.get("opm_trend") or "")
    debt = _nv(q.get("debt_ratio"))
    retain = _nv(q.get("retained_ratio"))
    inv_yoy = _nv(q.get("inv_yoy"), None)
    ar_yoy = _nv(q.get("ar_yoy"), None)
    fcf = _nv(q.get("fcf"), None)

    deficit = (op is not None and _nv(op) <= 0)
    if deficit:
        earn_c = ("외형 성장·영업적자" if _nv(rev_yoy, -99) >= 5 else "영업적자 지속")
    elif _nv(rev_yoy, 0) >= 12 and opm_trend == "개선":
        earn_c = "성장·수익성 개선"
    elif _nv(rev_yoy, 0) >= 12:
        earn_c = "두 자릿수 성장"
    elif _nv(rev_yoy, 0) >= 4 and opm_trend == "개선":
        earn_c = "완만한 성장·수익성 개선"
    elif _nv(rev_yoy, 0) >= 4:
        earn_c = "완만한 성장"
    elif rev_yoy is not None and _nv(rev_yoy) <= -3:
        earn_c = "매출 역성장"
    elif opm_trend == "개선":
        earn_c = "수익성 개선"
    elif opm_trend == "둔화":
        earn_c = "수익성 둔화"
    else:
        earn_c = "실적 제자리"

    hi_per = 45.0 if us else 30.0
    val_c = ""
    val_bad = False
    if per > 0 and fwd > 0:
        if fwd <= per * 0.92:
            val_c = "선행 PER %.0f배" % fwd
        elif fwd >= per * 1.08:
            val_c, val_bad = "선행 PER 부담", True
        elif per >= hi_per:
            val_c, val_bad = "고평가 부담", True
        else:
            val_c = "밸류 부담 제한"
    elif per > 0:
        if per >= hi_per:
            val_c, val_bad = "고평가 부담", True
        elif per <= (12.0 if us else 7.0):
            val_c = "저평가"
        else:
            val_c = "무난한 밸류"
    elif pbr > 0 and roe > 0:
        val_c = ("ROE %d%% 뒷받침" % int(round(roe))) if roe >= 12 else ""

    if _flow_strong(us, flow):
        flow_c = "매수 거래대금 우위" if us else "외국인·기관 매수세"
    elif _flow_weak(us, flow):
        flow_c = "매수 거래대금 열위" if us else "외국인·기관 이탈"
    else:
        flow_c = "중립 수급"

    # ---------------------------------------------------- 1문단: 투자의견 + 위치 + 판단
    if buy_hi and close > buy_hi:
        pos_v = "밴드 상단 +%.1f%% 위" % ((close / buy_hi - 1) * 100.0)
    elif buy_lo and close < buy_lo:
        pos_v = "밴드 하단 %.1f%% 아래" % ((close / buy_lo - 1) * 100.0)
    elif buy_lo and buy_hi:
        pos_v = "밴드 안"
    else:
        pos_v = ""

    head = "%s%s" % (fm(close), "는" if us else "은")
    head += (" " + pos_v + " —") if pos_v else " —"

    if buy:
        weak = deficit or (rev_yoy is not None and _nv(rev_yoy) <= -3) or val_bad
        tail = ("실적 확인이 필요한 매수(BUY) 관점입니다" if weak
                else "중장기 우상향 근거가 유효해 매수(BUY) 관점입니다")
        if val_c and not val_bad:
            body = "%s에 %s, %s" % (earn_c, val_c, tail)
        else:
            body = "%s%s %s, %s" % (
                earn_c, josa(earn_c, ("이지만", "지만"))[len(earn_c):], val_c or flow_c, tail)
    elif score >= 58:
        if _flow_strong(us, flow):
            body = "%s에 %s, 분할 매수로 접근할 구간입니다" % (earn_c, flow_c)
        else:
            body = "%s%s %s%s 확인 후 분할 매수가 맞습니다" % (
                earn_c, josa(earn_c, ("이지만", "지만"))[len(earn_c):],
                flow_c, josa(flow_c, ("이라", "라"))[len(flow_c):])
    elif hold:
        cons_c = "·".join((["밸류 부담"] if val_bad else []) + [flow_c])
        body = "%s%s %s%s 관망이 낫습니다" % (
            earn_c, josa(earn_c, ("이지만", "지만"))[len(earn_c):],
            cons_c, josa(cons_c, ("이라", "라"))[len(cons_c):])
    else:
        why = []
        if deficit:
            why.append("영업적자")
        elif rev_yoy is not None and _nv(rev_yoy) <= -3:
            why.append("매출 역성장")
        if opm_trend == "둔화":
            why.append("수익성 둔화")
        if _flow_weak(us, flow):
            why.append("수급 이탈" if not us else "수급 열위")
        if val_bad:
            why.append("고평가 부담")
        if rsi >= 70:
            why.append("단기 과열")
        if ct and ct <= close * 1.02:
            why.append("목표가 하회")
        if _nv(chart.get("vol_ratio"), 1.0) < 0.8:
            why.append("거래량 부족")
        if not why:
            why.append("차트 약세")
        why_v = "·".join([why[0]] + _rot(why[1:], c.get("code"), 1)) if len(why) > 1 else why[0]
        body = "%s%s 신규 진입은 보류하고 비중을 줄일 구간입니다" % (
            why_v, josa(why_v, ("으로", "로"))[len(why_v):])
    p1 = "%s %s." % (head, body)

    # ---------------------------------------------------- 2문단: 모멘텀 + 실제 리스크
    res = _first_research(news.get("research"))
    disc = _first_disc(news.get("disclosures"), c.get("trade_date"))
    hit_pos = [str(x).strip() for x in (news.get("hit_pos") or []) if str(x).strip()]

    cat = ""
    if not us and res:
        t, b = res
        themes = _themes(t)
        lead = ("%s '%s' 리포트" % (b, _clean_title(t, 18)) if b
                else "'%s' 리포트" % _clean_title(t, 20))
        if disc:
            md, label = disc
            extra = ("%s %s" % (md, label)) if md else label
            if len(lead) + len(extra) <= 34:
                lead += "·" + extra
                themes = themes or _themes(label)
        cat = "%s가 %s 모멘텀을 뒷받침합니다." % (
            lead, "·".join(themes) if themes else "재평가")
    elif not us and disc:
        md, label = disc
        themes = _themes(label)
        cat = "%s %s가 %s 재료로 작용했습니다." % (
            md, label, "·".join(themes) if themes else "단기")
    if not cat and hit_pos:
        if us:
            pos_ko = []
            for k in hit_pos[:4]:
                for ko in NOTE_US_KO.get(k.lower(), "").split("·"):
                    if ko and ko not in pos_ko:
                        pos_ko.append(ko)
            kw = "·".join(pos_ko[:2])
            themes = [t for t in _themes(" ".join(pos_ko))
                      if not any(t in k or k in t for k in pos_ko)]
            if not pos_ko:
                cat = "외신 키워드만으로는 모멘텀을 특정하기 어려운 구간입니다."
            elif _nv(news.get("score"), 50.0) <= 38:
                cat = "외신 %s 보도는 악재성 기사와 엇갈립니다." % kw
            elif themes:
                cat = "외신 %s 보도로 %s 재료가 붙었습니다." % (kw, "·".join(themes[:2]))
            else:
                cat = (_rot((
                    "외신 %s 보도로 뉴스 톤이 살아났습니다",
                    "외신 %s 키워드가 잡히며 재료가 붙었습니다",
                    "외신 %s 기사가 이어지며 관심이 옮겨붙었습니다",
                ), c.get("code"), 1)[0]) % kw + "."
        else:
            pick = None
            for it in (news.get("items") or [])[:10]:
                t = str(it.get("title") or "").strip()
                if not t or (name and name not in t):
                    continue
                if any(k.lower() in t.lower() for k in hit_pos) or _themes(t, 1):
                    pick = t
                    break
            if pick:
                themes = _themes(pick) or [_clean_title("·".join(hit_pos[:2]), 16)]
                cat = "'%s' 보도로 %s 관심이 붙었습니다." % (
                    _clean_title(pick, 26), "·".join(themes))
            else:
                ko = []
                for k in hit_pos[:3]:
                    v = NOTE_US_KO.get(k.lower(), k)
                    if v and v not in ko:
                        ko.append(v)
                kw = "·".join(ko[:2]) or "재료"
                themes = [t for t in _themes(kw) if t not in ko]
                if themes:
                    cat = "%s 보도로 %s 재료가 붙었습니다." % (kw, "·".join(themes[:2]))
                else:
                    cat = "%s 관련 보도가 이어지며 뉴스 톤이 살아났습니다." % kw
    if not cat:
        su_k, su_v = c.get("su_best_k") or "", _nv(c.get("su_best_v"))
        an_n = int(_nv(analog.get("n")))
        an_d = _nv((analog.get("median") or {}).get("d20"), None)
        if su_v >= 62:
            cat = "%s 타점이 %d점인 차트 자리입니다." % (su_k, int(round(su_v)))
        elif an_n and an_d is not None and an_d >= 2.0:
            cat = "유사 패턴 %d건의 D+20 중앙 %+.1f%%가 상승 우위입니다." % (an_n, an_d)
        else:
            cat = "공시·리포트 없이 차트와 수급만으로 움직이는 구간입니다."

    risks = []
    if deficit:
        risks.append("영업적자 지속")
    if rev_yoy is not None and _nv(rev_yoy) <= -3:
        risks.append("매출 역성장")
    if (opm_trend == "둔화" and opm is not None and opm_prev is not None
            and _nv(opm) - _nv(opm_prev) <= -0.5):
        risks.append("수익성 둔화")
    if inv_yoy is not None and rev_yoy is not None and _nv(inv_yoy) - _nv(rev_yoy) >= 40:
        risks.append("재고 급증")
    if ar_yoy is not None and rev_yoy is not None and _nv(ar_yoy) - _nv(rev_yoy) >= 20:
        risks.append("매출채권 급증")
    if fcf is not None and fcf < 0:
        risks.append("현금흐름 마이너스")
    if debt >= 200 and "금융" not in industry and not us:
        risks.append("부채비율")
    if retain and retain < 50:
        risks.append("얇은 자본 여력")
    if _flow_weak(us, flow):
        risks.append("매도 거래대금 우위" if us else "외국인·기관 순매도")
    if rsi >= 72:
        risks.append("RSI %.0f의 단기 과열" % rsi)
    if per > 0 and per >= hi_per and not (fwd > 0 and fwd <= per * 0.92):
        risks.append("이익 대비 앞선 주가")
    if ct and ct <= close * 1.02:
        risks.append("증권가 목표가 하회")
    vres_n = len([p for p in (chart.get("resistances") or [])
                  if close * 1.02 < _nv(p.get("price")) <= short_val * 1.02])

    if risks:
        risk_txt = "다만 %s 부담이 있습니다." % "·".join(
            [risks[0]] + _rot(risks[1:], c.get("code"), 1))
    elif vres_n >= 2:
        risk_txt = "목표가까지 저항 %d곳이 남습니다." % vres_n
    else:
        neg = [str(x).strip() for x in (news.get("hit_neg") or [])
               if str(x).strip() not in NOTE_NEG_GENERIC]
        vr = _nv(chart.get("vol_ratio"), 1.0)
        if neg:
            risk_txt = "다만 %s 관련 악재성 보도는 경계 요인입니다." % _clean_title(
                ", ".join(NOTE_US_KO.get(x.lower(), x) for x in neg[:2]), 16)
        elif vr and vr < 0.8:
            risk_txt = "거래량이 60일 평균을 밑돌아 돌파 확인이 필요합니다."
        else:
            risk_txt = "목표가까지 거래량 동반이 필요합니다."
    p2 = "%s %s" % (cat, risk_txt)

    # ---------------------------------------------------- 3문단: 단기·중장기 전략
    su_k, su_v = c.get("su_best_k") or "", _nv(c.get("su_best_v"))
    mtf_s = _nv(mtf.get("score"), 50.0)
    ms = [_nv((masters.get(k) or {}).get("score")) for k in ("buffett", "lynch", "oneil")]
    ms = [x for x in ms if x > 0]
    mavg = (sum(ms) / len(ms)) if ms else 0.0
    day = c.get("day") or {}
    rw = str(rise.get("rise_window") or "")
    rw_near = bool(rw) and str(rise.get("rise_tone") or "") != "wait"

    if _flow_strong(us, flow):
        st = int(_nv(flow.get("streak")))
        short_ev = ("매수 거래대금 우위" if us
                    else ("외국인·기관 %d일 연속 매수" % st if st >= 2
                          else "외국인·기관 동반 매수"))
    elif su_v >= 60:
        short_ev = "%s %d점" % (su_k, int(round(su_v)))
    elif day.get("price"):
        short_ev = "당일 변동성"
    elif rw_near:
        short_ev = "상승 시점(%s)" % rw
    else:
        short_ev = "차트 자리"

    long_ev = ""
    if not us and res:
        lth = _themes(res[0], 1)
        if lth:
            long_ev = "증권가 %s 스토리" % lth[0]
    if not long_ev and ct > close * 1.05:
        long_ev = "증권가 목표가 여력"
    if not long_ev and mtf_s >= 68:
        long_ev = "주·월봉 정합성 %d점" % int(round(mtf_s))
    if not long_ev and mavg >= 58:
        long_ev = "대가 평균 %d점" % int(round(mavg))
    if not long_ev and c.get("q_long"):
        long_ev = "실적 개선"
    if not long_ev:
        long_ev = "실적"

    nums = "스윙 %s(+%.1f%%)·중장기 %s(+%.1f%%)·손절 %s" % (
        fm(short_val), short_pct, fm(mid_val), mid_pct, fm(stop))
    if reduce:
        p3 = ("반등하면 %s(+%.1f%%) 부근 비중 축소, %s 이탈이면 손절, "
              "중장기 %s(+%.1f%%)%s 실적 반전까지 보수적." % (
                  fm(short_val), short_pct, fm(stop), fm(mid_val), mid_pct,
                  "는" if us else "은"))
    elif hold:
        mid_p = "는" if us else josa(fm(mid_val), ("은", "는"))[len(fm(mid_val)):]
        p3 = ("단기로는 %s까지 대응, %s 이탈이면 손절, 중장기 %s(+%.1f%%)%s "
              "%s%s 확인된 뒤 재평가." % (
                  fm(short_val), fm(stop), fm(mid_val), mid_pct, mid_p,
                  long_ev, josa(long_ev, ("이", "가"))[len(long_ev):]))
    else:
        if buy_lo and close < buy_lo:
            plan = "%s 회복 뒤 분할" % fm(buy_lo)
        elif buy_hi and close > buy_hi and buy_lo:
            plan = "%s~%s 밴드 눌림 분할" % (fm(buy_lo), fm(buy_hi))
        elif buy_lo and buy_hi:
            plan = "밴드 안 분할 매수"
        else:
            plan = "눌림 분할"
        p3 = ("단기로는 %s%s 보고 %s, 중장기는 %s — %s." % (
            short_ev, josa(short_ev, ("을", "를"))[len(short_ev):], plan, long_ev, nums))
        if day.get("price"):
            p3 = p3[:-1] + " (단타 %s)" % fm(day["price"]) + "."

    return [p1, p2, p3]


def compute_targets_and_note(a, bars=None):
    """차트·수급·대가기법·뉴스·과거 유사패턴을 종합해 단기·중장기 목표가와 ANALYST NOTE를 만든다.

    저장된 리포트(dict a)만으로 계산하므로, DB에 있는 기존 종목과 라이브 분석(신규상장주·
    전종목 검색)이 DB를 다시 크롤링하지 않고도 같은 규칙의 새 목표가·해설을 받는다.
    반환: {"comment", "note_summary", "note_paras", "short_target", "mid_target"}
    """
    a = a or {}
    try:
        close = float(a.get("price") or 0)
    except (TypeError, ValueError):
        close = 0.0
    if close <= 0:
        return {}
    us = is_us_market(a.get("market"))
    name = a.get("name") or a.get("code") or ""

    def numv(v, d=0.0):
        try:
            f = float(v)
            return f if f == f else d
        except (TypeError, ValueError):
            return d

    def fm(v):
        return _target_money(v, us)

    def rp(v, mode="nearest"):
        if v is None:
            return None
        return tick_round(float(v), mode) if us else int(tick_round(float(v), mode))

    def pt(word, pair):
        """받침에 맞는 조사만 돌려준다('은/는', ('으로', '로'))."""
        return josa(word or "", pair)[len(word or ""):]

    sc = a.get("scenario") or {}
    chart = a.get("chart") or {}
    sig = a.get("signals") or {}
    mtf = a.get("mtf") or {}
    wave = a.get("wave") or {}
    news = a.get("news") or {}
    cons = news.get("consensus") or {}
    analog = a.get("analog") or {}
    masters = a.get("masters") or {}
    flow = a.get("flow") or {}
    score = numv(a.get("score"), 50.0)

    # 제리 예상 상승 시점 — 저장된 리포트만으로 지금 다시 계산한다(모델·타점·수급·ATR·재료)
    rise = rise_forecast(a)
    mlp_rise = None
    if a.get("mlp") or rise:
        mlp_rise = dict(a.get("mlp") or {})
        mlp_rise.update({k: rise[k] for k in ("rise_window", "rise_days_est", "rise_reason")
                         if rise.get(k)})
    # 한 달(20거래일) 뒤 예상가 — 저장된 신경망 D+20 값과 ATR로 즉시 재계산
    f20 = forecast_20d(close, a.get("mlp"), bars=bars,
                       atr_pct=((a.get("signals") or {}).get("atr") or {}).get("pct"),
                       us=us)

    entry = numv(sc.get("entry"), close)
    stop = numv(sc.get("stop")) or None
    base1 = numv(sc.get("target1")) or close * 1.05
    buy_lo, buy_hi = sc.get("buy_lo"), sc.get("buy_hi")
    stance = sc.get("stance") or "-"
    rr = numv(sc.get("rr"))
    risk = (entry - stop) if (stop and entry > stop) else None

    # ---------------------------------------------- 스윙 목표가 (1~4주)
    floor = close * 1.05
    if score >= 75:
        cap_pct = 1.20
    elif score >= 66:
        cap_pct = 1.18
    elif score >= 60:
        cap_pct = 1.15
    elif score >= 55:
        cap_pct = 1.12
    else:
        cap_pct = 1.10
    cap = close * cap_pct

    parts = [(base1, 0.45, "기존 목표가 " + fm(base1))]
    res = sorted(numv(r.get("price")) for r in (chart.get("resistances") or [])
                 if numv(r.get("price")) > 0)
    need = (entry + 1.5 * risk) if risk else base1 * 0.97
    pick = None
    for p in res:
        if close * 1.03 <= p <= close * 1.18 and p >= need:
            pick = p
            break
    if pick is None:
        for p in res:
            if close * 1.03 <= p <= close * 1.18:
                pick = p
                break
    if pick:
        pick_rr = ((pick - entry) / risk) if risk else None
        parts.append((pick, 0.30, "단기 저항 %s%s" % (
            fm(pick), "" if pick_rr is None else " (손익비 %.2f)" % pick_rr)))

    boll = sig.get("boll") or {}
    bu = numv(boll.get("upper"))
    if close < bu <= close * 1.18:
        parts.append((bu, 0.15, "볼린저 상단 " + fm(bu)))

    apct = numv((sig.get("atr") or {}).get("pct"))
    if apct > 0:
        move = min(close * (1 + apct * 2 / 100.0), close * 1.18)
        if move > close * 1.02:
            parts.append((move, 0.10, "ATR %.1f%%의 2배 변동폭 %s" % (apct, fm(move))))

    wsum = sum(w for _, w, _ in parts) or 1.0
    short_raw = sum(v * w for v, w, _ in parts) / wsum
    short_val = min(max(short_raw, floor), cap)
    if risk:
        short_val = max(short_val, min(entry + 1.3 * risk, cap))
    short_val = rp(short_val)
    if short_val < rp(floor, "up"):
        short_val = rp(floor, "up")

    basis_short = [lab for _, _, lab in parts]
    kw_short = ["목표가"]
    if pick:
        kw_short.append("저항")
    if close < bu <= close * 1.18:
        kw_short.append("볼린저")
    if apct > 0:
        kw_short.append("ATR")
    brief_short = "·".join(kw_short) + " 종합"
    if short_raw < floor:
        basis_short.append("현재가 +5% 하한 적용")
    elif short_raw > cap:
        basis_short.append("종합 점수 %d점 기준 상한 %+.0f%% 적용" % (
            int(round(score)), (cap_pct - 1) * 100))
    short_pct = (short_val / close - 1) * 100.0

    # ---------------------------------------------- 중장기 목표가 (3~6개월+)
    ms = [numv((masters.get(k) or {}).get("score")) for k in ("buffett", "lynch", "oneil")]
    ms = [x for x in ms if x > 0]
    mavg = (sum(ms) / len(ms)) if ms else 50.0
    mtf_s = numv(mtf.get("score"), 50.0) or 50.0
    qual = 0.55 * mtf_s + 0.45 * mavg
    growth = max(0.0, min(1.0, (qual - 40.0) / 60.0))
    mult = 1.08 + 0.34 * growth
    core = close * mult
    mp = [(core, 0.50, "정합성 %d점·대가 평균 %d점 기준 추세 연장 %+.0f%%" % (
        int(round(mtf_s)), int(round(mavg)), (mult - 1) * 100))]

    struct = []
    for f in (wave.get("fib") or {}).get("ext") or []:
        p = numv(f.get("price"))
        if p > 0:
            struct.append((p, "피보나치 확장 %s" % f.get("ratio")))
    h52 = numv(chart.get("high52"))
    if h52 > 0:
        struct.append((h52, "52주 고점"))
    for r in chart.get("resistances") or []:
        p = numv(r.get("price"))
        if p > 0:
            struct.append((p, "저항"))
    above = sorted([(p, lab) for p, lab in struct if short_val * 1.05 <= p <= close * 1.70])
    if above:
        p, lab = above[0]
        mp.append((p, 0.25, "%s %s" % (lab, fm(p))))

    ct = numv(cons.get("target"))
    cons_txt = ""
    if ct > close * 1.02:
        used = ct
        hard_cap = min(close * 1.50, core * 1.25)
        if ct > hard_cap:
            used = hard_cap
            cons_txt = ("컨센서스 목표가 %s%s 현재가 대비 %+.1f%%로 괴리가 커서 %s%s 낮춰 참고했습니다"
                        % (fm(ct), pt(fm(ct), "은는"), (ct / close - 1) * 100.0,
                           fm(used), pt(fm(used), ("으로", "로"))))
        else:
            cons_txt = "컨센서스 목표가 %s(%+.1f%%)와 방향이 같습니다" % (
                fm(ct), (ct / close - 1) * 100.0)
        mp.append((used * 0.9, 0.15, "컨센서스 %s%s" % (
            fm(ct), " (괴리 조정)" if used != ct else "")))

    an_n = int(round(numv(analog.get("n"))))
    an_d = None
    for key in ("median", "avg"):
        v = (analog.get(key) or {}).get("d20")
        if v is not None:
            an_d = numv(v, None)
            break
    an_txt = ""
    if an_d is not None and an_d > 0 and an_n:
        ap = close * (1 + min(an_d, 20.0) / 100.0)
        if ap >= short_val * 1.05:
            mp.append((ap, 0.10, "유사패턴 %d건 D+20 중앙 %+.1f%%" % (an_n, an_d)))
        else:
            an_txt = ("과거 유사 패턴 %d건은 D+20 중앙값이 %+.1f%%로 단기 목표를 넘지 못해 "
                      "중장기 목표에는 반영하지 않았습니다" % (an_n, an_d))

    wsum2 = sum(w for _, w, _ in mp) or 1.0
    mid_raw = sum(v * w for v, w, _ in mp) / wsum2
    mid_floor = short_val * 1.08
    mid_cap = max(min(close * 1.65, core * 1.35), mid_floor)
    mid_val = rp(min(max(mid_raw, mid_floor), mid_cap))
    if mid_val < rp(short_val * 1.05, "up"):
        mid_val = rp(short_val * 1.05, "up")
    mid_pct = (mid_val / close - 1) * 100.0
    basis_mid = [lab for _, _, lab in mp]
    kw_mid = ["정합성", "대가"]
    if above:
        kw_mid.append("피보" if "피보" in above[0][1] else ("52주 고점" if "52주" in above[0][1] else "저항"))
    if ct > close * 1.02:
        kw_mid.append("컨센서스")
    if len(mp) > 3:
        kw_mid.append("유사패턴")
    brief_mid = "·".join(kw_mid) + " 종합"

    # ---------------------------------------------- ⚡ 당일 단타 목표가 (당일)
    day = compute_day_target(a)

    # ---------------------------------------------- 제리 애널리스트 리포트 (투자의견 · 투자포인트 · 전략)
    rsi_v = numv((sig.get("rsi") or {}).get("value"), 50.0)
    flow_s = numv(flow.get("score"), 50.0)
    news_s = numv(news.get("score"), 50.0)
    news_txt = (news.get("words") or "").strip()
    hit_pos = [str(x).strip() for x in (news.get("hit_pos") or []) if str(x).strip()]
    hit_neg = [str(x).strip() for x in (news.get("hit_neg") or []) if str(x).strip()]

    def _clean_t(s, lim=32):
        s = " ".join(str(s or "").split())
        if len(s) > lim:
            s = s[:lim - 1].rstrip() + "…"
        return s

    pos_bits = []
    for d in (news.get("disclosures") or [])[:4]:
        t = str(d.get("title") or "")
        if any(k in t for k in ("공급계약", "단일판매", "수주", "소각", "자사주", "배당", "증설", "합병", "특허", "승인", "흑자", "실적", "매출")):
            t2 = t.replace("(주)", "").replace(name, "").strip(" ·ㆍ")
            pos_bits.append("'" + _clean_t(t2 or t, 26) + "' 공시")
            break
    for r in (news.get("research") or [])[:3]:
        t = str(r.get("title") or "").strip()
        if t:
            pos_bits.append("증권가 '" + _clean_t(t, 28) + "'")
            break
    if not pos_bits and hit_pos:
        for it in (news.get("items") or [])[:6]:
            t = str(it.get("title") or "").strip()
            if t and any(k.lower() in t.lower() for k in hit_pos):
                pos_bits.append("'" + _clean_t(t, 30) + "'")
                break
    if hit_pos and len(pos_bits) < 2:
        pos_bits.append("'%s' 모멘텀" % ", ".join(hit_pos[:2]))

    neg_bits = []
    if hit_neg:
        for it in (news.get("items") or [])[:6]:
            t = str(it.get("title") or "").strip()
            if t and any(k.lower() in t.lower() for k in hit_neg):
                neg_bits.append("'" + _clean_t(t, 28) + "'")
                break
        if not neg_bits:
            neg_bits.append("'%s' 이슈" % ", ".join(hit_neg[:2]))

    su_sc = (a.get("setups") or {}).get("scores") or {}
    su_best_k, su_best_v = max(
        (("바닥 반등", numv(su_sc.get("bounce"))),
         ("상승 직전", numv(su_sc.get("pre_rally"))),
         ("돌파 시도", numv(su_sc.get("breakout"))),
         ("눌림목", numv(su_sc.get("pullback")))),
        key=lambda x: x[1],
    )
    rw = (rise or {}).get("rise_window") or ""

    if score >= 68:
        rating = "매수(BUY)"
    elif score >= 58:
        rating = "Trading Buy(분할 매수)"
    elif score >= 45:
        rating = "중립(HOLD)"
    else:
        rating = "비중축소(매도 우위)"

    # ---------------------------------------- 정량 팩트 · 투자의견 일관성
    q = a.get("quant") or {}
    qsum = str(q.get("summary_1l") or "").strip()
    qrisk = str(q.get("risk_1l") or "").strip()
    q_health = q.get("health") or ""
    q_trend = q.get("opm_trend") or ""
    # 매출 성장 + OPM 비둔화 + 건전성 '주의' 아님 → 중장기 근거가 실적으로 받쳐진다
    q_long = bool(q) and (numv(q.get("rev_yoy"), -99) >= 8 and q_trend != "둔화"
                          and q_health != "주의")
    reduce = score < 45
    hold = 45 <= score < 58

    band_txt = ("매수 밴드(%s~%s)" % (fm(buy_lo), fm(buy_hi)) if (buy_lo and buy_hi) else "")
    above_gap = ((close / buy_hi - 1) * 100.0) if (buy_hi and close > buy_hi) else None
    below_band = bool(buy_lo and close < buy_lo)

    # 1~3문단: 실제 재무·공시·리포트·수급을 해석한 애널리스트 노트
    paras = analyst_note_paras({
        "us": us, "name": name, "industry": a.get("industry") or "",
        "close": close, "score": score, "rating": rating, "fm": fm,
        "code": a.get("code"), "trade_date": a.get("trade_date"),
        "q": q, "news": news, "flow": flow,
        "chart": chart, "analog": analog,
        "mtf": mtf, "masters": masters, "rise": rise,
        "buy_lo": buy_lo, "buy_hi": buy_hi, "stop": stop, "ct": ct,
        "short_val": short_val, "short_pct": short_pct,
        "mid_val": mid_val, "mid_pct": mid_pct,
        "rsi": rsi_v, "day": day, "q_long": q_long,
        "su_best_k": su_best_k, "su_best_v": su_best_v,
    })
    p1, p2, p3 = paras
    text = " ".join(paras)
    return {
        "comment": text,
        "note_summary": text,
        "note_paras": paras,
        "short_target": {
            "label": "스윙 목표가", "horizon": "1~4주",
            "price": short_val, "pct": round(short_pct, 1),
            "basis": " · ".join(basis_short[:3]), "basis_items": basis_short,
            "basis_brief": brief_short,
            "from_now": round((short_val / close - 1) * 100.0, 1),
        },
        "mid_target": {
            "label": "중장기 목표가", "horizon": "3~6개월+",
            "price": mid_val, "pct": round(mid_pct, 1),
            "basis": " · ".join(basis_mid[:3]), "basis_items": basis_mid,
            "basis_brief": brief_mid,
            "from_now": round((mid_val / close - 1) * 100.0, 1),
            "consensus": (ct if ct else None),
            "consensus_pct": (round((ct / close - 1) * 100.0, 1) if ct else None),
        },
        "day_target": day,
        "rise": (rise or None),
        "mlp": mlp_rise,
        "forecast_20d": f20,
        **forecast_flat(f20),
    }


def stage_targets(a):
    """추천 이력에 남길 3단 목표가 — 1차 당일 단타 · 2차 스윙 · 3차 중장기.

    · 1차 target_day   : compute_day_target()의 당일 목표(현재가 +2.0~4.5%)
    · 2차 target_swing : 시나리오 target1(기존 target_price와 같다 — 적중률 호환)
    · 3차 target_long  : compute_targets_and_note()의 중장기 목표(3~6개월+)
    세 값은 항상 단타 < 스윙 < 중장기 순서가 되게 맞춘다(단계 채점이 뒤집히지 않게).
    저장된 리포트(dict a)만 쓰므로 라이브 분석·DB 재계산 모두 같은 규칙을 쓴다.
    """
    a = a or {}
    try:
        close = float(a.get("price") or 0)
    except (TypeError, ValueError):
        close = 0.0
    if close <= 0:
        return {}
    sc = a.get("scenario") or {}

    def iv(v):
        try:
            return int(round(float(v)))
        except (TypeError, ValueError):
            return 0

    swing = iv(sc.get("target1")) or iv(close * 1.05)
    ct = compute_targets_and_note(a)
    day = iv((ct.get("day_target") or {}).get("price")) or iv(close * 1.03)
    long_t = iv((ct.get("mid_target") or {}).get("price")) or iv(max(swing * 1.06, close * 1.12))
    if day >= swing:
        day = max(iv(close * 1.005), iv(swing * 0.985))
    if day <= close:
        day = iv(close * 1.01)
    if long_t <= swing:
        long_t = iv(swing * 1.06)
    return {"target_day": day, "target_swing": swing, "target_long": long_t}


def _setup_scores(a):
    """pick_fields용: [바닥 반등, 상승 직전, 돌파, 눌림목] 점수."""
    sc = (a.get("setups") or {}).get("scores") or {}
    return [int(sc.get(k) or 0) for k in ("bounce", "pre_rally", "breakout", "pullback")]


def pick_fields(a):
    """/api/load 카드용 요약 필드(64KB 제한을 위해 꼭 필요한 값만)."""
    sc = a["scenario"]
    mtf = a.get("mtf") or {}
    _pf = a.get("forecast_20d")
    if not _pf:
        _pf = forecast_20d(a.get("price"), a.get("mlp"),
                           atr_pct=((a.get("signals") or {}).get("atr") or {}).get("pct"),
                           us=is_us_market(a.get("market")))
    return {
        "code": a["code"], "name": a["name"], "market": a["market"],
        "ind": a.get("industry") or "",
        "price": a["price"], "chg": a["change_pct"],
        "score": a["score"],
        "buy_lo": sc["buy_lo"], "buy_hi": sc["buy_hi"], "target": sc["target1"],
        "exp": sc["expected_return"], "stop": sc["stop"], "rr": sc["rr"],
        "stance": grade_of(a.get("score")),
        # 카드 요약은 2개 태그만 — /api/load 64KB 유지(전체 태그·해설은 상세 리포트에)
        "summary": " · ".join((a.get("tags") or [])[:2]) or a["summary"],
        "mtf_score": mtf.get("score"), "mtf_badge": mtf.get("badge") or "",
        # 4대 타점 점수(바닥 반등·상승 직전·돌파 매매·눌림목 순서의 배열) · 유사패턴 5일 승률
        "su": _setup_scores(a),
        "an": ((a.get("analog") or {}).get("win") or {}).get("d5"),
        # 자가학습 신경망(MLP) D+5 상승확률(%) — 카드 배지용
        "mlp_p": (a.get("mlp") or {}).get("prob_up5"),
        # 한 달(20거래일) 뒤 예상가 요약 — 카드 배지용
        "pred20": _pf.get("price") if _pf else None,
        "ret20": _pf.get("ret") if _pf else None,
        "lo20": _pf.get("low") if _pf else None,
        "hi20": _pf.get("high") if _pf else None,
        "prob20": _pf.get("prob") if _pf else None,
    }


# ------------------------------------------------- 추천 채점 · 자동 복기 코멘트
def _r_pct(v):
    return "-" if v is None else "%+.1f%%" % v


def rec_review_note(r):
    """3단계(1차 단타·2차 스윙·3차 중장기) 목표 달성 결과를 복기 코멘트로 만든다.

    r: status(pending/hit_target/hit_stop/expired), days(경과 거래일),
       max_ret·min_ret·final_ret(추천 당시 종가 대비 %), rec_price,
       target_price(2차 스윙과 호환), target_day·target_swing·target_long,
       hit_day·hit_swing·hit_long, days_day·days_swing·days_long(각 단계 도달 거래일),
       stop_date(손절가를 건드린 날), stop_price, score, mlp_prob,
       vol_ratio(해당일 거래량 / 20일 평균), flip_day
    """
    st = r.get("status") or "pending"
    days = int(r.get("days") or 0)
    sim = (r.get("source") or "live") == "sim"
    mx, mn, fn = r.get("max_ret"), r.get("min_ret"), r.get("final_ret")
    tgt, stp = r.get("target_price"), r.get("stop_price")
    rec_price, score, mlp = r.get("rec_price"), r.get("score"), r.get("mlp_prob")
    vr = r.get("vol_ratio")
    if sim:                                   # 재현 점수는 실전 종합점수와 척도가 달라 인용하지 않는다
        score, mlp = None, None

    def m(v):
        """가격 표기 — 6,920원처럼 자릿수 구분."""
        if v in (None, "", 0, "0"):
            return "-"
        try:
            return format(int(round(float(v))), ",")
        except (TypeError, ValueError):
            return str(v)

    def step(v, word="터치"):
        """단계 도달 표기 — '다음 거래일 터치' / '3거래일 만에 터치' / '터치'."""
        try:
            n = int(v)
        except (TypeError, ValueError):
            return " " + word
        if n <= 1:
            return " 다음 거래일 " + word
        return " %d거래일 만에 %s" % (n, word)

    day_t = r.get("target_day")
    swing_t = r.get("target_swing") or tgt
    long_t = r.get("target_long")
    hd = int(r.get("hit_day") or 0)
    hs = int(r.get("hit_swing") or 0)
    hl = int(r.get("hit_long") or 0)
    dd, ds, dl = r.get("days_day"), r.get("days_swing"), r.get("days_long")
    stop_date = r.get("stop_date")

    # 목표가까지의 필요 상승폭 대비 실제 최고 상승폭(0~1) — 만료 복기용
    gap = None
    if mx is not None and tgt and rec_price:
        need = (float(tgt) / float(rec_price) - 1.0) * 100.0
        if need > 0.5:
            gap = max(0.0, min(1.0, mx / need))

    bits = []
    if hl:                                      # 3차 중장기까지 도달
        seq = []
        if hd:
            seq.append("1차 단타 %s원%s" % (m(day_t), step(dd)))
        if hs:
            seq.append("2차 스윙 %s원%s" % (m(swing_t), step(ds, "달성")))
        seq.append("3차 중장기 %s원%s" % (m(long_t), step(dl, "도달")))
        if hd:
            bits.append("세 단계 목표를 차례로 넘었습니다 — " + " → ".join(seq) + ".")
        else:
            bits.append("1차 단타는 당일 닿지 못했지만 " + " → ".join(seq) + ".")
    elif hs:                                    # 2차 스윙까지 도달, 3차는 미달
        if hd:
            bits.append("1차 단타 %s원%s 뒤 2차 스윙 %s원%s." % (
                m(day_t), step(dd), m(swing_t), step(ds, "달성")))
        else:
            bits.append("1차 단타 %s원은 당일 닿지 못했지만 2차 스윙 %s원%s." % (
                m(day_t), m(swing_t), step(ds, "달성")))
        if st == "hit_stop":
            bits.append("다만 2차 목표와 같은 날 손절가도 건드려 시가에서 가까운 쪽을 먼저 닿은 것으로 처리했습니다.")
        elif stop_date:
            bits.append("이후 조정에서 잔량은 손절가 %s원까지 밀렸습니다(분할 익절 후 잔량 정리)." % m(stp))
        else:
            bits.append("3차 중장기 %s원에는 닿지 못했습니다." % m(long_t))
    elif hd:                                    # 1차 단타만 달성
        if st == "expired":
            bits.append("1차 단타 %s원%s, 이후 조정으로 2차 스윙 %s원에는 닿지 못하고 %d거래일 만료." % (
                m(day_t), step(dd), m(swing_t), days))
        elif st == "hit_stop":
            bits.append("1차 단타 %s원%s 뒤 조정이 이어져 2차 스윙 %s원 도달 전에 손절가 %s원을 이탈했습니다(종료 %s)." % (
                m(day_t), step(dd), m(swing_t), m(stp), _r_pct(fn)))
        else:
            bits.append("1차 단타 %s원%s — 2차 스윙 %s원 채점 중." % (m(day_t), step(dd), m(swing_t)))
    elif st == "hit_stop":                      # 아무 단계도 못 가고 손절
        bits.append("1차 단타 %s원에도 닿지 못한 채 %d거래일 만에 %s까지 밀리며 손절가 %s원을 이탈했습니다.%s" % (
            m(day_t), days, _r_pct(mn), m(stp),
            (" 종료 수익률 %s." % _r_pct(fn)) if fn is not None else ""))
    elif st == "expired":                       # 20거래일 만료
        bits.append("1차 단타 %s원·2차 스윙 %s원 어느 쪽도 닿지 못하고 %d거래일 만료. 최고 %s · 최저 %s · 종료 %s." % (
            m(day_t), m(swing_t), days, _r_pct(mx), _r_pct(mn), _r_pct(fn)))
        if gap is not None and gap >= 0.7:
            bits.append("2차 목표의 %d%%까지 갔다가 되돌린 구간이라 분할 익절 라인을 낮출 만했습니다." % int(round(gap * 100)))
        elif gap is not None and gap <= 0.3:
            bits.append("2차 목표까지의 3분의 1도 못 가 힘이 없던 자리 — 추세 확인 없이 들어가면 오래 기다리게 되는 구간입니다.")
    else:                                       # 진행 중
        if days <= 0:
            bits.append("오늘 추천으로 아직 채점 전입니다(1차 %s원 · 2차 %s원 · 3차 %s원)." % (
                m(day_t), m(swing_t), m(long_t)))
        else:
            bits.append("진행 중 — %d거래일 경과, 최고 %s · 최저 %s." % (days, _r_pct(mx), _r_pct(mn)))
            if hd:
                bits.append("1차 단타 %s원%s, 2차 스윙 %s원·3차 중장기 %s원 채점 중." % (
                    m(day_t), step(dd), m(swing_t), m(long_t)))
            else:
                bits.append("1차 단타 %s원·2차 스윙 %s원 모두 아직 미달성(손절 %s원)." % (
                    m(day_t), m(swing_t), m(stp)))

    # 수급·거래량·신경망 코멘트 — 단계와 무관한 보조 설명
    if hd or hs or hl:
        if vr is not None and vr >= 1.4:
            bits.append("터치 당일 거래량이 20일 평균의 %.1f배로 수급이 붙었습니다." % vr)
        elif vr is not None and vr <= 0.75:
            bits.append("다만 터치 당일 거래량은 20일 평균의 %.1f배로 적어 힘이 약한 상승이었습니다." % vr)
    if (hd or hs or hl) and mn is not None and mn <= -4.0:
        bits.append("도중 %s까지 밀렸다가 회복한 변동성 구간이었습니다." % _r_pct(mn))
    if mlp is not None and (hd or hs or hl) and mlp >= 58:
        bits.append("신경망 확률 %d%%도 방향이 맞았습니다." % int(mlp))
    elif mlp is not None and (hd or hs or hl) and mlp <= 45:
        bits.append("신경망 확률은 %d%%로 낮았지만 결과는 좋았던 사례라 함께 학습합니다." % int(mlp))
    if st == "hit_stop" and not (hd or hs or hl):
        if vr is not None and vr >= 1.4:
            bits.append("이탈 당일 거래량이 20일 평균의 %.1f배로 매물이 쏟아졌습니다." % vr)
        if score is not None and score >= 66:
            bits.append("추천 점수는 %d점으로 높았지만 지지선이 깨진 뒤에는 기계적 손절이 우선입니다." % int(score))
        elif mlp is not None and mlp >= 55:
            bits.append("신경망이 %d%% 상승을 봤지만 빗나갔습니다 — 가중치를 키워 다시 학습하는 사례입니다." % int(mlp))
        elif not sim:
            bits.append("애초에 추천 신호가 약했던 자리(점수 %s)였습니다." % (score if score is not None else "-"))
    if r.get("flip_day") and not (hs and st == "hit_stop"):
        bits.append("목표가와 손절가를 같은 날 건드려 시가에서 가까운 쪽을 먼저 닿은 것으로 처리했습니다.")
    if sim:
        bits.append("과거 일봉으로 재현한 시뮬레이션 사례입니다(당시 펀더멘털·뉴스·수급 미반영).")
    return " ".join(bits)
