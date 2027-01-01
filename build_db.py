# -*- coding: utf-8 -*-
"""AI 주식 애널리스트 - 배치 수집기.

네이버 증권의 실제 공개 API에서 코스피·코스닥 데이터를 모아 analyst.db 를 만든다.

    python3 build_db.py                 # 전체 수집(약 160종목 + 전 종목 마스터)
    python3 build_db.py --limit 20      # 소량 테스트
    python3 build_db.py --rebuild-only  # 네트워크 없이 DB의 원자료로 재분석
    python3 build_db.py --rebuild-only --reseed-sim  # + 과거 시뮬 추천을 지금 로직으로 재현

수집 항목
  · 시장: 코스피/코스닥 지수, 원·달러 환율, 지수 일봉
  · 글로벌: 나스닥·S&P500·다우·필라델피아 반도체, 전일 투자자별 순매수
  · 업종: 네이버 업종 분류 79개 + 종목별 industryCode
  · 종목: 시가총액 상위 일반 종목(ETF·ETN·스팩·우선주·리츠 제외)
  · 관리종목·거래정지·경보: 네이버 '관리종목' 목록 + '관리 · 거래정지 · 경보' API
    → all_stocks 마스터에 표시하고 스캔·추천·섹터·시나리오에서 전부 제외
  · all_stocks: 코스피·코스닥 전체 일반 종목(코드·종목명·시장·관리/정지 여부·초성)
  · 일봉 500일 · 주봉 260주 · 월봉 240월(최대 120개월) (fchart), 투자지표(integration), 연간 재무(finance/annual)
  · 년봉은 받은 월봉을 연도별로 집계(첫 월 시가·최고·최저·마지막 월 종가·거래량 합)
  · 수급 20거래일(/trend), 뉴스(/news/stock), 공시(/disclosure), 리포트(integration)
  · 산출: 종목 리포트 + 섹터 강세/약세 전망 + 5구간 장중 시나리오(meta)
  · 추천 이력: 그날 Top Pick을 recommendation_history에 'pending'으로 기록하고,
    이후 실제 일봉으로 목표가 도달(hit_target)·손절가 이탈(hit_stop)·
    20거래일 만료(expired)를 자동 채점해 복기 코멘트를 남긴다.
    확정된 실전 사례는 ml_model 학습에서 3배 가중치로 다시 학습된다(오답 복기).
"""

import argparse
import html
import json
import os
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import analyst
import ml_model
import review_learner
import sectors

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR") or HERE
DB_PATH = os.path.join(DATA_DIR, "analyst.db")

UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
      "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1")
HEADERS = {"User-Agent": UA, "Accept-Language": "ko-KR,ko;q=0.9",
           "Referer": "https://m.stock.naver.com/"}

BASE = "https://m.stock.naver.com"
MARKET_VALUE_API = BASE + "/api/stocks/marketValue/{market}?page={page}&pageSize=100"
# 관리종목 목록(네이버 증권 모바일과 같은 목록)
MANAGEMENT_API = BASE + "/api/stocks/management/{market}?page={page}&pageSize=100"
# 관리·거래정지·경보 목록(네이버 증권 PC '관리 · 거래정지 · 경보' 화면이 쓰는 API)
ALERT_API = ("https://stock.naver.com/api/domestic/market/stock/default"
             "?tradeType=KRX&marketType=ALL&orderType=marketAlertType"
             "&startIdx={start}&pageSize=100&alertType={alert}")
ALERT_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Accept": "application/json",
    "Accept-Language": "ko-KR,ko;q=0.9",
    "Referer": "https://stock.naver.com/market/stock/kr/management/investmentAlert",
}
# alertType 01=관리종목, 02=투자경고 로 확인. 나머지 코드는 '시장경보'로 묶는다.
ALERT_KINDS = (("01", "관리종목"), ("02", "투자경고"),
               ("03", "시장경보"), ("04", "시장경보"), ("05", "시장경보"))
INDEX_API = BASE + "/api/index/{code}/basic"
STOCK_BASIC = BASE + "/api/stock/{code}/basic"
INTEGRATION = BASE + "/api/stock/{code}/integration"
FINANCE = BASE + "/api/stock/{code}/finance/annual"
FIN_SUMMARY = BASE + "/api/stock/{code}/finance/summary"
TREND = BASE + "/api/stock/{code}/trend?pageSize=20"
NEWS = BASE + "/api/news/stock/{code}?pageSize=15&page=1"
DISCLOSURE = BASE + "/api/stock/{code}/disclosure"
FCHART = ("https://fchart.stock.naver.com/sise.nhn?symbol={code}"
          "&timeframe={tf}&count={count}&requestType=0")
FX_API = (BASE + "/front-api/marketIndex/productDetail"
          "?category=exchange&reutersCode=FX_USDKRW")
AC_API = BASE + "/front-api/search/autoComplete?query={q}&target=stock"

KOSPI_TOP = 100
KOSDAQ_TOP = 60

PREF_TAIL = ("우", "우B", "우C", "1우", "2우", "3우", "B", "C")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS stocks (
    code TEXT PRIMARY KEY, name TEXT NOT NULL, market TEXT, price INTEGER,
    change_pct REAL, volume INTEGER, trading_value INTEGER, market_value INTEGER,
    trade_date TEXT, industry_no TEXT, industry_name TEXT,
    raw_industry_no TEXT, raw_industry_name TEXT
);
CREATE TABLE IF NOT EXISTS bars (
    code TEXT NOT NULL, date TEXT NOT NULL,
    open INTEGER, high INTEGER, low INTEGER, close INTEGER, volume INTEGER,
    PRIMARY KEY (code, date)
);
CREATE TABLE IF NOT EXISTS candles_tf (
    code TEXT NOT NULL, tf TEXT NOT NULL, date TEXT NOT NULL,
    open INTEGER, high INTEGER, low INTEGER, close INTEGER, volume INTEGER,
    PRIMARY KEY (code, tf, date)
);
CREATE TABLE IF NOT EXISTS metrics (code TEXT PRIMARY KEY, json TEXT);
CREATE TABLE IF NOT EXISTS fundamentals (code TEXT PRIMARY KEY, json TEXT);
CREATE TABLE IF NOT EXISTS flows (
    code TEXT NOT NULL, date TEXT NOT NULL, frgn INTEGER, organ INTEGER,
    indiv INTEGER, foreign_rate REAL, close INTEGER, volume INTEGER,
    PRIMARY KEY (code, date)
);
CREATE TABLE IF NOT EXISTS news (
    code TEXT NOT NULL, dt TEXT NOT NULL, title TEXT, office TEXT, url TEXT,
    PRIMARY KEY (code, dt, title)
);
CREATE TABLE IF NOT EXISTS disclosures (
    code TEXT NOT NULL, dt TEXT NOT NULL, title TEXT, author TEXT,
    PRIMARY KEY (code, dt, title)
);
CREATE TABLE IF NOT EXISTS research (
    code TEXT NOT NULL, dt TEXT NOT NULL, title TEXT, broker TEXT,
    PRIMARY KEY (code, dt, title)
);
CREATE TABLE IF NOT EXISTS analysis (
    code TEXT PRIMARY KEY, trade_date TEXT, score INTEGER, json TEXT
);
CREATE TABLE IF NOT EXISTS forecast_20d (
    code TEXT PRIMARY KEY, name TEXT, market TEXT,
    price REAL, change_pct REAL, score INTEGER,
    prob_d20 INTEGER, ret_d20 REAL,
    pred_20d_price REAL, pred_20d_ret REAL, pred_20d_low REAL, pred_20d_high REAL,
    band_pct REAL, trade_date TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS index_bars (
    code TEXT NOT NULL, date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume INTEGER,
    PRIMARY KEY (code, date)
);
CREATE TABLE IF NOT EXISTS universe (
    code TEXT PRIMARY KEY, name TEXT, market TEXT, rank INTEGER
);
CREATE TABLE IF NOT EXISTS all_stocks (
    code TEXT PRIMARY KEY, name TEXT NOT NULL, market TEXT,
    is_managed INTEGER DEFAULT 0, is_suspended INTEGER DEFAULT 0,
    excluded INTEGER DEFAULT 0, status TEXT, choseong TEXT,
    price INTEGER, change_pct REAL, market_value INTEGER, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS pattern_pool (
    code TEXT NOT NULL, date TEXT NOT NULL,
    r5 REAL, r10 REAL, r20 REAL, volr REAL,
    vec BLOB, fwd BLOB, hit8 INTEGER, hit10 INTEGER, stop5 INTEGER,
    PRIMARY KEY (code, date)
);
CREATE INDEX IF NOT EXISTS idx_pool_r20 ON pattern_pool(r20);
CREATE INDEX IF NOT EXISTS idx_all_stocks_name ON all_stocks(name);
CREATE INDEX IF NOT EXISTS idx_all_stocks_choseong ON all_stocks(choseong);
CREATE TABLE IF NOT EXISTS sector_members (
    sector_no TEXT NOT NULL, sector_name TEXT, code TEXT NOT NULL,
    PRIMARY KEY (sector_no, code)
);
-- 실전 추천 이력 · 목표가/손절가 도달 자동 채점(복기) 기록
-- 목표가는 3단계: target_day(1차 당일 단타) < target_swing(2차 스윙, 기존 target_price)
--            < target_long(3차 중장기). 단계별 도달 여부를 따로 채점한다.
CREATE TABLE IF NOT EXISTS recommendation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rec_date TEXT NOT NULL, code TEXT NOT NULL, name,
    rec_price INTEGER, buy_low INTEGER, buy_high INTEGER,
    target_price INTEGER, stop_price INTEGER,
    target_day INTEGER, target_swing INTEGER, target_long INTEGER,
    hit_day INTEGER DEFAULT 0, hit_swing INTEGER DEFAULT 0, hit_long INTEGER DEFAULT 0,
    hit_stage TEXT, stop_date TEXT,
    resolved_day_date TEXT, resolved_swing_date TEXT, resolved_long_date TEXT,
    days_day INTEGER, days_swing INTEGER, days_long INTEGER,
    score INTEGER, mlp_prob INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    resolved_date TEXT, hold_days INTEGER,
    max_ret REAL, min_ret REAL, final_ret REAL, vol_ratio REAL, flip_day INTEGER,
    review_note TEXT,
    source TEXT NOT NULL DEFAULT 'live',
    created_at TEXT, updated_at TEXT,
    UNIQUE (rec_date, code)
);
CREATE INDEX IF NOT EXISTS idx_rec_status ON recommendation_history(status);
CREATE INDEX IF NOT EXISTS idx_rec_date ON recommendation_history(rec_date);
CREATE INDEX IF NOT EXISTS idx_bars_code ON bars(code, date);
CREATE INDEX IF NOT EXISTS idx_tf_code ON candles_tf(tf, code, date);
CREATE INDEX IF NOT EXISTS idx_analysis_score ON analysis(score DESC);
CREATE INDEX IF NOT EXISTS idx_flows_code ON flows(code, date);
"""

# ------------------------------------------------------ 추천 이력 · 자동 채점
REC_TOP = 15          # 그날 기록하는 Top Pick 수
REC_MAX = 20          # 65점 이상이면 최대 이만큼까지 기록
REC_MIN_SCORE = 65
REC_HORIZON = 20      # 1·2차 채점 기간(거래일)
REC_DEDUP_DAYS = 5    # 단기 중복 추천 제한 — 직전 live 채택일로부터 이 거래일 안에는 같은 종목을 새로 기록하지 않는다
LONG_HORIZON = 60     # 3차 중장기(3~6개월) 목표 추적 기간 — Top Pick(live)만 이어서 본다
STAGE_V1_KEY = "stage_v1_done"   # 3단계 채점 1회성 마이그레이션 표시
SIM_OFFSETS = (20, 15, 10, 5)   # 과거 시뮬 추천일 — 기준일로부터 거래일 오프셋


def db():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.executescript(SCHEMA)
    for col in ("industry_no TEXT", "industry_name TEXT",
                "raw_industry_no TEXT", "raw_industry_name TEXT"):
        try:
            conn.execute("ALTER TABLE stocks ADD COLUMN %s" % col)
        except sqlite3.Error:
            pass
    for col in ("hold_days INTEGER", "source TEXT NOT NULL DEFAULT 'live'",
                "vol_ratio REAL", "flip_day INTEGER",
                # 3단계 목표가·달성 채점(1차 단타 · 2차 스윙 · 3차 중장기)
                "target_day INTEGER", "target_swing INTEGER", "target_long INTEGER",
                "hit_day INTEGER DEFAULT 0", "hit_swing INTEGER DEFAULT 0",
                "hit_long INTEGER DEFAULT 0", "hit_stage TEXT", "stop_date TEXT",
                "resolved_day_date TEXT", "resolved_swing_date TEXT",
                "resolved_long_date TEXT",
                "days_day INTEGER", "days_swing INTEGER", "days_long INTEGER"):
        try:
            conn.execute("ALTER TABLE recommendation_history ADD COLUMN %s" % col)
        except sqlite3.Error:
            pass
    conn.commit()
    return conn


def session():
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def get_json(sess, url, tries=3, timeout=15):
    for attempt in range(tries):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code == 200:
                head = r.text.lstrip()[:1]
                if head in ("{", "["):
                    return r.json()
                return None
        except Exception:                                   # noqa: BLE001
            pass
        time.sleep(0.5 * (attempt + 1))
    return None


def get_chart(sess, code, count=500, timeframe="day"):
    url = FCHART.format(code=code, tf=timeframe, count=count)
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=15)
            if r.status_code == 200 and b"<item" in r.content:
                return analyst.parse_fchart(r.content)
        except Exception:                                   # noqa: BLE001
            pass
        time.sleep(0.5 * (attempt + 1))
    return []


_FCHART_ROWS = {}


def fchart_bar_rows(code, count=200, sess=None):
    """bars 테이블에 없는 종목(전 종목 복기)의 일봉을 네이버 fchart에서 즉석 조회한다.

    반환: [(date, open, high, low, close, volume), ...] (오래된 순)
    · 조회는 성공했는데 봉이 없으면 [] — 상장폐지 등 실제로 자료가 없는 종목
    · 네트워크·응답 오류로 끝나면 None — 채점하지 않고 건너뛰라는 뜻
    같은 실행 안에서 같은 종목을 두 번 받지 않도록 캐시한다.
    """
    if code in _FCHART_ROWS:
        return _FCHART_ROWS[code]
    url = FCHART.format(code=code, tf="day", count=count)
    s = sess or session()
    out = None
    for attempt in range(3):
        try:
            r = s.get(url, timeout=15)
            if r.status_code == 200:
                out = [(b["d"], b["o"], b["h"], b["l"], b["c"], b["v"])
                       for b in analyst.parse_fchart(r.content)]
                break
        except Exception:                                   # noqa: BLE001
            pass
        time.sleep(0.4 * (attempt + 1))
    if out is not None:
        _FCHART_ROWS[code] = out
    return out


CODE_RE = re.compile(r"^[0-9A-Z]{6}$")
CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
FUND_WORDS = ("스팩", "SPAC", "기업인수목적", "리츠", "클래스",
              "ETF", "ETN", "인덱스")


def choseong(text):
    """'삼성전자' → 'ㅅㅅㅈ'. 초성 검색용."""
    out = []
    for ch in text or "":
        o = ord(ch) - 0xAC00
        if 0 <= o < 11172:
            out.append(CHOSEONG[o // 588])
        elif ch.isalnum():
            out.append(ch.lower())
    return "".join(out)


def is_preferred(name):
    """우선주(우, 우B, 우(전환), 2우B …) 이름인지."""
    return bool(re.search(r"우(?:B|C|\(전환\))?$", name) or re.search(r"\d우", name))


def is_common_stock(row, strict_code=True):
    """일반 종목(ETF·ETN·스팩·우선주·리츠·펀드 클래스 제외)."""
    if row.get("stockEndType") != "stock":
        return False
    name = (row.get("stockName") or "").strip()
    code = row.get("itemCode") or ""
    if strict_code:
        if not (len(code) == 6 and code.isdigit()):
            return False
    elif not CODE_RE.match(code):
        return False
    if is_preferred(name):
        return False
    for w in FUND_WORDS:
        if w in name or w in name.upper():
            return False
    return True


# ------------------------------------------------------------------ 시장 수집
def collect_market(sess):
    out = {"indices": [], "fx": None}
    for code, label in (("KOSPI", "코스피"), ("KOSDAQ", "코스닥")):
        d = get_json(sess, INDEX_API.format(code=code)) or {}
        bars = get_chart(sess, code, 120)
        closes = [b["c"] for b in bars]
        m20 = sum(closes[-20:]) / len(closes[-20:]) if closes else None
        m60 = sum(closes[-60:]) / len(closes[-60:]) if len(closes) >= 20 else None
        close = analyst.to_float(d.get("closePrice")) or (closes[-1] if closes else 0)
        chg = analyst.to_float(d.get("fluctuationsRatio")) or 0
        out["indices"].append({
            "code": code, "name": label,
            "value": close, "change_pct": chg,
            "change": analyst.to_float(d.get("compareToPreviousClosePrice")) or 0,
            "traded_at": d.get("localTradedAt"), "status": d.get("marketStatus"),
            "ma20": round(m20, 2) if m20 else None,
            "ma60": round(m60, 2) if m60 else None,
            "above20": bool(m20 and close > m20),
            "above60": bool(m60 and close > m60),
            "bars": [[b["d"], b["c"]] for b in bars[-60:]],
        })
    fx = get_json(sess, FX_API) or {}
    res = fx.get("result") or {}
    if res.get("closePrice"):
        out["fx"] = {"name": res.get("name"), "value": analyst.to_float(res.get("closePrice")),
                     "change_pct": analyst.to_float(res.get("fluctuationsRatio")),
                     "traded_at": res.get("localTradedAt")}
    # 지수 일봉 저장
    return out


def _index_state(i):
    if not i:
        return "자료 없음"
    if i.get("above20") and i.get("above60"):
        return "20·60일선 위"
    if i.get("above20"):
        return "20일선 위·60일선 아래"
    if i.get("above60"):
        return "60일선 위·20일선 아래"
    return "20·60일선 아래"


def regime_text(market):
    idx = {i["code"]: i for i in market.get("indices", [])}
    k, q = idx.get("KOSPI") or {}, idx.get("KOSDAQ") or {}
    a20 = sum(1 for i in (k, q) if i.get("above20"))
    a60 = sum(1 for i in (k, q) if i.get("above60"))
    both = "코스피는 %s, 코스닥은 %s입니다. " % (_index_state(k), _index_state(q))
    if a20 == 2 and a60 >= 1:
        return "상승 추세", both + "지수가 이동평균 위에서 오르는 국면이라 추세를 따라가는 종목이 유리합니다."
    if a20 == 0 and a60 == 0:
        return "하락 추세", both + "두 지수가 모두 주요 이동평균 아래로, 신규 매수는 지지 확인 뒤 분할로 접근하는 편이 안전합니다."
    if a20 == 0 and a60 >= 1:
        return "조정 국면", both + "지수가 20일선을 잃은 조정 국면으로, 반등 시 저항 확인과 손절가 준수가 필요한 구간입니다."
    if a20 == 2:
        return "혼조", both + "지수는 20일선 위에서 버티지만 60일선 회복이 확인되지 않아 종목별 차별화가 큰 구간입니다."
    return "혼조", both + "지수가 엇갈려 방향이 뚜렷하지 않습니다. 수급이 붙는 종목 위주로 대응하세요."


def collect_universe(sess, log=print, skip=None):
    """스캔 대상(시총 상위). skip(관리·거래정지·경보 코드)은 아예 넣지 않는다."""
    skip = skip or set()
    found, rank = [], 0
    for market, top in (("KOSPI", KOSPI_TOP), ("KOSDAQ", KOSDAQ_TOP)):
        got = 0
        for page in (1, 2, 3):
            if got >= top:
                break
            d = get_json(sess, MARKET_VALUE_API.format(market=market, page=page))
            if not d:
                log("  ! %s p%d 수집 실패" % (market, page))
                continue
            for row in d.get("stocks") or []:
                if got >= top:
                    break
                if row.get("itemCode") in skip:
                    continue
                if not is_common_stock(row):
                    continue
                rank += 1
                got += 1
                base_price = analyst.to_float(row.get("closePrice"))
                base_chg = analyst.to_float(row.get("fluctuationsRatio"), 0.0)
                over = row.get("overMarketPriceInfo") or {}
                over_price = analyst.to_float(over.get("overPriceRaw") or over.get("overPrice"))
                over_date = str(over.get("localTradedAt") or "")[:10]
                use_over = (
                    row.get("marketStatus") != "OPEN"
                    and over.get("overMarketStatus") == "OPEN"
                    and over_price
                    and len(over_date) == 10
                )
                found.append({
                    "code": row["itemCode"],
                    "name": row.get("stockName") or row["itemCode"],
                    "market": "코스피" if market == "KOSPI" else "코스닥",
                    "rank": rank,
                    "price": over_price if use_over else base_price,
                    "change_pct": analyst.to_float(over.get("fluctuationsRatio"), base_chg) if use_over else base_chg,
                    "over_date": over_date if use_over else None,
                    "over_session": over.get("tradingSessionType") if use_over else None,
                    "volume": analyst.to_float(row.get("accumulatedTradingVolumeRaw")
                                               or row.get("accumulatedTradingVolume"), 0),
                    "trading_value": analyst.to_float(row.get("accumulatedTradingValueRaw")
                                                      or row.get("accumulatedTradingValue"), 0),
                    "market_value": analyst.to_float(row.get("marketValue")),
                })
            time.sleep(0.15)
        log("  %s 후보 %d종목" % (market, got))
    return found


# --------------------------------------------------- 관리종목·거래정지·경보

def alert_session():
    s = requests.Session()
    s.headers.update(ALERT_HEADERS)
    return s


def collect_management(sess, log=print):
    """네이버 증권 '관리종목' 목록 → {code: 종목명}."""
    out = {}
    for market in ("KOSPI", "KOSDAQ"):
        before = len(out)
        page = 1
        while True:
            d = get_json(sess, MANAGEMENT_API.format(market=market, page=page))
            if not d:
                log("  ! 관리종목 %s p%d 수집 실패" % (market, page))
                break
            for row in d.get("stocks") or []:
                code = row.get("itemCode")
                if code:
                    out[code] = row.get("stockName") or code
            if page * 100 >= (d.get("totalCount") or 0):
                break
            page += 1
            time.sleep(0.12)
        log("  관리종목 %s %d종목" % (market, len(out) - before))
    return out


def collect_alerts(sess, log=print):
    """'관리 · 거래정지 · 경보' 목록 → {code: {"kinds": [...], "halt": bool}}."""
    out = {}
    for alert, label in ALERT_KINDS:
        got, start = 0, 0
        while True:
            rows = get_json(sess, ALERT_API.format(start=start, alert=alert))
            if not rows:
                break
            for row in rows:
                code = row.get("itemcode")
                if not code:
                    continue
                info = out.setdefault(code, {"name": row.get("itemname") or code,
                                             "kinds": [], "halt": False})
                if label not in info["kinds"]:
                    info["kinds"].append(label)
                if (row.get("tradeStopYn") == "Y"
                        or str(row.get("manageStatusGb")) == "3"
                        or str(row.get("tradableStatus")) in ("halt", "stop")):
                    info["halt"] = True
            got += len(rows)
            if len(rows) < 100:
                break
            start += 100
        if got:
            log("  경보 %s %d종목" % (label, got))
    return out


def _market_value_rows(sess, market, workers=6):
    """시총 목록을 끝까지 페이지네이션해 전 종목 행을 모은다."""
    first = get_json(sess, MARKET_VALUE_API.format(market=market, page=1))
    if not first:
        return []
    total = first.get("totalCount") or 0
    pages = max(1, (int(total) + 99) // 100)
    rows = list(first.get("stocks") or [])
    urls = [MARKET_VALUE_API.format(market=market, page=p) for p in range(2, pages + 1)]
    if urls:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(lambda u: get_json(sess, u), urls):
                if res:
                    rows += res.get("stocks") or []
    return rows


def collect_all_stocks(sess, managed=None, alerts=None, log=print):
    """코스피·코스닥 전체 일반 종목 마스터(all_stocks) 행을 만든다."""
    managed = managed or {}
    alerts = alerts or {}
    today = time.strftime("%Y-%m-%d")
    out, excluded = [], set()
    for market in ("KOSPI", "KOSDAQ"):
        t0 = time.time()
        rows = _market_value_rows(sess, market)
        n = 0
        for row in rows:
            code = row.get("itemCode") or ""
            info = alerts.get(code) or {}
            halt = bool(info.get("halt")) or \
                (row.get("tradeStopType") or {}).get("name") == "HALTED" or \
                (row.get("tradableStatus") or "") in ("halt", "stop")
            kinds = list(info.get("kinds") or [])
            if code in managed and "관리종목" not in kinds:
                kinds.append("관리종목")
            if str(info.get("manageStatusGb") or "0") not in ("0", ""):
                # manageStatusGb 1·2·3 = 관리 지정 상태
                if "관리종목" not in kinds:
                    kinds.append("관리종목")
            is_managed = 1 if "관리종목" in kinds else 0
            status = "·".join(kinds + (["거래정지"] if halt else []))
            if is_managed or halt:
                excluded.add(code)
            if not is_common_stock(row, strict_code=False):
                continue
            name = (row.get("stockName") or code).strip()
            out.append({
                "code": code, "name": name,
                "market": "코스피" if market == "KOSPI" else "코스닥",
                "is_managed": is_managed, "is_suspended": 1 if halt else 0,
                "excluded": 1 if (is_managed or halt) else 0,
                "status": status, "choseong": choseong(name),
                "price": int(analyst.to_float(row.get("closePriceRaw")
                                              or row.get("closePrice"), 0) or 0),
                "change_pct": analyst.to_float(row.get("fluctuationsRatio"), 0.0),
                "market_value": int(analyst.to_float(row.get("marketValueRaw")
                                                     or row.get("marketValue"), 0) or 0),
                "updated_at": today,
            })
            n += 1
        log("  %s 전체 %d행 → 일반 종목 %d개 (%.1fs)" % (
            market, len(rows), n, time.time() - t0))
        time.sleep(0.1)
    return out, excluded


def save_all_stocks(conn, rows):
    cur = conn.cursor()
    cur.execute("DELETE FROM all_stocks")
    cur.executemany(
        "INSERT OR REPLACE INTO all_stocks(code,name,market,is_managed,is_suspended,"
        "excluded,status,choseong,price,change_pct,market_value,updated_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        [(r["code"], r["name"], r["market"], r["is_managed"], r["is_suspended"],
          r["excluded"], r["status"], r["choseong"], r["price"], r["change_pct"],
          r["market_value"], r["updated_at"]) for r in rows])
    conn.commit()


def purge_excluded(conn, codes, log=print):
    """관리·거래정지·경보 종목은 이전 수집분까지 흔적을 지운다."""
    codes = [c for c in set(codes or ()) if c]
    if not codes:
        return 0
    cur = conn.cursor()
    marks = ",".join("?" * len(codes))
    removed = 0
    for table in ("analysis", "stocks", "metrics", "fundamentals",
                  "sector_members", "universe", "bars", "candles_tf",
                  "flows", "news", "disclosures", "research"):
        try:
            cur.execute("DELETE FROM %s WHERE code IN (%s)" % (table, marks), codes)
            if table in ("stocks", "analysis"):
                removed = max(removed, cur.rowcount or 0)
        except sqlite3.Error:
            pass
    conn.commit()
    return removed


# ------------------------------------------------------------------ 종목 수집
def build_pattern_pool(conn, win=20, fwd=20, log=print):
    """★ 과거 유사 패턴 백테스트용 창(pool) 구축.

    160종목 × 일봉에서 20일 정규화 가격벡터와 이후 20일 결과를 저장한다.
    """
    from array import array
    t0 = time.time()
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS pattern_pool")
    cur.execute("CREATE TABLE pattern_pool (code TEXT NOT NULL, date TEXT NOT NULL,"
                " r5 REAL, r10 REAL, r20 REAL, volr REAL, vec BLOB, fwd BLOB,"
                " hit8 INTEGER, hit10 INTEGER, stop5 INTEGER, PRIMARY KEY(code, date))")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pool_r20 ON pattern_pool(r20)")
    names = [r[0] for r in cur.execute("SELECT code FROM stocks").fetchall()]
    rows = []
    for code in names:
        bars = [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
                for r in cur.execute("SELECT date,open,high,low,close,volume FROM bars "
                                     "WHERE code=? ORDER BY date", (code,)).fetchall()]
        if len(bars) < win + fwd + 5:
            continue
        for end in range(win - 1, len(bars) - fwd):
            vec, volr = analyst.pattern_vector(bars, end, win)
            base = bars[end]["c"] or 1
            ahead = bars[end + 1:end + fwd + 1]
            d = [round((ahead[k - 1]["c"] / base - 1) * 100, 2) for k in (1, 3, 5, 10, 20)]
            hi = max(a["h"] for a in ahead)
            lo = min(a["l"] for a in ahead)
            rows.append((code, bars[end]["d"], vec[4], vec[9], vec[19], volr,
                         array("f", vec).tobytes(), array("f", d).tobytes(),
                         1 if hi >= base * 1.08 else 0,
                         1 if hi >= base * 1.10 else 0,
                         1 if lo <= base * 0.95 else 0))
    cur.executemany("INSERT OR REPLACE INTO pattern_pool(code,date,r5,r10,r20,volr,"
                    "vec,fwd,hit8,hit10,stop5) VALUES(?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    log("    패턴 후보 %d개 (%d종목 · 20일 창 · 이후 20일 결과) %.1fs" % (
        len(rows), len(names), time.time() - t0))
    return len(rows)


def _index_closes(market, market_name):
    """분석 중인 종목 시장(코스피/코스닥) 지수 종가 시계열."""
    idx = {i.get("code"): i for i in (market or {}).get("indices") or []}
    code = "KOSPI" if "코스피" in (market_name or "") else "KOSDAQ"
    bars = (idx.get(code) or {}).get("bars") or []
    return [b[1] for b in bars if b and len(b) > 1]


def match_patterns(conn, bars, code, limit=500, top=40):
    """지금 20일 패턴과 비슷한 과거 구간을 찾아 백테스트 통계를 낸다."""
    from array import array
    if not bars or len(bars) < 40:
        return None
    try:
        n = conn.execute("SELECT COUNT(*) FROM pattern_pool").fetchone()[0]
    except sqlite3.Error:
        return None
    if not n:
        return None
    vec, _ = analyst.pattern_vector(bars, len(bars) - 1)
    r5, r10, r20 = vec[4], vec[9], vec[19]
    exclude_from = bars[-20]["d"]
    sql = ("SELECT code,date,vec,fwd,hit8,hit10,stop5 FROM pattern_pool "
           "WHERE NOT (code=? AND date>=?) AND abs(r20-?)<=6 AND abs(r10-?)<=6 "
           "ORDER BY ((r5-?)*(r5-?) + (r10-?)*(r10-?) + (r20-?)*(r20-?)) ASC LIMIT ?")
    try:
        raw = conn.execute(sql, (code, exclude_from, r20, r10,
                                 r5, r5, r10, r10, r20, r20, limit)).fetchall()
    except sqlite3.Error:
        return None
    rows = []
    for r in raw:
        pv = list(array("f", r[2]))
        fw = list(array("f", r[3]))
        rows.append({"code": r[0], "date": r[1], "vec": pv,
                     "d1": round(fw[0], 2), "d3": round(fw[1], 2), "d5": round(fw[2], 2),
                     "d10": round(fw[3], 2), "d20": round(fw[4], 2),
                     "hit8": r[4], "hit10": r[5], "stop5": r[6]})
    names = {r[0]: r[1] for r in conn.execute("SELECT code,name FROM stocks").fetchall()}
    for row in rows:
        row["name"] = names.get(row["code"], row["code"])
    return analyst.analog_stats(rows, vec, limit=top)


# ------------------------------------------------------------------ 종목 수집
def parse_metrics(d, consensus, flows, close):
    info = {i.get("code"): i for i in (d.get("totalInfos") or [])}

    def v(code):
        return (info.get(code) or {}).get("value")

    m = {
        "per": analyst.to_float(v("per")),
        "pbr": analyst.to_float(v("pbr")),
        "eps": analyst.to_float(v("eps")),
        "bps": analyst.to_float(v("bps")),
        "cns_per": analyst.to_float(v("cnsPer")),
        "cns_eps": analyst.to_float(v("cnsEps")),
        "foreign_rate": analyst.to_float(v("foreignRate")),
        "high52": analyst.to_float(v("highPriceOf52Weeks")),
        "low52": analyst.to_float(v("lowPriceOf52Weeks")),
        "dividend_yield": analyst.to_float(v("dividendYieldRatio")),
        "dividend": analyst.to_float(v("dividend")),
        "market_value_text": v("marketValue"),
        "trading_value": analyst.parse_amount(v("accumulatedTradingValue")),
        "per_date": (info.get("per") or {}).get("valueDesc"),
        "target": consensus.get("target"),
    }
    m["flow"] = analyst._flow_summary(flows, close)
    return m


def parse_finance(d, qfin=None):
    info = (d or {}).get("financeInfo") or {}
    titles = info.get("trTitleList") or []
    rows = {r.get("title"): (r.get("columns") or {}) for r in (info.get("rowList") or [])}

    def cell(title, key):
        c = (rows.get(title) or {}).get(key) or {}
        return analyst.to_float(c.get("value"))

    all_years = []
    for t in titles:
        key = t.get("key")
        all_years.append({
            "title": t.get("title"), "key": key,
            "forecast": t.get("isConsensus") == "Y",
            "revenue": cell("매출액", key), "op_income": cell("영업이익", key),
            "net_income": cell("당기순이익", key),
            "controlling_ni": cell("지배주주순이익", key),
            "op_margin": cell("영업이익률", key), "net_margin": cell("순이익률", key),
            "roe": cell("ROE", key), "debt_ratio": cell("부채비율", key),
            "current_ratio": cell("당좌비율", key), "retained_ratio": cell("유보율", key),
            "eps": cell("EPS", key), "per": cell("PER", key), "pbr": cell("PBR", key),
            "bps": cell("BPS", key),
        })
    actual = [y for y in all_years if not y["forecast"]]
    years = actual if len(actual) >= 2 else all_years
    return {"years": years, "all_years": all_years,
            "quarters": parse_quarters(qfin),
            "forecast": next((y for y in all_years if y["forecast"]), None)}


def parse_quarters(qfin):
    """finance/summary의 분기 손익 → [{key,title,forecast,revenue,op_income}].

    네이버는 최근 4개 분기만 주고 마지막 분기는 컨센서스인 경우가 있다.
    실적(비컨센서스) 분기만으로 직전분기 대비(QoQ) 성장을 계산한다.
    """
    q = ((qfin or {}).get("chartIncomeStatement") or {}).get("quarter") or {}
    cols = q.get("columns") or []
    if len(cols) < 2:
        return []
    titles = q.get("trTitleList") or []
    labels = (cols[0] or [])[1:]
    series = {}
    for row in cols[1:]:
        if row:
            series[str(row[0])] = (row[1:] or [])
    out = []
    for i, lab in enumerate(labels):
        meta = titles[i] if i < len(titles) else {}

        def val(name):
            arr = series.get(name) or []
            return analyst.to_float(arr[i]) if i < len(arr) else None

        rev, op = val("매출액"), val("영업이익")
        if rev is None and op is None:
            continue
        out.append({"key": meta.get("key"), "title": lab,
                    "forecast": meta.get("isConsensus") == "Y",
                    "revenue": rev, "op_income": op})
    return out


def collect_stock(sess, item, log=print, min_bars=60):
    """한 종목의 원자료를 모은다.

    min_bars: 배치 스캔은 60(퀄리티), 라이브 단일 조회는 5 — 신규상장주도 볼 수 있게.
    """
    code = item["code"]
    bars = get_chart(sess, code, 500, "day")
    if len(bars) < max(5, int(min_bars or 60)):
        return {"item": item, "error": "no bars"}
    over_date = item.get("over_date")
    over_price = analyst.to_float(item.get("price"))
    if over_date and over_price and bars:
        if bars[-1]["d"] < over_date:
            bars.append({
                "d": over_date,
                "o": over_price,
                "h": over_price,
                "l": over_price,
                "c": over_price,
                "v": int(item.get("volume") or 0),
            })
        elif bars[-1]["d"] == over_date:
            bars[-1]["c"] = over_price
            bars[-1]["h"] = max(bars[-1]["h"], over_price)
            bars[-1]["l"] = min(bars[-1]["l"], over_price)
    weekly = get_chart(sess, code, 260, "week")
    monthly = get_chart(sess, code, 240, "month")
    # 네이버가 비우거나 막으면 일봉에서 직접 집계한다
    if len(weekly) < 20:
        weekly = analyst.aggregate_weekly(bars)
    if len(monthly) < 12:
        monthly = analyst.aggregate_monthly(weekly or bars)
    integ = get_json(sess, INTEGRATION.format(code=code)) or {}
    fin = get_json(sess, FINANCE.format(code=code)) or {}
    # 분기 손익(최근 4개 분기) — 재무 조회는 가볍게: 1회·3초 타임아웃, 실패해도 넘어간다
    qfin = get_json(sess, FIN_SUMMARY.format(code=code), tries=1, timeout=3) or {}
    trend = get_json(sess, TREND.format(code=code)) or []
    news_raw = get_json(sess, NEWS.format(code=code)) or []
    disc = get_json(sess, DISCLOSURE.format(code=code)) or []

    close = bars[-1]["c"]
    flows = []
    for row in trend if isinstance(trend, list) else []:
        bd = str(row.get("bizdate") or "")
        flows.append({
            "date": "%s-%s-%s" % (bd[:4], bd[4:6], bd[6:8]) if len(bd) == 8 else bd,
            "foreign": int(analyst.to_float(row.get("foreignerPureBuyQuant"), 0)),
            "organ": int(analyst.to_float(row.get("organPureBuyQuant"), 0)),
            "individual": int(analyst.to_float(row.get("individualPureBuyQuant"), 0)),
            "foreign_rate": analyst.to_float(row.get("foreignerHoldRatio")),
            "close": analyst.to_float(row.get("closePrice")),
            "volume": int(analyst.to_float(row.get("accumulatedTradingVolume"), 0)),
        })

    research = []
    for r in integ.get("researches") or []:
        wdt = str(r.get("wdt") or "")
        research.append({"dt": "%s-%s-%s" % (wdt[:4], wdt[4:6], wdt[6:8]) if len(wdt) == 8 else wdt,
                         "title": html.unescape(r.get("tit") or ""),
                         "broker": r.get("bnm") or ""})
    research.sort(key=lambda x: x["dt"], reverse=True)

    cons = integ.get("consensusInfo") or {}
    consensus = {
        "target": analyst.to_float(cons.get("priceTargetMean")),
        "recomm": analyst.to_float(cons.get("recommMean")),
        "date": cons.get("createDate"),
    }

    news = []
    for group in news_raw if isinstance(news_raw, list) else []:
        for it in (group.get("items") or []):
            dt = str(it.get("datetime") or "")
            news.append({
                "dt": "%s-%s-%s %s:%s" % (dt[:4], dt[4:6], dt[6:8], dt[8:10], dt[10:12])
                if len(dt) >= 12 else dt,
                "title": html.unescape(it.get("title") or ""),
                "office": it.get("officeName") or "",
                "url": it.get("mobileNewsUrl") or "",
            })
    news.sort(key=lambda x: x["dt"], reverse=True)

    discs = []
    for it in disc if isinstance(disc, list) else []:
        discs.append({"dt": str(it.get("datetime") or "")[:16].replace("T", " "),
                      "title": it.get("title") or "", "author": it.get("author") or ""})
    discs.sort(key=lambda x: x["dt"], reverse=True)

    fundamentals = parse_finance(fin, qfin)
    metrics = parse_metrics(integ, consensus, flows, close)
    latest = next((y for y in reversed(fundamentals["years"])
                   if y.get("roe") is not None), None) or {}
    if metrics.get("roe") is None:
        metrics["roe"] = latest.get("roe")
    metrics["op_margin"] = latest.get("op_margin")
    metrics["debt_ratio"] = latest.get("debt_ratio")
    metrics["net_income"] = latest.get("net_income")
    if metrics.get("foreign_rate") is None and flows:
        metrics["foreign_rate"] = flows[0].get("foreign_rate")

    return {"item": item, "bars": bars, "weekly": weekly[-260:],
            "monthly": monthly[-240:], "metrics": metrics,
            "fundamentals": fundamentals, "flows": flows, "news": news,
            "disclosures": discs, "research": research, "consensus": consensus,
            "industry_no": str(integ.get("industryCode") or "")}


# -------------------------------------------------------------------- 저장/분석
def store(conn, res, market, groups=None):
    item = res["item"]
    code = item["code"]
    cur = conn.cursor()
    bars = res["bars"]
    trade_date = bars[-1]["d"]
    ind_no = res.get("industry_no") or ""
    ind_name = ((groups or {}).get(ind_no) or {}).get("name") or ""
    # 네이버 업종 원본(raw)을 남기고, 화면·분석용으로는 실전 연관 섹터를 쓴다
    # (에스피지는 원본 '전기제품' 283 → 화면 '로봇' T_ROBOT. 매핑이 바뀌어도 재계산 가능)
    raw_no, raw_name = ind_no, ind_name
    ind_no, ind_name = sectors.resolve(raw_no, code, raw_name, item.get("name") or "")
    cur.execute(
        "INSERT OR REPLACE INTO stocks(code,name,market,price,change_pct,volume,"
        "trading_value,market_value,trade_date,industry_no,industry_name,"
        "raw_industry_no,raw_industry_name) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (code, item["name"], item["market"], int(bars[-1]["c"]),
         analyst.to_float(item.get("change_pct"), 0.0), int(bars[-1]["v"]),
         int(item.get("trading_value") or 0), int(item.get("market_value") or 0), trade_date,
         ind_no, ind_name, raw_no, raw_name))
    if ind_no:
        cur.execute("INSERT OR REPLACE INTO sector_members(sector_no,sector_name,code) "
                    "VALUES(?,?,?)", (ind_no, ind_name, code))
    cur.execute("DELETE FROM bars WHERE code=?", (code,))
    cur.executemany("INSERT OR REPLACE INTO bars(code,date,open,high,low,close,volume) "
                    "VALUES(?,?,?,?,?,?,?)",
                    [(code, b["d"], b["o"], b["h"], b["l"], b["c"], b["v"])
                     for b in bars[-500:]])
    cur.execute("DELETE FROM candles_tf WHERE code=?", (code,))
    tf_rows = []
    for tf_key, tf_name in (("weekly", "W"), ("monthly", "M")):
        tf_rows += [(code, tf_name, b["d"], b["o"], b["h"], b["l"], b["c"], b["v"])
                    for b in res.get(tf_key) or []]
    cur.executemany("INSERT OR REPLACE INTO candles_tf(code,tf,date,open,high,low,"
                    "close,volume) VALUES(?,?,?,?,?,?,?,?)", tf_rows)
    cur.execute("INSERT OR REPLACE INTO metrics(code,json) VALUES(?,?)",
                (code, json.dumps(res["metrics"], ensure_ascii=False)))
    cur.execute("INSERT OR REPLACE INTO fundamentals(code,json) VALUES(?,?)",
                (code, json.dumps(res["fundamentals"], ensure_ascii=False)))
    cur.execute("DELETE FROM flows WHERE code=?", (code,))
    cur.executemany("INSERT OR REPLACE INTO flows(code,date,frgn,organ,indiv,"
                    "foreign_rate,close,volume) VALUES(?,?,?,?,?,?,?,?)",
                    [(code, f["date"], f["foreign"], f["organ"], f["individual"],
                      f.get("foreign_rate"), int(f["close"] or 0), f["volume"])
                     for f in res["flows"]])
    cur.execute("DELETE FROM news WHERE code=?", (code,))
    cur.executemany("INSERT OR REPLACE INTO news(code,dt,title,office,url) VALUES(?,?,?,?,?)",
                    [(code, n["dt"], n["title"], n["office"], n["url"]) for n in res["news"]])
    cur.execute("DELETE FROM disclosures WHERE code=?", (code,))
    cur.executemany("INSERT OR REPLACE INTO disclosures(code,dt,title,author) "
                    "VALUES(?,?,?,?)",
                    [(code, d["dt"], d["title"], d["author"]) for d in res["disclosures"]])
    cur.execute("DELETE FROM research WHERE code=?", (code,))
    cur.executemany("INSERT OR REPLACE INTO research(code,dt,title,broker) "
                    "VALUES(?,?,?,?)",
                    [(code, r["dt"], r["title"], r["broker"]) for r in res["research"]])
    conn.commit()

    a = analyst.analyze_stock(item, bars, res["metrics"], res["fundamentals"],
                              res["flows"], res["news"], res["disclosures"],
                              res["research"], res["consensus"],
                              regime=market.get("regime"),
                              weekly=res.get("weekly"), monthly=res.get("monthly"),
                              index_closes=_index_closes(market, item.get("market")))
    if a:
        a["industry"] = ind_name
        a["industry_no"] = ind_no
        cur.execute("INSERT OR REPLACE INTO analysis(code,trade_date,score,json) "
                    "VALUES(?,?,?,?)",
                    (code, a["trade_date"], a["score"], json.dumps(a, ensure_ascii=False)))
        conn.commit()
    return a


def _tf_bars(cur, code, tf):
    return [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
            for r in cur.execute("SELECT date,open,high,low,close,volume FROM candles_tf "
                                 "WHERE code=? AND tf=? ORDER BY date", (code, tf)).fetchall()]


def log_mlp_horizons(model):
    """5구간(D+1·D+3·D+5·D+10·D+20) 학습 결과를 한 줄씩 남긴다."""
    if not model:
        return
    vh = model.get("val_h") or {}
    bits = []
    for k in ("d1", "d3", "d5", "d10", "d20"):
        m = vh.get(k) or {}
        bits.append("D+%s AUC %s·적중 %s%%(평균 %s%%)" % (
            k[1:], m.get("auc"), m.get("acc"), m.get("base")))
    print("    MLP 구간별 검증: " + " · ".join(bits))
    print("    MLP 보정(Platt): %s" % model.get("calib"))
    c = model.get("cnn") or {}
    if c:
        ch = c.get("val_h") or {}
        print("    1D CNN 구간별 검증: " + " · ".join(
            "D+%s AUC %s" % (k[1:], (ch.get(k) or {}).get("auc"))
            for k in ("d1", "d3", "d5", "d10", "d20")))
        print("    1D CNN 안전장치: 비중 %s%% (%s) · 앙상블 D+5 AUC %s vs MLP %s" % (
            int(round(float(c.get("weight") or 0) * 100)),
            "활성" if c.get("active") else "대기(MLP 100%)",
            ((c.get("auc_ens") or {}).get("d5") or {}).get(str(c.get("weight"))),
            (c.get("auc_mlp") or {}).get("d5")))


def log_rise_mix(conn):
    """제리 예상 상승 시점 분포 — 재분석 결과가 한쪽으로 몰렸는지 확인용."""
    from collections import Counter
    cnt = Counter()
    for (raw,) in conn.execute("SELECT json FROM analysis").fetchall():
        try:
            a = json.loads(raw)
        except (TypeError, ValueError):
            continue
        cnt[((a.get("rise") or {}).get("rise_window")) or "-"] += 1
    if cnt:
        print("    제리 예상 상승 시점: " + " · ".join(
            "%s %d" % (k, v) for k, v in cnt.most_common()))



# ---------------------------------------------------- 한 달 뒤 예상가 경량 테이블
FORECAST_TABLE_SQL = """CREATE TABLE IF NOT EXISTS forecast_20d (
    code TEXT PRIMARY KEY, name TEXT, market TEXT,
    price REAL, change_pct REAL, score INTEGER,
    prob_d20 INTEGER, ret_d20 REAL,
    pred_20d_price REAL, pred_20d_ret REAL, pred_20d_low REAL, pred_20d_high REAL,
    band_pct REAL, trade_date TEXT, updated_at TEXT
);"""
FORECAST_COLS = ("code", "name", "market", "price", "change_pct", "score", "prob_d20",
                 "ret_d20", "pred_20d_price", "pred_20d_ret", "pred_20d_low",
                 "pred_20d_high", "band_pct", "trade_date", "updated_at")
JERRY_KEEP_KEYS = ("jerry_signal", "jerry_updated", "note_paras", "comment", "summary")


def ensure_forecast_table(conn):
    conn.execute(FORECAST_TABLE_SQL)
    return conn


def forecast_row_from_a(a):
    """분석 결과(dict a)의 forecast_20d → forecast_20d 테이블 행(dict)."""
    if not a:
        return None
    f = a.get("forecast_20d")
    if not f or f.get("price") is None:
        return None
    return {
        "code": a.get("code"), "name": a.get("name"), "market": a.get("market"),
        "price": a.get("price"), "change_pct": a.get("change_pct"),
        "score": a.get("score"), "prob_d20": f.get("prob"),
        "ret_d20": f.get("ret"), "pred_20d_price": f.get("price"),
        "pred_20d_ret": f.get("ret"), "pred_20d_low": f.get("low"),
        "pred_20d_high": f.get("high"), "band_pct": f.get("band_pct"),
        "trade_date": a.get("trade_date"), "updated_at": _now(),
    }


def save_forecast_row(cur, a):
    """analyst 결과 1건을 forecast_20d 테이블에 저장(있으면 교체)."""
    r = forecast_row_from_a(a)
    if not r:
        return None
    cur.execute(
        "INSERT OR REPLACE INTO forecast_20d(" + ",".join(FORECAST_COLS) + ") "
        "VALUES(" + ",".join("?" * len(FORECAST_COLS)) + ")",
        tuple(r[c] for c in FORECAST_COLS))
    return r


def carry_jerry(old, a, check_date=True):
    """재분석 결과 a를 쓰기 직전, 기존 행에 있던 제리 최종 판단을 그대로 얹는다.

    기준일이 같은 날의 판단만 유지한다(check_date=False면 날짜와 무관하게 유지 — 미국판은
    apply_jerry가 jerry_updated를 비워 둔 행이 있다). 저장된 note_paras·comment·score를
    엔진 재계산 결과로 덮어쓰지 않게 한다.
    """
    if not isinstance(old, dict) or not isinstance(a, dict):
        return a
    if not old.get("jerry_updated") and not old.get("jerry_signal"):
        return a
    if check_date:
        ju = str(old.get("jerry_updated") or "")[:10]
        td = str(a.get("trade_date") or "")[:10]
        if not ju or ju != td:
            return a
    for k in JERRY_KEEP_KEYS:
        if k in old:
            a[k] = old[k]
    if old.get("score") is not None:
        a["engine_score"] = old.get("engine_score", a.get("score"))
        a["score"] = old["score"]
        if isinstance(a.get("scores"), dict):
            a["scores"]["total"] = old["score"]
    analyst.sync_stance(a)          # 점수가 바뀌면 7단계 등급도 같이 맞춘다
    return a


def rebuild(conn):
    """DB의 원자료만으로 분석을 다시 계산한다."""
    cur = conn.cursor()
    regime = "혼조"
    market = {}
    try:
        market = json.loads((cur.execute("SELECT v FROM meta WHERE k=?", ("market",)).fetchone() or ["{}"])[0] or "{}")
        regime = market.get("regime") or "혼조"
    except Exception:                                       # noqa: BLE001
        pass
    ensure_forecast_table(conn)                         # 한 달 뒤 예상가 경량 테이블
    mlp_model_data = ml_model.load_model(conn)          # 자가학습 신경망 가중치(1회 로드)
    review_rules = review_learner.load_rules(conn)      # 적중·손절 복기 학습 규칙(1회 로드)
    codes = [r[0] for r in cur.execute("SELECT code FROM stocks").fetchall()]
    n = 0
    for code in codes:
        bars = [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
                for r in cur.execute(
                    "SELECT date,open,high,low,close,volume FROM bars WHERE code=? "
                    "ORDER BY date", (code,)).fetchall()]
        row = cur.execute("SELECT name,market,industry_no,industry_name,"
                          "COALESCE(raw_industry_no,''), COALESCE(raw_industry_name,'') "
                          "FROM stocks WHERE code=?", (code,)).fetchone()
        if not row or len(bars) < 30:
            continue
        weekly = _tf_bars(cur, code, "W")
        monthly = _tf_bars(cur, code, "M")
        # 원본 네이버 업종(raw)이 있으면 그것으로 섹터를 다시 계산한다
        base_no = row[4] or row[2] or ""
        base_nm = row[5] or row[3] or ""
        sec_no, sec_nm = sectors.resolve(base_no, code, base_nm, row[0] or "")
        if (row[2] or "") != sec_no or (row[3] or "") != sec_nm or (row[4] or "") != base_no:
            cur.execute("UPDATE stocks SET industry_no=?, industry_name=?,"
                        "raw_industry_no=?, raw_industry_name=? WHERE code=?",
                        (sec_no, sec_nm, base_no, base_nm, code))
        item = {"code": code, "name": row[0], "market": row[1],
                "industry_no": sec_no, "industry_name": sec_nm}
        mrow = cur.execute("SELECT json FROM metrics WHERE code=?", (code,)).fetchone()
        frow = cur.execute("SELECT json FROM fundamentals WHERE code=?", (code,)).fetchone()
        metrics = json.loads(mrow[0]) if mrow else {}
        fund = json.loads(frow[0]) if frow else {}
        flows = [{"date": r[0], "foreign": r[1], "organ": r[2], "individual": r[3],
                  "foreign_rate": r[4], "close": r[5], "volume": r[6]}
                 for r in cur.execute("SELECT date,frgn,organ,indiv,foreign_rate,"
                                      "close,volume FROM flows WHERE code=? ORDER BY date DESC",
                                      (code,)).fetchall()]
        news = [{"dt": r[0], "title": r[1], "office": r[2], "url": r[3]}
                for r in cur.execute("SELECT dt,title,office,url FROM news WHERE code=? "
                                     "ORDER BY dt DESC", (code,)).fetchall()]
        discs = [{"dt": r[0], "title": r[1], "author": r[2]}
                 for r in cur.execute("SELECT dt,title,author FROM disclosures WHERE code=? "
                                      "ORDER BY dt DESC", (code,)).fetchall()]
        research = [{"dt": r[0], "title": r[1], "broker": r[2]}
                    for r in cur.execute("SELECT dt,title,broker FROM research WHERE code=? "
                                         "ORDER BY dt DESC", (code,)).fetchall()]
        consensus = {"target": metrics.get("target"), "recomm": None, "date": None}
        close = bars[-1]["c"]
        metrics["flow"] = analyst._flow_summary(flows, close)
        analog = match_patterns(conn, bars, code)
        # 제리 판단·재료 신호도 신경망 입력으로 — 오늘의 뉴스·공시·리포트·수급·모멘텀
        jsig = analyst.jerry_signal(bars, flows, news, discs, research, consensus)
        mlp = ml_model.predict_for_bars(bars, mlp_model_data, jerry_signal=jsig,
                                        news=news, disclosures=discs, research=research)
        a = analyst.analyze_stock(item, bars, metrics, fund, flows, news, discs,
                                  research, consensus, regime=regime,
                                  weekly=weekly, monthly=monthly, analog=analog,
                                  index_closes=_index_closes(market, item.get("market")),
                                  mlp=mlp, review_rules=review_rules)
        if a:
            a["industry"] = sec_nm
            a["industry_no"] = sec_no
            # 재분석으로 덮기 전에 같은 기준일의 제리 최종 판단을 유지한다
            try:
                orow = cur.execute("SELECT json FROM analysis WHERE code=?",
                                   (code,)).fetchone()
                if orow and orow[0]:
                    a = carry_jerry(json.loads(orow[0]), a, check_date=True)
            except (TypeError, ValueError):
                pass
            cur.execute("INSERT OR REPLACE INTO analysis(code,trade_date,score,json) "
                        "VALUES(?,?,?,?)",
                        (code, a["trade_date"], a["score"],
                         json.dumps(a, ensure_ascii=False)))
            try:
                save_forecast_row(cur, a)
            except sqlite3.Error:
                pass
            n += 1
    conn.commit()
    return n


def _now():
    return time.strftime("%Y-%m-%d %H:%M")


def _trade_date(conn):
    """meta의 기준일, 없으면 일봉의 마지막 날짜."""
    row = conn.execute("SELECT v FROM meta WHERE k='trade_date'").fetchone()
    if row and row[0]:
        return row[0]
    row = conn.execute("SELECT MAX(date) FROM bars").fetchone()
    return (row or [None])[0]


def _stage_defaults(rec_price, swing):
    """가격 비율로 만드는 기본 3단 목표가 — 예전 행 백필용(단타 +3% · 스윙 · 중장기 +12%)."""
    rec, sw = int(rec_price or 0), int(swing or 0)
    if not sw and rec:
        sw = int(round(rec * 1.05))
    day = int(round(rec * 1.03)) if rec else (int(round(sw * 0.98)) if sw else 0)
    long_t = int(round(max(sw * 1.10, rec * 1.15))) if (sw or rec) else 0
    if rec and day <= rec:
        day = int(round(rec * 1.01))
    if sw and day >= sw:
        day = max(int(round(rec * 1.005)) if rec else 0, int(round(sw * 0.985)))
    if sw and long_t <= sw:
        long_t = int(round(sw * 1.10))
    return day, sw, long_t


def backfill_stage_targets(conn, log=None):
    """3단 목표가 컬럼이 비어 있는 기존 행을 가격 비율로 채운다(반복 실행 안전).

    실제 당시의 당일·중장기 목표가는 남아 있지 않으므로, 추천가와 2차 목표가에서
    단타 +3%·중장기 +12% 수준의 합리적 기본값을 만들어 넣는다. 새로 기록되는 추천은
    analyst.stage_targets()가 계산한 실제 3단 목표가로 들어간다.
    제리가 목표가(target_price)를 직접 고친 pending 추천은 2차 목표를 그 값에 맞춘다.
    """
    cur = conn.cursor()
    n = 0
    try:
        rows = cur.execute(
            "SELECT id,rec_price,target_price,target_swing,target_day,target_long "
            "FROM recommendation_history WHERE target_day IS NULL OR target_swing IS NULL "
            "OR target_long IS NULL OR hit_stage IS NULL").fetchall()
    except sqlite3.Error:
        return 0
    for rid, rec, tp, tsw, td, tl in rows:
        day, sw, long_t = _stage_defaults(rec or tp, tsw or tp)
        cur.execute(
            "UPDATE recommendation_history SET "
            "target_swing=COALESCE(target_swing,?), target_day=COALESCE(target_day,?), "
            "target_long=COALESCE(target_long,?), "
            "hit_day=COALESCE(hit_day,0), hit_swing=COALESCE(hit_swing,0), "
            "hit_long=COALESCE(hit_long,0), "
            "hit_stage=COALESCE(hit_stage, CASE status WHEN 'hit_target' THEN 'swing' "
            "WHEN 'hit_stop' THEN 'stop' WHEN 'expired' THEN 'expired' ELSE 'pending' END) "
            "WHERE id=?", (sw, day, long_t, rid))
        n += 1
    # 제리가 목표가를 직접 고친 pending 추천 → 2차 목표를 그 값으로 맞추고 순서만 보정
    try:
        rows = cur.execute(
            "SELECT id,rec_price,target_price,target_day,target_long FROM recommendation_history "
            "WHERE status='pending' AND target_price IS NOT NULL "
            "AND COALESCE(target_swing,-1)<>COALESCE(target_price,-2)").fetchall()
    except sqlite3.Error:
        rows = []
    for rid, rec, tp, td, tl in rows:
        sw = int(round(float(tp)))
        day = int(td or 0) or int(round(float(rec or sw) * 1.03))
        long_t = int(tl or 0) or int(round(max(sw * 1.06, float(rec or sw) * 1.12)))
        if day >= sw:
            day = max(int(round(float(rec or sw) * 1.005)), int(round(sw * 0.985)))
        if long_t <= sw:
            long_t = int(round(sw * 1.06))
        cur.execute("UPDATE recommendation_history SET target_swing=?, target_day=?, "
                    "target_long=? WHERE id=?", (sw, day, long_t, rid))
        n += 1
    if n:
        conn.commit()
        if log:
            log("    3단 목표가 백필·정렬: %d건(단타·스윙·중장기)" % n)
    return n


def _scan_stages(bars, day_t, swing_t, long_t, stop):
    """일봉을 순차 탐색해 단계별 목표 도달 사실을 모은다.

    · 1차 당일 단타: 첫 거래일(추천 다음 날) 고가 ≥ target_day
    · 2차 스윙: 기간 내 고가 ≥ target_swing
    · 3차 중장기: 기간 내 고가 ≥ target_long (live는 60거래일까지 이어서 본다)
    같은 날 목표가와 손절가를 함께 건드리면 시가에서 가까운 쪽이 먼저 닿은 것으로 본다.
    """
    out = {"hit_day": 0, "hit_swing": 0, "hit_long": 0,
           "day_date": None, "swing_date": None, "long_date": None,
           "day_idx": None, "swing_idx": None, "long_idx": None,
           "stop_idx": None, "stop_bar": None, "flip": 0, "hi": None, "lo": None}
    for i, b in enumerate(bars, 1):
        _d, o, h, l, _c, _v = b
        if out["stop_idx"] is not None:      # 손절로 포지션이 정리된 뒤의 터치는 성과가 아니다
            break
        out["hi"] = h if out["hi"] is None else max(out["hi"], h)
        out["lo"] = l if out["lo"] is None else min(out["lo"], l)
        if day_t and i == 1 and h >= day_t and not out["hit_day"]:
            out["hit_day"], out["day_date"], out["day_idx"] = 1, _d, i
        if swing_t and h >= swing_t and not out["hit_swing"]:
            out["hit_swing"], out["swing_date"], out["swing_idx"] = 1, _d, i
        if long_t and h >= long_t and not out["hit_long"]:
            out["hit_long"], out["long_date"], out["long_idx"] = 1, _d, i
        if stop and l <= stop and out["stop_idx"] is None:
            out["stop_idx"], out["stop_bar"] = i, b
    if out["swing_idx"] and out["stop_idx"] and out["swing_idx"] == out["stop_idx"]:
        out["flip"] = 1
    return out


def _stage_name(status, hd, hs, hl):
    """달성 단계 요약 — none / day / swing / long / stop / expired / pending."""
    if hl:
        return "long"
    if hs:
        return "swing"
    if hd:
        return "day"
    if status == "hit_stop":
        return "stop"
    if status == "expired":
        return "expired"
    return "pending"


def refresh_today_targets(conn, trade_date=None, log=None):
    """아직 하루도 지나지 않은 오늘 추천의 3단 목표가를 리포트로 다시 계산해 맞춘다.

    3단계 배포 전에 기록된 당일 추천은 가격 비율 기본값(단타 +3%·중장기 +12%)이 들어 있어
    실제 당일 단타·중장기 목표가로 한 번 바꿔 준다. 이미 채점이 시작된 행은 건드리지 않는다.
    """
    cur = conn.cursor()
    trade_date = trade_date or _trade_date(conn)
    if not trade_date:
        return 0
    try:
        rows = cur.execute(
            "SELECT id,code FROM recommendation_history WHERE rec_date=? AND source='live' "
            "AND COALESCE(hold_days,0)=0 AND COALESCE(hit_day,0)=0 AND COALESCE(hit_swing,0)=0",
            (trade_date,)).fetchall()
    except sqlite3.Error:
        return 0
    n = 0
    for rid, code in rows:
        row = cur.execute("SELECT json FROM analysis WHERE code=?", (code,)).fetchone()
        if not row or not row[0]:
            continue
        try:
            a = json.loads(row[0])
        except (TypeError, ValueError):
            continue
        st = analyst.stage_targets(a)
        if not st:
            continue
        cur.execute("UPDATE recommendation_history SET target_day=?, target_long=?, "
                    "review_note=? WHERE id=?",
                    (st["target_day"], st["target_long"],
                     analyst.rec_review_note({
                         "status": "pending", "days": 0,
                         "rec_price": a.get("price"),
                         "target_price": st["target_swing"],
                         "target_day": st["target_day"],
                         "target_swing": st["target_swing"],
                         "target_long": st["target_long"],
                         "stop_price": (a.get("scenario") or {}).get("stop"),
                         "score": a.get("score"), "source": "live"}), rid))
        n += 1
    if n:
        conn.commit()
        if log:
            log("    오늘 추천 3단 목표가 확정: %d건" % n)
    return n


def _rescore_existing_stages(conn, log=None):
    """이미 채점이 끝난 예전 행의 3단계 도달 사실만 일봉으로 다시 확인한다(1회성).

    status·수익률·해결일은 건드리지 않고 hit_day·hit_swing·hit_long·단계 날짜만 채운다.
    일봉이 남아 있지 않은 행은 백필 기본값을 유지한다(다시 채점하지 않는다).
    """
    cur = conn.cursor()
    try:
        rows = cur.execute(
            "SELECT id,rec_date,code,name,rec_price,target_day,target_swing,target_long,"
            "stop_price,status FROM recommendation_history "
            "WHERE status<>'pending' ORDER BY rec_date").fetchall()
    except sqlite3.Error:
        return 0
    n = 0
    for (rid, rec_date, code, name, rec_price, day_t, swing_t, long_t,
         stop, status) in rows:
        bars = cur.execute("SELECT date,open,high,low,close,volume FROM bars "
                           "WHERE code=? AND date>? ORDER BY date LIMIT ?",
                           (code, rec_date, REC_HORIZON)).fetchall()
        if not bars:
            continue
        sc = _scan_stages(bars, day_t, swing_t, long_t, stop)
        stage = _stage_name(status, sc["hit_day"], sc["hit_swing"], sc["hit_long"])
        cur.execute(
            "UPDATE recommendation_history SET hit_day=?, hit_swing=?, hit_long=?, "
            "hit_stage=?, resolved_day_date=?, resolved_swing_date=?, "
            "resolved_long_date=?, days_day=?, days_swing=?, days_long=?, stop_date=? "
            "WHERE id=?",
            (sc["hit_day"], sc["hit_swing"], sc["hit_long"], stage,
             sc["day_date"], sc["swing_date"], sc["long_date"],
             sc["day_idx"], sc["swing_idx"], sc["long_idx"],
             (sc["stop_bar"][0] if sc["stop_bar"] else None), rid))
        n += 1
    conn.commit()
    if log and n:
        log("    기존 추천 3단계 채점 복원: %d건" % n)
    return n


def trading_dates(conn):
    """거래일 달력(오름차순) — 지수 일봉과 종목 일봉의 날짜를 합친다."""
    ds = set()
    for tbl in ("index_bars", "bars"):
        try:
            for (d,) in conn.execute("SELECT DISTINCT date FROM %s" % tbl):
                if d:
                    ds.add(str(d)[:10])
        except sqlite3.Error:
            pass
    return sorted(ds)


def recent_live_codes(conn, trade_date, days=REC_DEDUP_DAYS):
    """trade_date 이전 days 거래일 안에 이미 live로 채택된 종목 코드 집합.

    같은 종목이 5거래일 안에 반복 추천돼 추천 이력이 한 종목으로 쏠리지 않게
    막는 단기 중복 제한의 기준이다. 같은 날(rec_date == trade_date) 기존 행은
    (rec_date, code) 유니크 키라 INSERT OR IGNORE가 거르므로 여기서 막지 않는다
    — 같은 날 재스캔은 같은 종목을 그대로 다시 고르게 둔다.
    """
    if not trade_date:
        return set()
    td = str(trade_date)[:10]
    try:
        recs = conn.execute(
            "SELECT DISTINCT rec_date, code FROM recommendation_history "
            "WHERE source='live' AND rec_date<?", (td,)).fetchall()
    except sqlite3.Error:
        return set()
    if not recs:
        return set()
    cal = set(trading_dates(conn))
    cal.update(str(r[0])[:10] for r in recs if r[0])
    order = sorted(cal)
    pos = {d: i for i, d in enumerate(order)}
    ti = pos[td] if td in pos else len(order)
    blocked = set()
    for d, code in recs:
        if ti - pos[str(d)[:10]] <= days:
            blocked.add(code)
    return blocked


def record_recommendations(conn, trade_date=None, log=print):
    """그날의 Top Pick(종합 상위 15 + 65점 이상)을 'pending'으로 기록한다.

    (rec_date, code) 유니크 키라 같은 날 다시 스캔해도 처음 기록이 유지된다.
    단기 중복 추천 제한 — 같은 종목이 직전 live 채택일로부터 REC_DEDUP_DAYS(5)
    거래일 안에 이미 있으면 새 행을 쌓지 않고, 그만큼 다음 순위 종목으로 채운다.
    3단 목표가(1차 당일 단타 · 2차 스윙 · 3차 중장기)를 함께 남겨 이후 단계별로 채점한다.
    """
    cur = conn.cursor()
    trade_date = trade_date or _trade_date(conn)
    if not trade_date:
        return 0
    blocked = recent_live_codes(conn, trade_date)
    rows = cur.execute("SELECT code,score,json FROM analysis "
                       "ORDER BY score DESC").fetchall()
    now, seen, picks = _now(), set(), []
    skipped = []
    for code, score, raw in rows:
        if len(picks) >= REC_MAX:
            break
        if len(picks) >= REC_TOP and (score or 0) < REC_MIN_SCORE:
            break
        if code in seen:
            continue
        if code in blocked:
            seen.add(code)
            skipped.append(code)
            continue
        try:
            a = json.loads(raw)
        except (TypeError, ValueError):
            continue
        sc = a.get("scenario") or {}
        if not sc.get("target1") or not sc.get("stop"):
            continue
        st = analyst.stage_targets(a)
        if not st:
            continue
        seen.add(code)
        note = analyst.rec_review_note({
            "status": "pending", "days": 0, "rec_price": a.get("price"),
            "target_price": st["target_swing"], "target_day": st["target_day"],
            "target_swing": st["target_swing"], "target_long": st["target_long"],
            "stop_price": int(sc["stop"]),
            "score": int(score or 0), "mlp_prob": (a.get("mlp") or {}).get("prob_up5"),
            "source": "live"})
        picks.append((trade_date, code, a.get("name") or code,
                      int(a.get("price") or 0), int(sc.get("buy_lo") or 0),
                      int(sc.get("buy_hi") or 0), st["target_swing"], int(sc["stop"]),
                      int(score or a.get("score") or 0),
                      (a.get("mlp") or {}).get("prob_up5"),
                      st["target_day"], st["target_swing"], st["target_long"],
                      note, now, now))
    n = 0
    for p in picks:
        cur.execute(
            "INSERT OR IGNORE INTO recommendation_history(rec_date,code,name,rec_price,"
            "buy_low,buy_high,target_price,stop_price,score,mlp_prob,status,source,"
            "target_day,target_swing,target_long,hit_day,hit_swing,hit_long,hit_stage,"
            "review_note,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,'pending','live',?,?,?,0,0,0,'pending',?,?,?)",
            p)
        n += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    conn.commit()
    if log:
        log("    추천 이력 기록: 기준일 %s · Top Pick %d종목(신규 %d%s)" % (
            trade_date, len(picks), n,
            " · 5거래일 중복 제외 %d종목" % len(skipped) if skipped else ""))
    return n


def repair_source_review_note(conn, log=print):
    """예전 기록 버그로 source·review_note가 뒤바뀐 행을 바로잡는다.

    (rec_date, code, ..., status, source, review_note, created_at, updated_at)에
    값이 (note, "live") 순서로 들어가 source에 복기 문장, review_note에 'live'가
    저장된 행이 대상이다. 정상 행은 건드리지 않으므로 여러 번 실행해도 안전하다.
    """
    cur = conn.cursor()
    try:
        n = cur.execute("SELECT COUNT(*) FROM recommendation_history "
                        "WHERE review_note='live' AND source<>'live'").fetchone()[0]
    except sqlite3.Error:
        return 0
    if not n:
        return 0
    cur.execute("UPDATE recommendation_history SET source='live', review_note=source "
                "WHERE review_note='live' AND source<>'live'")
    conn.commit()
    if log:
        log("    추천 이력 컬럼 순서 정정: %d건(source·review_note 복원)" % n)
    return n


def evaluate_recommendations(conn, log=print, bars_for=None, online=True):
    """pending 추천을 이후 실제 일봉으로 3단계 채점한다.

    단계 정의
    · 1차 당일 단타  : 추천 다음 거래일 고가 ≥ target_day → hit_day
    · 2차 스윙      : 20거래일 안 고가 ≥ target_swing → hit_swing (기존 적중 판정과 같다)
    · 3차 중장기    : 고가 ≥ target_long. Top Pick(live)은 60거래일까지 이어서 본다.
    · 손절          : 저가 ≤ 손절가. 1·2차를 달성한 뒤 밀리면 달성 단계는 그대로 두고
                     '분할 익절 후 잔량 손절'로 남긴다.
    status(기존 화면 호환): 2차 스윙을 먼저 터치하면 hit_target, 손절이 먼저면 hit_stop,
    20거래일 동안 둘 다 아니면 expired. 같은 날 양쪽을 건드리면 시가에서 가까운 쪽을 먼저
    닿은 것으로 본다. 수익률은 모두 추천 당시 종가(rec_price) 대비 %다.

    bars_for(code) -> [(date,o,h,l,c,v), ...] | None: bars 테이블에 없는 종목
    (전 종목 복기 등)의 일봉을 밖에서 받아 오는 함수. 없으면 fchart에서 즉석 조회한다.
    online=False면 네트워크 조회 없이 bars 테이블만으로 채점한다 — 서버 자동 갱신처럼
    매시간 도는 경로에서 전 종목(2,300종목)을 fchart로 긁지 않게 하기 위함이다.
    """
    cur = conn.cursor()
    backfill_stage_targets(conn, log=log)
    # 예전에 채점이 끝난 행은 단계 도달 사실만 한 번 다시 확인한다
    try:
        done = cur.execute("SELECT v FROM meta WHERE k=?", (STAGE_V1_KEY,)).fetchone()
    except sqlite3.Error:
        done = None
    if not (done and done[0] == "1"):
        _rescore_existing_stages(conn, log=log)
        refresh_today_targets(conn, log=log)
        cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (STAGE_V1_KEY, "1"))
        conn.commit()

    cols = ("id,rec_date,code,name,rec_price,target_price,stop_price,score,mlp_prob,"
            "source,target_day,target_swing,target_long")
    rows = cur.execute("SELECT " + cols + " FROM recommendation_history "
                       "WHERE status='pending' ORDER BY rec_date").fetchall()
    market_last = cur.execute("SELECT MAX(date) FROM bars").fetchone()[0] or ""
    counts = {"hit_target": 0, "hit_stop": 0, "expired": 0, "progress": 0}
    counts["hit_day"] = counts["hit_swing"] = counts["hit_long"] = 0

    for (rid, rec_date, code, name, rec_price, target, stop,
         score, mlp, source, day_t, swing_t, long_t) in rows:
        swing_t = int(swing_t or target or 0)
        day_t, long_t = int(day_t or 0), int(long_t or 0)
        # 3차 중장기까지 보는 live 추천만 60거래일치를, 나머지는 20거래일치를 받는다
        limit = LONG_HORIZON if (source == "live" and long_t) else REC_HORIZON
        bars = cur.execute("SELECT date,open,high,low,close,volume FROM bars "
                           "WHERE code=? AND date>? ORDER BY date LIMIT ?",
                           (code, rec_date, limit)).fetchall()
        rec_price = int(rec_price or 0)
        base_vol = None
        code_last = cur.execute("SELECT MAX(date) FROM bars WHERE code=?",
                                (code,)).fetchone()[0]
        # bars 테이블에 없거나 최근 봉이 시장 기준일보다 뒤처진 종목(전 종목 복기 등)은
        # 네이버 fchart 일봉을 즉석 조회해 채점한다. 조회 실패는 건너뛰고 다음 실행에서 다시 본다.
        if not bars or (code_last or "") < market_last:
            if bars_for is not None:
                ext = bars_for(code)
            elif online and source != "universe":
                # Top Pick처럼 하루 몇 건인 기록만 즉석 조회한다 — 전 종목(2,300건)을
                # 여기서 하나씩 받으면 한 번에 몇 분씩 걸리므로 record_all_recs가 맡는다.
                ext = fchart_bar_rows(code)
            else:
                ext = None
            if ext is None:
                if not bars:
                    counts["progress"] += 1
                    continue
            elif ext:
                fresh = [b for b in ext if b[0] > rec_date][:limit]
                prev = [b for b in ext if b[0] <= rec_date][-20:]
                base_vol = (sum((b[5] or 0) for b in prev) / float(len(prev))) if prev else 0.0
                if fresh:
                    bars = fresh
                elif not bars:
                    continue                 # 조회는 됐지만 추천 뒤 거래일이 아직 없다
            elif not bars and not code_last:
                cur.execute("UPDATE recommendation_history SET status='expired', hit_stage='expired', "
                            "review_note=?, updated_at=? WHERE id=?",
                            ("추천 뒤 종목 원자료가 수집 대상에서 빠져(관리·거래정지 등) "
                             "가격으로 채점할 수 없었습니다.", _now(), rid))
                counts["expired"] += 1
                continue
        if not bars:
            continue
        if base_vol is None:
            prev = cur.execute("SELECT volume FROM bars WHERE code=? AND date<=? "
                               "ORDER BY date DESC LIMIT 20", (code, rec_date)).fetchall()
            base_vol = (sum((v[0] or 0) for v in prev) / float(len(prev))) if prev else 0.0

        window = bars[:REC_HORIZON]
        sc = _scan_stages(window, day_t, swing_t, long_t, stop)
        # 3차 중장기 — live 추천은 20거래일 뒤에도 이어서 본다
        if long_t and not sc["hit_long"] and limit > REC_HORIZON:
            later = _scan_stages(bars[REC_HORIZON:], 0, 0, long_t, None)
            if later["hit_long"]:
                sc["hit_long"] = 1
                sc["long_date"] = later["long_date"]
                sc["long_idx"] = REC_HORIZON + later["long_idx"]

        flip = sc["flip"]
        if sc["swing_idx"] and (sc["stop_idx"] is None or sc["swing_idx"] < sc["stop_idx"]):
            status, res_idx = "hit_target", sc["swing_idx"]
        elif sc["swing_idx"] and sc["stop_idx"] and sc["swing_idx"] == sc["stop_idx"]:
            o = sc["stop_bar"][1]
            first = abs(o - swing_t) <= abs(o - (stop or 0))
            status = "hit_target" if first else "hit_stop"
            res_idx = sc["swing_idx"]
        elif sc["stop_idx"]:
            status, res_idx = "hit_stop", sc["stop_idx"]
        else:
            status, res_idx = None, None

        if status is None:
            if len(window) < REC_HORIZON:                # 아직 채점 전 — 진행 상황만 갱신
                hi, lo = sc["hi"], sc["lo"]
                max_ret = ((hi / rec_price - 1) * 100.0) if (hi is not None and rec_price) else None
                min_ret = ((lo / rec_price - 1) * 100.0) if (lo is not None and rec_price) else None
                stage = _stage_name("pending", sc["hit_day"], sc["hit_swing"], sc["hit_long"])
                note = analyst.rec_review_note({
                    "status": "pending", "days": len(window), "max_ret": max_ret,
                    "min_ret": min_ret, "rec_price": rec_price,
                    "target_price": swing_t, "target_day": day_t,
                    "target_swing": swing_t, "target_long": long_t,
                    "hit_day": sc["hit_day"], "hit_swing": sc["hit_swing"],
                    "hit_long": sc["hit_long"],
                    "days_day": sc["day_idx"], "days_swing": sc["swing_idx"],
                    "days_long": sc["long_idx"],
                    "stop_price": stop, "score": score, "mlp_prob": mlp,
                    "source": source, "stop_date": (sc["stop_bar"][0] if sc["stop_bar"] else None)})
                # hold_days도 함께 남겨야 refresh_notes가 '오늘 추천 · 채점 전'으로
                # 되돌리지 않고 '진행 중 N거래일' 문구를 유지한다
                cur.execute("UPDATE recommendation_history SET hold_days=?, max_ret=?, min_ret=?, "
                            "hit_day=?, hit_swing=?, hit_long=?, hit_stage=?, "
                            "resolved_day_date=?, resolved_swing_date=?, resolved_long_date=?, "
                            "days_day=?, days_swing=?, days_long=?, stop_date=?, "
                            "review_note=?, updated_at=? WHERE id=?",
                            (len(window), max_ret, min_ret,
                             sc["hit_day"], sc["hit_swing"], sc["hit_long"], stage,
                             sc["day_date"], sc["swing_date"], sc["long_date"],
                             sc["day_idx"], sc["swing_idx"], sc["long_idx"],
                             (sc["stop_bar"][0] if sc["stop_bar"] else None),
                             note, _now(), rid))
                counts["progress"] += 1
                continue
            status, res_idx = "expired", REC_HORIZON

        res_bar = window[res_idx - 1]
        # 최고·최저는 해결된 날까지의 폭 — 손절 후 반등을 성과로 세지 않는다
        upto = window[:res_idx]
        hi = max(b[2] for b in upto)
        lo = min(b[3] for b in upto)
        max_ret = ((hi / rec_price - 1) * 100.0) if rec_price else None
        min_ret = ((lo / rec_price - 1) * 100.0) if rec_price else None
        final_ret = ((res_bar[4] / rec_price - 1) * 100.0) if rec_price else None
        vol_ratio = ((res_bar[5] / base_vol) if base_vol else None)
        stage = _stage_name(status, sc["hit_day"], sc["hit_swing"], sc["hit_long"])
        note = analyst.rec_review_note({
            "status": status, "days": res_idx, "max_ret": max_ret, "min_ret": min_ret,
            "final_ret": final_ret, "rec_price": rec_price,
            "target_price": swing_t, "target_day": day_t,
            "target_swing": swing_t, "target_long": long_t,
            "hit_day": sc["hit_day"], "hit_swing": sc["hit_swing"],
            "hit_long": sc["hit_long"],
            "days_day": sc["day_idx"], "days_swing": sc["swing_idx"],
            "days_long": sc["long_idx"],
            "stop_price": stop, "score": score, "mlp_prob": mlp,
            "vol_ratio": vol_ratio, "flip_day": flip, "source": source,
            "stop_date": (sc["stop_bar"][0] if sc["stop_bar"] else None)})
        cur.execute("UPDATE recommendation_history SET status=?, resolved_date=?, "
                    "hold_days=?, max_ret=?, min_ret=?, final_ret=?, vol_ratio=?, "
                    "flip_day=?, hit_day=?, hit_swing=?, hit_long=?, hit_stage=?, "
                    "resolved_day_date=?, resolved_swing_date=?, resolved_long_date=?, "
                    "days_day=?, days_swing=?, days_long=?, stop_date=?, "
                    "review_note=?, updated_at=? WHERE id=?",
                    (status, res_bar[0], res_idx, max_ret, min_ret, final_ret, vol_ratio,
                     flip, sc["hit_day"], sc["hit_swing"], sc["hit_long"], stage,
                     sc["day_date"], sc["swing_date"], sc["long_date"],
                     sc["day_idx"], sc["swing_idx"], sc["long_idx"],
                     (sc["stop_bar"][0] if sc["stop_bar"] else None),
                     note, _now(), rid))
        counts[status] += 1
        counts["hit_day"] += sc["hit_day"]
        counts["hit_swing"] += sc["hit_swing"]
        counts["hit_long"] += sc["hit_long"]

    # 3차 중장기 추적 — 이미 해결된 Top Pick 중 3차 미달성 건을 60거래일까지 이어서 본다
    watched = _watch_long_targets(conn, bars_for=bars_for, online=online)
    refresh_notes(conn)
    conn.commit()
    if log and (counts["hit_target"] or counts["hit_stop"] or counts["expired"]):
        log("    추천 채점: 2차 달성 %d · 손절 이탈 %d · 기간 만료 %d (진행 중 %d) · "
            "1차 단타 %d · 3차 중장기 %d · 3차 추적 %d" % (
                counts["hit_target"], counts["hit_stop"], counts["expired"],
                counts["progress"], counts["hit_day"], counts["hit_long"], watched))
    return counts


def _watch_long_targets(conn, bars_for=None, online=True):
    """해결된 Top Pick(live) 중 3차 목표에 아직 못 닿은 건을 이후 일봉으로 계속 본다."""
    cur = conn.cursor()
    try:
        days = [r[0] for r in cur.execute(
            "SELECT DISTINCT date FROM bars ORDER BY date DESC LIMIT ?",
            (LONG_HORIZON,)).fetchall()]
    except sqlite3.Error:
        return 0
    if not days:
        return 0
    cutoff = days[-1]
    rows = cur.execute(
        "SELECT id,rec_date,code,target_long,stop_price,hit_stage,status "
        "FROM recommendation_history "
        "WHERE source='live' AND COALESCE(hit_long,0)=0 AND COALESCE(target_long,0)>0 "
        "AND status<>'pending' AND rec_date>=? ORDER BY rec_date", (cutoff,)).fetchall()
    n = 0
    for rid, rec_date, code, long_t, stop, stage, status in rows:
        bars = cur.execute("SELECT date,open,high,low,close,volume FROM bars "
                           "WHERE code=? AND date>? ORDER BY date LIMIT ?",
                           (code, rec_date, LONG_HORIZON)).fetchall()
        if not bars and bars_for is not None:
            bars = bars_for(code)
            if bars:
                bars = [b for b in bars if b[0] > rec_date][:LONG_HORIZON]
        if not bars:
            continue
        sc = _scan_stages(bars, 0, 0, long_t, stop)
        if not sc["hit_long"]:
            continue
        new_stage = _stage_name(status, 1 if stage in ("day", "swing", "long") else 0,
                                1 if stage in ("swing", "long") else 0, 1)
        cur.execute("UPDATE recommendation_history SET hit_long=1, hit_stage=?, "
                    "resolved_long_date=?, days_long=?, updated_at=? WHERE id=?",
                    (new_stage, sc["long_date"], sc["long_idx"], _now(), rid))
        n += 1
    return n


def refresh_notes(conn):
    """저장된 채점 사실만으로 복기 코멘트를 다시 만든다(문장 개선·시뮬 문구 통일용)."""
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT id,status,rec_price,target_price,stop_price,score,mlp_prob,"
        "hold_days,max_ret,min_ret,final_ret,vol_ratio,flip_day,source,"
        "code,rec_date,resolved_date,target_day,target_swing,target_long,"
        "hit_day,hit_swing,hit_long,days_day,days_swing,days_long,stop_date "
        "FROM recommendation_history").fetchall()
    n = 0
    for (rid, status, rec_price, target, stop, score, mlp, days,
         mx, mn, fn, vr, flip, source, code, rec_date, resolved,
         day_t, swing_t, long_t, hd, hs, hl, d_day, d_swing, d_long,
         stop_date) in rows:
        if status == "expired" and fn is None and mx is None:
            continue                    # 원자료가 사라져 채점할 수 없었던 건은 기존 문구 유지
        if vr is None and resolved and status != "pending":
            vr = _vol_ratio_at(cur, code, rec_date, resolved)
            if vr is not None:
                cur.execute("UPDATE recommendation_history SET vol_ratio=? WHERE id=?", (vr, rid))
        note = analyst.rec_review_note({
            "status": status, "days": days or 0, "max_ret": mx, "min_ret": mn,
            "final_ret": fn, "rec_price": rec_price, "target_price": target,
            "target_day": day_t, "target_swing": swing_t, "target_long": long_t,
            "hit_day": hd, "hit_swing": hs, "hit_long": hl,
            "days_day": d_day, "days_swing": d_swing, "days_long": d_long,
            "stop_price": stop, "score": score, "mlp_prob": mlp,
            "vol_ratio": vr, "flip_day": flip, "source": source,
            "stop_date": stop_date})
        cur.execute("UPDATE recommendation_history SET review_note=? WHERE id=?", (note, rid))
        n += 1
    return n


def _vol_ratio_at(cur, code, rec_date, resolved):
    """채점된 날 거래량 / 추천 전 20일 평균 거래량."""
    row = cur.execute("SELECT volume FROM bars WHERE code=? AND date=?", (code, resolved)).fetchone()
    prev = cur.execute("SELECT volume FROM bars WHERE code=? AND date<=? "
                       "ORDER BY date DESC LIMIT 20", (code, rec_date)).fetchall()
    if not row or not prev:
        return None
    base = sum((v[0] or 0) for v in prev) / float(len(prev))
    return ((row[0] or 0) / base) if base else None


def _tf_bars_upto(cur, code, tf, upto):
    return [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
            for r in cur.execute("SELECT date,open,high,low,close,volume FROM candles_tf "
                                 "WHERE code=? AND tf=? AND date<=? ORDER BY date",
                                 (code, tf, upto)).fetchall()]


def seed_simulated_recommendations(conn, log=print):
    """처음 한 번, 과거 일봉만으로 그 시점의 추천을 재현해 'sim' 기록을 만든다.

    실제 스캔으로 남긴 기록(source='live')과 섞이지 않도록 source='sim'으로 저장하고
    화면에서도 '시뮬' 배지로 구분한다. 그 시점의 펀더멘털·뉴스·수급·신경망 값은
    남아 있지 않으므로 가격·거래량(차트·파동·멀티봉)만으로 점수를 매긴다.
    """
    cur = conn.cursor()
    try:
        n = cur.execute("SELECT COUNT(*) FROM recommendation_history "
                        "WHERE source='sim'").fetchone()[0]
    except sqlite3.Error:
        return 0
    if n:
        return 0
    dates = [r[0] for r in cur.execute("SELECT DISTINCT date FROM bars ORDER BY date").fetchall()]
    if len(dates) < max(SIM_OFFSETS) + 80:
        return 0
    sim_dates = []
    for off in SIM_OFFSETS:
        idx = len(dates) - 1 - off
        if idx > 80:
            sim_dates.append(dates[idx])
    stocks = cur.execute("SELECT code,name,market FROM stocks").fetchall()
    total = 0
    for rec_date in sorted(set(sim_dates)):
        scored = []
        for code, name, market in stocks:
            bars = [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
                    for r in cur.execute("SELECT date,open,high,low,close,volume FROM bars "
                                         "WHERE code=? AND date<=? ORDER BY date",
                                         (code, rec_date)).fetchall()]
            if len(bars) < 60:
                continue
            metrics = {"high52": max(b["h"] for b in bars[-245:]),
                       "low52": min(b["l"] for b in bars[-245:])}
            weekly = _tf_bars_upto(cur, code, "W", rec_date)
            monthly = _tf_bars_upto(cur, code, "M", rec_date)
            try:
                a = analyst.analyze_stock(
                    {"code": code, "name": name, "market": market}, bars, metrics,
                    {}, [], [], [], [], {}, weekly=weekly or None, monthly=monthly or None)
            except Exception:                            # noqa: BLE001
                continue
            if not a:
                continue
            sc = a.get("scenario") or {}
            if not sc.get("target1") or not sc.get("stop"):
                continue
            st = analyst.stage_targets(a)
            if not st:
                continue
            scored.append((a["score"], code, name, a["price"], sc, st))
        scored.sort(key=lambda x: (-x[0], x[1]))
        now = _now()
        for score, code, name, price, sc, st in scored[:REC_TOP]:
            cur.execute(
                "INSERT OR IGNORE INTO recommendation_history(rec_date,code,name,rec_price,"
                "buy_low,buy_high,target_price,stop_price,score,mlp_prob,status,source,"
                "target_day,target_swing,target_long,hit_day,hit_swing,hit_long,hit_stage,"
                "created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,NULL,'pending','sim',?,?,?,0,0,0,'pending',?,?)",
                (rec_date, code, name, int(price or 0), int(sc.get("buy_lo") or 0),
                 int(sc.get("buy_hi") or 0), st["target_swing"], int(sc["stop"]),
                 int(score or 0), st["target_day"], st["target_swing"], st["target_long"],
                 now, now))
            total += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
        conn.commit()
        if log:
            log("    과거 시뮬 추천 %s · %d종목 재현(가격·거래량 기준)" % (
                rec_date, min(len(scored), REC_TOP)))
    return total


def save_market(conn, market):
    cur = conn.cursor()
    regime, text = regime_text(market)
    market["regime"] = regime
    market["regime_text"] = text
    cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('market',?)",
                (json.dumps(market, ensure_ascii=False),))
    for idx in market["indices"]:
        cur.execute("DELETE FROM index_bars WHERE code=?", (idx["code"],))
        cur.executemany("INSERT OR REPLACE INTO index_bars(code,date,close) "
                        "VALUES(?,?,?)", [(idx["code"], d, c) for d, c in idx.get("bars", [])])


def _rebuild_sectors(conn):
    """저장된 원자료로 섹터·장중 시나리오만 다시 만든다."""
    cur = conn.cursor()

    def meta_obj(key, default):
        row = cur.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        try:
            return json.loads(row[0]) if row else default
        except (ValueError, TypeError):
            return default

    market = meta_obj("market", {})
    glob = meta_obj("global", {})
    groups = meta_obj("industry_groups", {})
    groups.pop("_meta", None)
    trade_date = (cur.execute("SELECT MAX(date) FROM bars").fetchone() or [""])[0]
    stats = sectors.build_sector_stats(conn, groups, trade_date)
    intra = sectors.build_intraday(market, glob, stats, trade_date)
    sectors.save(conn, "sectors", stats)
    sectors.save(conn, "intraday", intra)
    print("섹터·시나리오 재생성: %s" % intra["summary"])


def refresh_finance(conn, log=print, workers=6):
    """저장된 종목의 연간·분기 재무만 다시 받아 fundamentals를 갱신한다.

    전체 재수집 없이 정량 분석(매출 성장·OPM·유보율·분기 실적)을 채울 때 쓴다.
    종목당 연간 1회·분기 1회(3초 타임아웃) — 실패한 종목은 기존 값을 유지한다.
    """
    codes = [r[0] for r in conn.execute("SELECT code FROM stocks").fetchall()]
    cur = conn.cursor()
    done = [0]

    def work(code):
        s = session()
        try:
            fin = get_json(s, FINANCE.format(code=code), tries=2, timeout=6) or {}
            qfin = get_json(s, FIN_SUMMARY.format(code=code), tries=1, timeout=3) or {}
            if not ((fin.get("financeInfo") or {}).get("rowList")):
                return code, None
            return code, parse_finance(fin, qfin)
        except Exception:                                   # noqa: BLE001
            return code, None
        finally:
            s.close()

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for code, fund in ex.map(work, codes):
            if fund:
                cur.execute("INSERT OR REPLACE INTO fundamentals(code,json) VALUES(?,?)",
                            (code, json.dumps(fund, ensure_ascii=False)))
                done[0] += 1
    conn.commit()
    log("    재무 갱신: %d/%d종목 (%.1fs)" % (done[0], len(codes), time.time() - t0))
    return done[0]


JERRY_KEYS = ("jerry_signal", "jerry_updated", "note_paras", "comment", "summary")


def snapshot_jerry(conn):
    """재수집 전에 제리가 직접 확정한 판단(점수·시그널·리포트)을 떠 둔다.

    build_db는 analysis 행을 엔진 결과로 덮어쓰므로, 그대로 두면 스캔할 때마다
    제리 판단이 지워진다. jerry_updated가 기록된 행만 모아 두었다가 같은 기준일이면 되돌린다.
    """
    snap = {}
    try:
        rows = conn.execute("SELECT code, score, json FROM analysis").fetchall()
    except sqlite3.Error:
        return snap
    for code, score, raw in rows:
        try:
            d = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not d.get("jerry_updated"):
            continue
        keep = {k: d[k] for k in JERRY_KEYS if k in d}
        keep["score"] = score if score is not None else d.get("score")
        snap[code] = keep
    return snap


def restore_jerry(conn, snap, trade_date, log=print):
    """같은 기준일 사본이면 제리 판단을 엔진 결과 위에 다시 얹는다."""
    if not snap or not trade_date:
        return 0
    cur = conn.cursor()
    n = 0
    for code, keep in snap.items():
        if str(keep.get("jerry_updated") or "")[:10] != str(trade_date)[:10]:
            continue                     # 전날 판단은 새 기준일에 쓰지 않는다
        row = cur.execute("SELECT score, json FROM analysis WHERE code=?", (code,)).fetchone()
        if not row:
            continue
        d = json.loads(row[1])
        if d.get("jerry_updated"):
            continue                     # 이번 스캔에서 이미 새로 쓴 판단이면 그대로 둔다
        d.update({k: v for k, v in keep.items() if k != "score"})
        if keep.get("score") is not None:
            d["score"] = keep["score"]
            if isinstance(d.get("scores"), dict):
                d["scores"]["total"] = keep["score"]
        analyst.sync_stance(d)      # 점수가 바뀌면 7단계 등급도 같이 맞춘다
        cur.execute("UPDATE analysis SET score=?, json=? WHERE code=?",
                    (d.get("score"), json.dumps(d, ensure_ascii=False), code))
        n += 1
    conn.commit()
    if n:
        log("    제리 판단 유지 %d종목 (기준일 %s)" % (n, trade_date))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--codes", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rebuild-only", action="store_true")
    ap.add_argument("--refresh-finance", action="store_true",
                    help="저장된 종목의 연간·분기 재무만 다시 받아 fundamentals 갱신")
    ap.add_argument("--reseed-sim", action="store_true",
                    help="과거 시뮬 추천(source='sim')을 지금 로직으로 다시 계산해 교체")
    args = ap.parse_args()

    conn = db()
    if args.refresh_finance:
        print("[재무 갱신] 연간·분기 재무 다시 받기(매출·영업이익·OPM·유보율·당좌비율)")
        refresh_finance(conn, workers=args.workers)
    if args.rebuild_only:
        try:
            excl = [r[0] for r in conn.execute(
                "SELECT code FROM all_stocks WHERE excluded=1").fetchall()]
        except sqlite3.Error:
            excl = []
        if excl:
            purge_excluded(conn, excl)
        print("[추천 이력] 과거 pending 채점 · 시뮬 시드 · 복기가중 재학습")
        repair_source_review_note(conn)
        evaluate_recommendations(conn, online=False)
        if args.reseed_sim:
            n = conn.execute("DELETE FROM recommendation_history "
                             "WHERE source='sim'").rowcount
            conn.commit()
            print("    기존 시뮬 추천 %d건 삭제 → 새 로직으로 재현" % max(0, n or 0))
        seed_simulated_recommendations(conn)
        evaluate_recommendations(conn, online=False)
        review_learner.analyze_and_learn(conn, log=print)
        build_pattern_pool(conn)
        model = ml_model.train_from_db(conn, log=print)
        if model:
            print("MLP 학습 완료: 표본 %d · 검증 적중률 %s%% · AUC %s · Top %s" % (
                model["n"], model["val"].get("acc"), model["val"].get("auc"),
                ", ".join(x["label"] for x in model["importance"][:4])))
            log_mlp_horizons(model)
        n = rebuild(conn)
        print("재분석 완료: %d종목" % n)
        log_rise_mix(conn)
        record_recommendations(conn)
        evaluate_recommendations(conn, online=False)
        _rebuild_sectors(conn)
        conn.close()
        return 0

    sess = session()
    t0 = time.time()

    print("[1/5] 시장 지수·환율 · 글로벌 선행지표")
    market = collect_market(sess)
    regime, text = regime_text(market)
    market["regime"], market["regime_text"] = regime, text
    for idx in market["indices"]:
        print("    %s %s (%+.2f%%) 20일선 %s / 60일선 %s" % (
            idx["name"], format(idx["value"], ",.2f"), idx["change_pct"],
            "위" if idx["above20"] else "아래", "위" if idx["above60"] else "아래"))
    if market["fx"]:
        print("    원/달러 %s (%+.2f%%)" % (format(market["fx"]["value"], ","),
                                             market["fx"]["change_pct"] or 0))
    groups = sectors.collect_industry_groups(sess)
    glob = sectors.collect_global(sess, market["indices"][0]["traded_at"][:10]
                                  if market["indices"] and market["indices"][0].get("traded_at")
                                  else None)
    print("    업종 분류 %d개" % len(groups))
    for gi in glob["indices"]:
        print("    %s %s (%+.2f%%)" % (gi["name"], format(gi["value"], ",.2f"),
                                        gi["change_pct"] or 0))
    if glob["fx"]:
        print("    원/달러 %s (%+.2f%%)" % (format(glob["fx"]["value"], ",.1f"),
                                            glob["fx"]["change_pct"] or 0))
    for code, fl in (glob.get("flows") or {}).items():
        print("    %s 수급 %s: 외국인 %s억 · 기관 %s억 · 개인 %s억" % (
            code, fl["date"], format(fl["foreign"], "+,.0f"),
            format(fl["institution"], "+,.0f"), format(fl["personal"], "+,.0f")))

    print("[2/6] 관리·거래정지·경보 목록 · 전 종목 마스터")
    managed = collect_management(sess)
    alerts = collect_alerts(alert_session())
    all_rows, excluded = collect_all_stocks(sess, managed, alerts)
    save_all_stocks(conn, all_rows)
    excluded |= set(managed) | {
        c for c, v in alerts.items()
        if v.get("halt") or "관리종목" in (v.get("kinds") or [])
    }
    purged = purge_excluded(conn, excluded)
    print("    all_stocks %d개 (관리·경보·정지 표시 %d개, 추천 제외 %d개) · 이전 수집분 정리 %d행" % (
        len(all_rows), sum(1 for r in all_rows if r["status"]), len(excluded), purged))

    print("[3/6] 스캔 유니버스(관리·거래정지 제외, 투자주의·투자경고 포함)")
    universe = collect_universe(sess, skip=excluded)
    if args.codes:
        wanted = set(c.strip() for c in args.codes.split(",") if c.strip())
        universe = [u for u in universe if u["code"] in wanted]
    if args.limit:
        universe = universe[: args.limit]
    print("    수집 대상 %d종목" % len(universe))
    cur = conn.cursor()
    cur.executemany("INSERT OR REPLACE INTO universe(code,name,market,rank) VALUES(?,?,?,?)",
                    [(u["code"], u["name"], u["market"], u["rank"]) for u in universe])
    conn.commit()

    print("[4/6] 종목별 데이터 수집 · 분석")
    done, fails = [0], []

    def work(item):
        try:
            res = collect_stock(sess, item)
        except Exception as exc:                            # noqa: BLE001
            fails.append((item["code"], str(exc)))
            return None
        done[0] += 1
        if done[0] % 10 == 0:
            print("    ... %d/%d (%.0fs)" % (done[0], len(universe), time.time() - t0))
        if res.get("error"):
            fails.append((item["code"], res["error"]))
            return None
        return res

    ok = 0
    jerry_snap = snapshot_jerry(conn)          # 엔진 결과로 덮기 전에 제리 판단을 떠 둔다
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(work, universe):
            if not res:
                continue
            try:
                a = store(conn, res, market, groups)
                if a:
                    ok += 1
            except Exception as exc:                        # noqa: BLE001
                fails.append((res["item"]["code"], "store: %s" % exc))

    save_market(conn, market)

    print("[4.5/6] 추천 이력 채점 · 과거 시뮬 시드 · 패턴 풀 · 신경망 학습(복기가중) · 재계산")
    # 기준일은 meta가 아니라 방금 저장한 일봉에서 먼저 확정한다 — meta는 마지막에 갱신되므로
    # 여기서 meta를 읽으면 오늘 추천이 전일 날짜로 기록된다.
    trade_date = cur.execute("SELECT MAX(date) FROM bars").fetchone()[0]
    repair_source_review_note(conn)           # 예전 컬럼 순서 버그로 뒤바뀜 행 정정
    evaluate_recommendations(conn, online=False)   # 지난 추천을 실제 일봉으로 먼저 채점
    seed_simulated_recommendations(conn)      # 처음 한 번만 — 과거 일봉 재현 기록
    evaluate_recommendations(conn, online=False)   # 시뮬 기록도 바로 채점
    review_learner.analyze_and_learn(conn, log=print)
    build_pattern_pool(conn)
    nn = ml_model.train_from_db(conn, log=print)
    if nn:
        print("    MLP 학습: 표본 %d건(종목 %d) · 검증 적중률 %s%% · AUC %s · 손실 %s→%s · Top %s" % (
            nn["n"], nn.get("codes"), nn["val"].get("acc"), nn["val"].get("auc"),
            nn["loss"].get("start"), nn["loss"].get("end"),
            ", ".join(x["label"] for x in nn["importance"][:4])))
        log_mlp_horizons(nn)
    n_recalc = rebuild(conn)
    print("    재계산 %d종목 (볼린저·RSI탈출·이평수렴·ATR·거래량·OBV·매물대·VWAP·RS·유사패턴·타점 반영)" % n_recalc)
    log_rise_mix(conn)
    record_recommendations(conn, trade_date)  # 그날 Top Pick을 실전 기록으로 남긴다
    evaluate_recommendations(conn, online=False)
    # rebuild()가 analysis를 엔진 값으로 다시 채우므로, 제리 판단은 그 뒤에 얹는다
    restore_jerry(conn, jerry_snap, trade_date)

    cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('global',?)",
                (json.dumps(glob, ensure_ascii=False),))
    cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('industry_groups',?)",
                (json.dumps(dict(groups, **{"_meta": {"count": len(groups)}}),
                           ensure_ascii=False),))

    print("[5/6] 섹터 전망 · 장중 시나리오")
    sector_stats = sectors.build_sector_stats(conn, groups, trade_date)
    intraday = sectors.build_intraday(market, glob, sector_stats, trade_date)
    sectors.save(conn, "sectors", sector_stats)
    sectors.save(conn, "intraday", intraday)
    print("    시나리오: %s" % intraday["summary"])

    cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('built_at',?)",
                (time.strftime("%Y-%m-%d %H:%M"),))
    cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('trade_date',?)", (trade_date,))
    cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('stock_count',?)", (str(ok),))
    conn.commit()

    print("[6/6] 검증")
    print("    DB %s (%.1fMB)" % (DB_PATH, os.path.getsize(DB_PATH) / 1e6))
    print("    종목 %d · 일봉 %d행 · 주·월봉 %d행 · 분석 %d건 · 기준일 %s" % (
        cur.execute("SELECT COUNT(*) FROM stocks").fetchone()[0],
        cur.execute("SELECT COUNT(*) FROM bars").fetchone()[0],
        cur.execute("SELECT COUNT(*) FROM candles_tf").fetchone()[0],
        cur.execute("SELECT COUNT(*) FROM analysis").fetchone()[0], trade_date))
    print("    all_stocks %d개 (코스피 %d · 코스닥 %d) · 관리 %d · 거래정지 %d" % (
        cur.execute("SELECT COUNT(*) FROM all_stocks").fetchone()[0],
        cur.execute("SELECT COUNT(*) FROM all_stocks WHERE market='코스피'").fetchone()[0],
        cur.execute("SELECT COUNT(*) FROM all_stocks WHERE market='코스닥'").fetchone()[0],
        cur.execute("SELECT COUNT(*) FROM all_stocks WHERE is_managed=1").fetchone()[0],
        cur.execute("SELECT COUNT(*) FROM all_stocks WHERE is_suspended=1").fetchone()[0]))
    leak = [r[0] for r in cur.execute("SELECT code FROM analysis").fetchall()
            if r[0] in excluded]
    print("    관리·경보 누출 %d건%s" % (len(leak), (" " + ",".join(leak[:5])) if leak else " (0 = 정상)"))
    card_leak = []
    try:
        for key in ("sectors", "intraday"):
            blob = cur.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
            if blob:
                card_leak += [c for c in re.findall(r'"code"\s*:\s*"([0-9A-Z]{6})"', blob[0])
                              if c in excluded]
    except sqlite3.Error:
        pass
    print("    섹터·장중 시나리오 카드 누출 %d건%s" % (
        len(card_leak), (" " + ",".join(card_leak[:5])) if card_leak else " (0 = 정상)"))
    if fails:
        print("    실패 %d건: %s" % (len(fails), fails[:5]))
    top = cur.execute("SELECT code,score FROM analysis ORDER BY score DESC LIMIT 10").fetchall()
    print("    상위 점수:", ", ".join("%s(%d)" % (c, s) for c, s in top))
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
