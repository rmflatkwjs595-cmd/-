# -*- coding: utf-8 -*-
"""AI 주식 애널리스트 - 섹터 전망 · 장중 시나리오 엔진.

build_db.py(배치)와 app.py(백엔드)가 함께 쓴다. 표준 라이브러리 + requests만 사용.

  collect_global            해외 선행지표(나스닥·S&P500·다우·SOX) + 원/달러 + 전일 지수 수급
  collect_industry_groups   네이버 업종 분류(79개) 이름·당일 등락률
  build_sector_stats        종목 160개의 업종·수익률·수급·거래대금·뉴스로 섹터 점수 산출
  build_intraday            해외지표·환율·전일 수급·섹터 전망을 결합한 5구간 장중 시나리오

원자료는 모두 네이버 증권 공개 API에서 받는다.
"""

import json
import time

import analyst

BASE = "https://m.stock.naver.com"
UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
      "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1")
HEADERS = {"User-Agent": UA, "Accept-Language": "ko-KR,ko;q=0.9",
           "Referer": "https://m.stock.naver.com/"}

GLOBAL_INDEX = "https://api.stock.naver.com/index/{code}/basic"
GLOBAL_CHART = ("https://api.stock.naver.com/chart/foreign/index/{code}"
                "?periodType=dayCandle&startTime={start}&endTime={end}")
INDEX_TREND = BASE + "/api/index/{code}/trend"
INDUSTRY_GROUPS = BASE + "/api/stocks/industry?page=1&pageSize=100"
INDUSTRY_STOCKS = BASE + "/api/stocks/industry/{no}?page=1&pageSize=100"
FX_API = "https://api.stock.naver.com/marketindex/exchange/FX_USDKRW"

# 선행지표: (reutersCode, 표시명, 설명)
GLOBALS = (
    (".IXIC", "나스닥", "기술주"),
    (".INX", "S&P500", "대형주"),
    (".DJI", "다우", "경기민감"),
    (".SOX", "필라델피아 반도체", "반도체"),
)

SESSION_SLOTS = (
    ("08:00", "08:50", "NXT 프리마켓 (선행지표·시초 탐색)"),
    ("08:50", "09:30", "KRX 시초가·단일가 & 초기 수급"),
    ("09:30", "11:30", "주도 섹터 형성 & 기관 유입"),
    ("11:30", "13:30", "점심 눌림목 & 2차 순환매"),
    ("13:30", "15:20", "오후 수급 재쏠림 & 추세 강화"),
    ("15:20", "15:40", "KRX 종가 단일가 & 종가매매"),
    ("15:40", "20:00", "NXT 애프터마켓 (공시·시간외 수급)"),
)


# ------------------------------------------------- 실전 연관 섹터(업종 통합)
# 네이버 표준 업종(46~79개)은 실전에서 쓰기엔 너무 잘게 쪼개져 있다.
# 에스피지는 '전기제품', 레인보우로보틱스는 '기계', 제약·생물공학·건강관리장비는
# 따로 놀아서 '로봇'이나 '제약·바이오'를 한 번에 볼 수 없었다. 그래서 종목이 실제로
# 같이 움직이는 연관 업종끼리 16개 실전 섹터로 묶는다.
#   · 네이버 업종(no)이 기본 매핑 — 그 업종 종목은 전부 해당 섹터로 간다.
#   · 업종 안에서 성격이 다른 대표 테마 종목은 종목 코드로 덮어쓴다(에스피지→로봇,
#     포스코퓨처엠·에코프로→2차전지, 두산에너빌리티→전력기기·원전).
#   · 코드를 덮어쓴 종목은 원래 업종 목록에서는 빠지고 새 섹터 목록에만 나온다.
SECTOR_DEFS = (
    # (섹터코드, 이름, 네이버 업종 no, 대표 테마 종목 코드)
    ("T_SEMI", "반도체·전자부품",
     ("278", "282", "269", "327", "293", "307", "338"),
     ("005930", "000660", "042700", "007660", "058470", "403870", "000990", "402340")),
    ("T_ROBOT", "로봇",
     (),
     ("058610", "277810", "454910", "108490", "389500", "437730", "348340",
      "056080", "117730", "160190", "455900", "098460", "199430", "466100",
      "468670", "484810", "319400", "090360")),
    ("T_BIO", "제약·바이오",
     ("261", "286", "281", "262", "288", "316"),
     ("207940", "068270", "196170", "128940", "000100", "141080", "298380",
      "214370", "214450", "028300", "087010", "140410")),
    ("T_BATT", "2차전지",
     ("283",),
     ("373220", "006400", "003670", "086520", "247540", "066970", "348370",
      "078600", "005070", "361610", "393890", "365340", "093370")),
    ("T_PWR", "전력기기·원전",
     ("306", "325", "312", "331"),
     ("267260", "298040", "010120", "034020", "052690", "083650", "103590",
      "033100", "001440", "062040", "000500")),
    ("T_DEF", "방산·우주항공",
     ("284",),
     ("012450", "079550", "047810", "272210", "064350")),
    ("T_SHIP", "조선·해양",
     ("291",),
     ("009540", "329180", "042660", "010140", "267250", "443060", "082740")),
    ("T_AI", "AI·소프트웨어",
     ("267", "287", "300"),
     ("035420", "035720", "018260", "064400", "307950", "030520",
      "053800", "041020", "377300")),
    ("T_AUTO", "자동차·모빌리티",
     ("273", "270"),
     ("005380", "000270", "012330", "161390", "011210", "204320")),
    ("T_FIN", "금융(은행·증권·보험)",
     ("301", "321", "330", "315", "337", "319", "277"),
     ("105560", "055550", "086790", "316140", "006800", "005940", "071050",
      "032830", "000810")),
    ("T_ENT", "엔터·게임·미디어",
     ("263", "285", "310", "314"),
     ("352820", "041510", "035900", "122870", "259960", "036570", "263750", "293490")),
    ("T_CONSUMER", "뷰티·소비재·식품",
     ("266", "274", "268", "309", "297", "298", "303", "302", "264", "328",
      "265", "275", "339", "317", "290", "271", "308"),
     ("090430", "278470", "003230", "271560", "097950", "004370", "282330",
      "139480", "023530", "021240", "257720", "033780")),
    ("T_LOG", "항공·해운·물류",
     ("305", "326", "323", "329", "296"),
     ("003490", "086280", "011200", "000120", "180640")),
    ("T_MAT", "건설·화학·소재",
     ("272", "279", "289", "320", "304", "322", "311", "318", "313", "295",
      "276", "280", "334"),
     ("051910", "005490", "010130", "009830", "011170", "028260", "000720")),
    ("T_MACH", "기계·산업재",
     ("299", "324"),
     ("241560", "267270", "000490")),
    ("T_TEL", "통신·네트워크",
     ("333", "336", "292", "294"),
     ("017670", "030200", "032640")),
)

SECTOR_NAME = {no: name for no, name, _inds, _codes in SECTOR_DEFS}
SECTOR_INDUSTRIES = {no: tuple(inds) for no, _nm, inds, _c in SECTOR_DEFS}
SECTOR_EXTRAS = {no: tuple(codes) for no, _nm, _i, codes in SECTOR_DEFS}
SECTOR_ORDER = tuple(no for no, _nm, _i, _c in SECTOR_DEFS)
SECTOR_VER = "3"        # DB가 어느 섹터 체계로 만들어졌는지(meta.sectors_ver) 표시


# 종목별 네이버 업종 원본(스캔 160종목) — raw_industry_no 컬럼이 생기기 전에 만들어진
# DB를 다시 계산할 때 쓰는 씨앗. 새 수집분은 build_db.store()가 직접 채운다.
RAW_SEED = {
    "000100": "261", "000150": "276", "000250": "261", "000270": "273", "000500": "306", "000660": "278",
    "000720": "279", "000810": "315", "000880": "276", "001440": "306", "003230": "268", "003380": "268",
    "003490": "305", "003550": "276", "003670": "272", "004020": "304", "005290": "278", "005380": "273",
    "005490": "304", "005830": "315", "005930": "278", "005940": "321", "006260": "306", "006400": "283",
    "006800": "321", "007390": "286", "007660": "278", "009150": "282", "009540": "291", "009830": "295",
    "010120": "306", "010130": "322", "010140": "291", "010170": "294", "010950": "313", "011070": "282",
    "011200": "323", "012330": "270", "012450": "284", "012750": "324", "015760": "325", "016360": "321",
    "017670": "333", "018260": "267", "021240": "298", "024110": "301", "028050": "279", "028260": "276",
    "028300": "281", "029780": "337", "030200": "336", "030530": "278", "031980": "278", "032640": "333",
    "032820": "284", "032830": "330", "033780": "275", "034020": "299", "034730": "313", "035420": "300",
    "035720": "300", "035900": "285", "036540": "278", "036570": "263", "036930": "278", "039030": "278",
    "039490": "321", "041510": "285", "042660": "291", "042700": "278", "043260": "283", "047040": "279",
    "047050": "334", "047810": "284", "051910": "272", "055550": "301", "058470": "278", "058610": "283",
    "062040": "306", "064350": "284", "064400": "267", "064760": "278", "066570": "307", "067310": "278",
    "068270": "261", "068760": "261", "071050": "321", "078600": "282", "078930": "313", "079550": "284",
    "080220": "278", "084370": "278", "086280": "326", "086520": "272", "086790": "301", "087010": "286",
    "088980": "296", "090430": "266", "095340": "278", "095610": "278", "096770": "313", "098460": "282",
    "105560": "301", "108490": "299", "128940": "261", "131290": "278", "138930": "301", "140410": "268",
    "141080": "261", "145020": "286", "161390": "270", "175330": "301", "178320": "306", "180640": "305",
    "196170": "286", "207940": "261", "214150": "281", "214370": "316", "214450": "281", "218410": "294",
    "222800": "282", "226950": "262", "237690": "261", "240810": "278", "241560": "299", "247540": "283",
    "257720": "308", "259960": "263", "263750": "263", "267250": "291", "267260": "306", "271560": "268",
    "272210": "284", "277810": "299", "278470": "266", "290650": "281", "293490": "263", "298040": "306",
    "298380": "286", "307950": "267", "310210": "261", "316140": "301", "319400": "299", "319660": "278",
    "323280": "282", "323410": "301", "326030": "261", "329180": "291", "347850": "286", "352820": "285",
    "353200": "282", "357780": "278", "373220": "283", "377300": "267", "402340": "278", "403870": "278",
    "437730": "270", "440110": "278", "443060": "291", "950260": "286",
}


def raw_industry(code, industry_no=""):
    """종목의 네이버 업종 원본 번호 — DB 값이 없으면 씨앗에서 찾는다."""
    no = str(industry_no or "")
    if no and not is_theme(no):
        return no
    return RAW_SEED.get(str(code or ""), "")


def ver_num(v):
    """'3' → 3.0 — DB의 섹터 체계 버전 비교용(값이 없으면 0)."""
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return 0.0

# 로봇은 네이버 업종 어디에도 몰려 있지 않아(기계·전기제품·전자부품에 흩어짐)
# 이름에 로봇·로보틱스가 들어가는 종목을 훑어볼 원천 업종을 따로 둔다.
SECTOR_SCAN = {
    "T_ROBOT": ("299", "282", "278", "267", "283", "270"),
}

# 이름 키워드보다 업종 분류를 우선하는 예외(이름만 로봇인 조선기자재 등)
SECTOR_PIN = {
    "059270": "T_MACH",        # 해성에어로보틱스 — 선박 해치·크레인
    "140410": "T_BIO",         # 메지온 — 희귀질환 치료제(식품 업종에 들어 있음)
}
ROBOT_WORDS = ("로봇", "로보틱스", "코봇")

# 네이버 업종 no → 섹터 (업종은 한 섹터에만 속한다)
INDUSTRY_SECTOR = {}
for _no, _nm, _inds, _codes in SECTOR_DEFS:
    for _ind in _inds:
        INDUSTRY_SECTOR[_ind] = _no

# 종목 코드 → 섹터 (업종 매핑보다 우선하는 테마 덮어쓰기)
CODE_SECTOR = {}
for _no, _nm, _inds, _codes in SECTOR_DEFS:
    for _code in _codes:
        CODE_SECTOR[_code] = _no


def sector_name(no):
    """섹터 코드(T_ROBOT)의 표시명. 모르는 코드면 빈 문자열."""
    return SECTOR_NAME.get(str(no or ""), "")


def is_theme(no):
    """통합 섹터 코드인가(네이버 업종 번호와 구분)."""
    return str(no or "") in SECTOR_NAME


def resolve(industry_no, code="", industry_name="", name=""):
    """(네이버 업종, 종목) → (섹터코드, 섹터이름). 매핑이 없으면 원래 업종을 그대로 준다.

    우선순위: 대표 테마 코드 → 고정 예외 → 이름 키워드(로봇·로보틱스) → 업종.
    """
    c = str(code or "").strip()
    ind = str(industry_no or "").strip()
    if c and c in CODE_SECTOR:
        sec = CODE_SECTOR[c]
        return sec, SECTOR_NAME[sec]
    if c and c in SECTOR_PIN:
        sec = SECTOR_PIN[c]
        return sec, SECTOR_NAME[sec]
    nm = str(name or "")
    if nm and any(w in nm for w in ROBOT_WORDS):
        return "T_ROBOT", SECTOR_NAME["T_ROBOT"]
    if ind in INDUSTRY_SECTOR:
        sec = INDUSTRY_SECTOR[ind]
        return sec, SECTOR_NAME[sec]
    return ind, industry_name or ""


def sector_of(industry_no, code="", name=""):
    """섹터 코드만 필요할 때."""
    return resolve(industry_no, code, "", name)[0]


def overridden(code, name=""):
    """원래 업종 목록에서 빼야 하는 종목인가 — 다른 섹터로 덮어쓴 종목."""
    c = str(code or "")
    if c and (c in CODE_SECTOR or c in SECTOR_PIN):
        return True
    nm = str(name or "")
    return bool(nm) and any(w in nm for w in ROBOT_WORDS)


# ------------------------------------------------------------------ 수집(네트워크)
def session(requests_mod):
    s = requests_mod.Session()
    s.headers.update(HEADERS)
    return s


def _get_json(sess, url, tries=2, timeout=12):
    for attempt in range(tries):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code == 200:
                head = r.text.lstrip()[:1]
                if head in ("{", "["):
                    return r.json()
        except Exception:                                   # noqa: BLE001
            pass
        time.sleep(0.4 * (attempt + 1))
    return None


def _num(text, default=None):
    return analyst.to_float(text, default)


def collect_global(sess, trade_date=None):
    """해외 선행지표 + 원/달러 + 코스피·코스닥 전일 투자자별 순매수(억원)."""
    out = {"indices": [], "fx": None, "flows": {}}
    start = "20260101"
    end = (trade_date or time.strftime("%Y%m%d")).replace("-", "")
    for code, name, note in GLOBALS:
        d = _get_json(sess, GLOBAL_INDEX.format(code=code)) or {}
        if not d.get("closePrice"):
            continue
        closes = []
        ch = _get_json(sess, GLOBAL_CHART.format(code=code, start=start, end=end)) or {}
        for row in (ch.get("priceInfos") or [])[-30:]:
            v = row.get("closePrice")
            if v:
                closes.append(round(float(v), 2))
        out["indices"].append({
            "code": code, "name": name, "note": note,
            "value": _num(d.get("closePrice"), 0.0),
            "change": _num(d.get("compareToPreviousClosePrice"), 0.0),
            "change_pct": _num(d.get("fluctuationsRatio"), 0.0),
            "traded_at": d.get("localTradedAt"),
            "bars": closes,
        })
    fx = _get_json(sess, FX_API) or {}
    info = fx.get("exchangeInfo") or {}
    if info.get("closePrice"):
        out["fx"] = {"name": (info.get("name") or "미국 USD").replace("미국 ", ""),
                     "value": _num(info.get("closePrice")),
                     "change": _num(info.get("fluctuations")),
                     "change_pct": _num(info.get("fluctuationsRatio"), 0.0),
                     "traded_at": info.get("localTradedAt")}
    for code in ("KOSPI", "KOSDAQ"):
        t = _get_json(sess, INDEX_TREND.format(code=code)) or {}
        if not t:
            continue
        bd = str(t.get("bizdate") or "")
        out["flows"][code] = {
            "date": "%s-%s-%s" % (bd[:4], bd[4:6], bd[6:8]) if len(bd) == 8 else bd,
            "personal": _num(t.get("personalValue"), 0.0),
            "foreign": _num(t.get("foreignValue"), 0.0),
            "institution": _num(t.get("institutionalValue"), 0.0),
        }
    return out


def collect_industry_groups(sess):
    """네이버 업종 분류 79개: {no: {name,total,chg,rise,fall,steady}}"""
    d = _get_json(sess, INDUSTRY_GROUPS) or {}
    out = {}
    for g in d.get("groups") or []:
        try:
            no = str(g.get("no"))
        except Exception:                                   # noqa: BLE001
            continue
        out[no] = {
            "no": no, "name": g.get("name") or no,
            "total": int(_num(g.get("totalCount"), 0) or 0),
            "chg": _num(g.get("changeRate"), 0.0) or 0.0,
            "rise": int(_num(g.get("riseCount"), 0) or 0),
            "fall": int(_num(g.get("fallCount"), 0) or 0),
            "steady": int(_num(g.get("steadyCount"), 0) or 0),
        }
    return out


# ------------------------------------------------------------------ 섹터 집계(DB)
def _weighted_return(members, days):
    """시가총액 가중 업종 수익률(%)"""
    total_w = 0.0
    acc = 0.0
    for m in members:
        closes = m["closes"]
        if len(closes) <= days:
            continue
        base = closes[-1 - days]
        if not base:
            continue
        r = (closes[-1] / base - 1.0) * 100.0
        w = m.get("market_value") or 0
        if w <= 0:
            w = 1.0
        acc += r * w
        total_w += w
    if total_w <= 0:
        return None
    return acc / total_w


def _load_stock_data(conn):
    """섹터 집계에 필요한 종목별 원자료를 한 번에 모은다."""
    if conn.row_factory is None:
        conn.row_factory = __import__("sqlite3").Row
    stocks = []
    for r in conn.execute(
            "SELECT code,name,market,price,change_pct,volume,trading_value,"
            "market_value,industry_no,industry_name FROM stocks").fetchall():
        code = r["code"]
        bars = conn.execute("SELECT date,close,volume FROM bars WHERE code=? "
                            "ORDER BY date DESC LIMIT 26", (code,)).fetchall()
        bars = list(reversed(bars))
        flows = conn.execute("SELECT date,frgn,organ,indiv,close FROM flows WHERE code=? "
                             "ORDER BY date DESC LIMIT 20", (code,)).fetchall()
        sec_no, sec_nm = resolve(r["industry_no"], code, r["industry_name"] or "",
                                 r["name"] or "")
        stocks.append({
            "code": code, "name": r["name"], "market": r["market"],
            "price": r["price"], "change_pct": r["change_pct"],
            "volume": r["volume"] or 0, "trading_value": r["trading_value"] or 0,
            "market_value": r["market_value"] or 0,
            "industry_no": str(r["industry_no"] or ""),
            "industry_name": r["industry_name"] or "",
            "sector_no": sec_no, "sector_name": sec_nm,
            "closes": [b["close"] for b in bars],
            "vols": [b["volume"] or 0 for b in bars],
            "flows": [dict(f) for f in flows],
        })
    return stocks


def _flow_stats(stock):
    """외국인·기관 순매수 대금(억원) 5일/20일 + 거래대금 추세."""
    flows = stock["flows"]
    close = stock["price"] or (stock["closes"][-1] if stock["closes"] else 0) or 1
    f5 = sum((x["frgn"] or 0) for x in flows[:5]) * close / 1e8
    o5 = sum((x["organ"] or 0) for x in flows[:5]) * close / 1e8
    f20 = sum((x["frgn"] or 0) for x in flows[:20]) * close / 1e8
    o20 = sum((x["organ"] or 0) for x in flows[:20]) * close / 1e8
    values = [(b or 0) * (c or close) for b, c in zip(stock["vols"], stock["closes"])]
    v5 = sum(values[-5:]) / max(1, len(values[-5:])) / 1e8
    v20 = sum(values[-20:]) / max(1, len(values[-20:])) / 1e8
    growth = (v5 / v20 - 1.0) * 100.0 if v20 > 0 else 0.0
    return {"foreign5": f5, "organ5": o5, "foreign20": f20, "organ20": o20,
            "turn5": v5, "turn20": v20, "value_growth": growth}


def _news_stats(conn, codes, trade_date, days=7):
    """최근 뉴스 키워드 모멘텀(0~100)."""
    if not codes:
        return 50.0, 0, 0
    marks = ",".join("?" * len(codes))
    rows = conn.execute(
        "SELECT code,title,dt FROM news WHERE code IN (%s) ORDER BY dt DESC" % marks,
        tuple(codes)).fetchall()
    cutoff = _shift_date(trade_date, -days)
    pos, neg = 0, 0
    per = {}
    for r in rows:
        dt = (r["dt"] or "")[:10]
        if cutoff and dt < cutoff:
            continue
        if per.get(r["code"], 0) >= 2:
            continue
        title = r["title"] or ""
        hit = None
        for w in analyst.POS_WORDS:
            if w in title:
                hit = "p"
                break
        if hit is None:
            for w in analyst.NEG_WORDS:
                if w in title:
                    hit = "n"
                    break
        if not hit:
            continue
        per[r["code"]] = per.get(r["code"], 0) + 1
        if hit == "p":
            pos += 1
        else:
            neg += 1
    if pos + neg == 0:
        return 50.0, 0, 0
    score = analyst.clamp(50.0 + pos * 7.0 - neg * 9.0)
    return round(score, 1), pos, neg


def _shift_date(date_str, days):
    import datetime
    try:
        d = datetime.date(*[int(x) for x in date_str.split("-")])
    except Exception:                                       # noqa: BLE001
        return ""
    return (d + datetime.timedelta(days=days)).isoformat()


def _pct_rank(value, values):
    if not values:
        return 50.0
    lo, hi = min(values), max(values)
    if hi <= lo:
        return 50.0
    return (value - lo) / (hi - lo) * 100.0


def _day_change(members):
    """섹터 당일 등락률(%) — 시가총액 가중. 네이버 업종 요약이 없을 때(통합 섹터) 쓴다."""
    total_w = 0.0
    acc = 0.0
    for m in members:
        w = m.get("market_value") or 0
        if w <= 0:
            w = 1.0
        acc += (m.get("change_pct") or 0.0) * w
        total_w += w
    if total_w <= 0:
        return None
    return round(acc / total_w, 2)


def _sector_universe(no, groups):
    """섹터에 묶인 네이버 업종의 전체 종목 수(분석 대상이 아닌 종목 포함)."""
    inds = SECTOR_INDUSTRIES.get(no) or ()
    total = 0
    for ind in inds:
        total += int((groups.get(ind) or {}).get("total") or 0)
    return total + len(SECTOR_EXTRAS.get(no) or ())


def build_sector_stats(conn, groups, trade_date, log=print, min_members=3):
    """연관 섹터별 강세·약세 점수와 대장주를 계산한다.

    종목은 네이버 업종이 아니라 통합 섹터(로봇·제약·바이오·2차전지 …)로 묶인다.
    """
    stocks = _load_stock_data(conn)
    by_no = {}
    for s in stocks:
        if not s["sector_no"]:
            continue
        by_no.setdefault(s["sector_no"], []).append(s)

    scores = {r["code"]: r["score"] for r in
              conn.execute("SELECT code,score FROM analysis").fetchall()}

    raw = []
    for no, members in by_no.items():
        g = groups.get(no) or {}
        theme = is_theme(no)
        stat = [_flow_stats(m) for m in members]
        f5 = sum(x["foreign5"] + x["organ5"] for x in stat)
        o20 = sum(x["organ20"] for x in stat)
        f20 = sum(x["foreign20"] for x in stat)
        turn5 = sum(x["turn5"] for x in stat)
        growth = (sum(x["value_growth"] * max(x["turn5"], 1) for x in stat) /
                  max(sum(max(x["turn5"], 1) for x in stat), 1))
        ret1 = _weighted_return(members, 1)
        ret5 = _weighted_return(members, 5)
        ret20 = _weighted_return(members, 20)
        up = sum(1 for m in members if (m["change_pct"] or 0) > 0)
        breadth = up / len(members) * 100.0
        news, npos, nneg = _news_stats(conn, [m["code"] for m in members], trade_date)
        flow_intensity = (f5 / (turn5 * 5) * 100.0) if turn5 > 0 else 0.0
        day_chg = g.get("chg") if g else _day_change(members)
        raw.append({
            "no": no, "name": (SECTOR_NAME.get(no) or g.get("name")
                               or members[0]["industry_name"]
                               or members[0]["industry_no"]),
            "members": members, "n": len(members),
            "day_chg": day_chg, "day_rise": g.get("rise"),
            "day_fall": g.get("fall"),
            "naver_total": (g.get("total") if g else None)
            or (_sector_universe(no, groups) if theme else None),
            "ret1": ret1, "ret5": ret5, "ret20": ret20,
            "foreign5": f5, "foreign20": f20, "flow5": f5,
            "flow20": f20 + o20, "organ20": o20,
            "turn5": turn5, "value_growth": growth,
            "flow_intensity": flow_intensity,
            "breadth": breadth, "news": news, "news_pos": npos, "news_neg": nneg,
        })

    cand = [r for r in raw if r["n"] >= min_members]
    if len(cand) < 8:
        cand = [r for r in raw if r["n"] >= 2]
    pool = cand or raw

    def ranks(key):
        vals = [r[key] for r in pool if r[key] is not None]
        return vals

    v_ret1, v_ret5, v_ret20 = ranks("ret1"), ranks("ret5"), ranks("ret20")
    v_flow, v_growth = ranks("flow_intensity"), ranks("value_growth")
    v_news, v_breadth = ranks("news"), ranks("breadth")

    for r in raw:
        if r not in pool or r["ret5"] is None:
            r["score"] = None
            continue
        p1 = _pct_rank(r["ret1"] if r["ret1"] is not None else 0, v_ret1)
        p5 = _pct_rank(r["ret5"], v_ret5)
        p20 = _pct_rank(r["ret20"] if r["ret20"] is not None else 0, v_ret20)
        pf = _pct_rank(r["flow_intensity"], v_flow)
        pv = _pct_rank(r["value_growth"], v_growth)
        pn = _pct_rank(r["news"], v_news)
        pb = _pct_rank(r["breadth"], v_breadth)
        r["score"] = round(0.14 * p1 + 0.22 * p5 + 0.12 * p20 + 0.20 * pf +
                           0.16 * pv + 0.10 * pn + 0.06 * pb, 1)

    ranked = [r for r in pool if r["score"] is not None]
    ranked.sort(key=lambda r: -r["score"])

    def leaders(r):
        def rank_key(m):
            closes = m["closes"]
            ret5 = ((closes[-1] / closes[-6] - 1) * 100) if len(closes) > 5 else 0
            return 0.80 * (scores.get(m["code"]) or 40) + \
                0.20 * analyst.clamp(50 + ret5 * 3)
        members = sorted(r["members"], key=lambda m: -rank_key(m))
        out = []
        for i, m in enumerate(members[:3]):
            chg = ((m["closes"][-1] / m["closes"][-2] - 1) * 100
                   if len(m["closes"]) > 1 else 0)
            out.append({"code": m["code"], "name": m["name"],
                        "price": m["price"], "chg": round(chg, 2),
                        "score": scores.get(m["code"]), "rank": i + 1})
        return out

    def pack(r, kind):
        ret5 = r["ret5"] or 0.0
        ret20 = r["ret20"] or 0.0
        flow = r["flow5"] if abs(r["flow5"]) > 0 else r["organ20"]
        if kind == "strong":
            reason = ("5일 %+.1f%% · 20일 %+.1f%% · 외인·기관 5일 %+.0f억 · "
                      "거래대금 %+.0f%% · 뉴스 %d점") % (
                ret5, ret20, r["flow5"], r["value_growth"], r["news"])
        else:
            reason = ("5일 %+.1f%% · 20일 %+.1f%% · 외인·기관 5일 %+.0f억 · "
                      "상승종목 %d/%d · 뉴스 %d점") % (
                ret5, ret20, r["flow5"], int(round(r["breadth"] * r["n"] / 100)),
                r["n"], r["news"])
        return {
            "no": r["no"], "name": r["name"], "kind": kind,
            "score": r["score"],
            "day_chg": round(r["day_chg"], 2) if r["day_chg"] is not None else None,
            "ret1": round(r["ret1"] or 0, 1),
            "ret5": round(ret5, 1), "ret20": round(ret20, 1),
            "flow5": round(r["flow5"], 0), "flow20": round(r["flow20"], 0),
            "value_growth": round(r["value_growth"], 0),
            "news": r["news"], "breadth": round(r["breadth"], 0),
            "n": r["n"], "u": int(r["naver_total"] or r["n"]),
            "leaders": leaders(r), "reason": reason,
        }

    strong, weak = [], []
    for r in ranked[:6]:
        strong.append(pack(r, "strong"))
    for r in ranked[-3:]:
        if any(s["no"] == r["no"] for s in strong):
            continue
        weak.append(pack(r, "weak"))
    weak.reverse()      # 점수 낮은 순

    all_row = [{"no": r["no"], "name": r["name"], "score": r["score"],
                "day_chg": round(r["day_chg"], 2) if r["day_chg"] is not None else None,
                "ret5": round(r["ret5"] or 0, 1), "flow5": round(r["flow5"], 0),
                "n": r["n"], "u": int(r["naver_total"] or r["n"])} for r in ranked]
    all_row += [{"no": r["no"], "name": r["name"], "score": None,
                 "day_chg": round(r["day_chg"], 2) if r["day_chg"] is not None else None,
                 "ret5": round(r["ret5"] or 0, 1) if r["ret5"] is not None else None,
                 "flow5": round(r["flow5"], 0), "n": r["n"],
                 "u": int(r["naver_total"] or r["n"])}
                for r in raw if r["score"] is None]

    log("    섹터 %d개 (점수 산출 %d개) · 강세 %s / 약세 %s" % (
        len(raw), len(ranked), [s["name"] for s in strong], [s["name"] for s in weak]))
    return {"strong": strong, "weak": weak, "all": all_row,
            "count": len(raw), "scored": len(ranked)}


# ------------------------------------------------------------------ 장중 시나리오
def _round(v, unit=1.0):
    return round(v / unit) * unit


def _ro(word):
    """'조선' + 로/으로."""
    return word + ("으로" if analyst._has_jong(word) else "로")


def build_intraday(market, glob, sectors, trade_date):
    """해외 선행지표·환율·전일 수급·섹터 전망 → 08:00~20:00(NXT+KRX) 7구간 장중 시나리오."""
    idx = {i["code"]: i for i in (market.get("indices") or [])}
    kospi, kosdaq = idx.get("KOSPI") or {}, idx.get("KOSDAQ") or {}
    us = {g["code"]: g for g in (glob.get("indices") or [])}
    nas, spx = us.get(".IXIC") or {}, us.get(".INX") or {}
    dow, sox = us.get(".DJI") or {}, us.get(".SOX") or {}
    fx = glob.get("fx") or {}
    flows = glob.get("flows") or {}
    kf, qf = flows.get("KOSPI") or {}, flows.get("KOSDAQ") or {}

    n_pct, s_pct = nas.get("change_pct") or 0, spx.get("change_pct") or 0
    d_pct, x_pct = dow.get("change_pct") or 0, sox.get("change_pct") or 0
    fx_pct = fx.get("change_pct") or 0

    us_bias = 0.38 * n_pct + 0.26 * s_pct + 0.14 * d_pct + 0.22 * x_pct
    gap = analyst.clamp(us_bias - 0.55 * fx_pct, -2.8, 2.8)
    k_close = kospi.get("value") or 0
    k_prev_pct = kospi.get("change_pct") or 0
    k_ma20, k_ma60 = kospi.get("ma20"), kospi.get("ma60")

    strong = sectors.get("strong") or []
    weak = sectors.get("weak") or []
    lead = strong[0] if strong else {}
    second = strong[1] if len(strong) > 1 else {}
    dest = strong[2] if len(strong) > 2 else (second or {})
    lag = weak[0] if weak else {}
    fx_val = fx.get("value")
    k_foreign = kf.get("foreign") or 0
    k_inst = kf.get("institution") or 0
    k_pers = kf.get("personal") or 0

    def money(v):
        if v is None:
            return "-"
        return format(v, "+,.0f") + "억"

    def pcttxt(v):
        return "%+.2f%%" % (v or 0)

    direction = "상승 출발" if gap >= 0.35 else "하락 출발" if gap <= -0.35 else "보합 출발"
    tone = "up" if gap >= 0.35 else "down" if gap <= -0.35 else "mixed"

    open_lo = k_close * (1 + (gap - 0.30) / 100)
    open_hi = k_close * (1 + (gap + 0.30) / 100)

    # ---- 0) 08:00~08:50 NXT 프리마켓
    lead_nm = lead["name"] if lead else "주도 업종"
    lead_pick = lead["leaders"][0]["name"] if lead.get("leaders") else "-"
    s0 = {
        "strategy": "관망" if abs(gap) < 0.35 else ("분할매수" if gap >= 0.5 and tone == "up" else "관망"),
        "flow": "미국장(%s) 영향이 NXT 프리마켓 호가에 첫 반영 — %s 대장주(%s) 갭 강도 탐색" % (
            pcttxt(n_pct), lead_nm, lead_pick),
        "checks": [
            "08:00~08:50 프리마켓은 유동성이 얇아 과도한 갭 추격보다 호가 잔량·방향성만 확인",
            "08:50~09:00 KRX 시가 단일가 접수를 위해 NXT 호가가 일시 정지되므로 08:50 이전 체결 흐름 체크",
            "해외 선행(나스닥 %s · SOX %s)과 프리마켓 대장주 갭 방향이 일치하는지 확인" % (
                pcttxt(n_pct), pcttxt(x_pct)),
        ],
        "basis": "NXT 프리마켓(08:00~08:50) · 미국장 %s · 원/달러 %s" % (
            pcttxt(n_pct), pcttxt(fx_pct)),
        "range": "예상 갭 %s (%s ~ %s)" % (
            pcttxt(gap), format(_round(open_lo, 10), ",.0f"), format(_round(open_hi, 10), ",.0f")),
    }

    # ---- 1) 08:50~09:30 KRX 시초가·단일가 & 초기 수급
    checks1 = []
    if abs(gap) >= 0.5:
        checks1.append("시초 거래대금이 전일 동시간(약 2.5조)의 110%를 넘는지 — "
                       "갭 방향의 힘이 실린 신호")
    else:
        checks1.append("시초 30분 거래대금 2조원 돌파 여부 — 방향성 확인의 첫 조건")
    checks1.append("갭 상승 후 30분 안에 시가(%s)를 이탈하면 '갭 메우기'로 보고 추격 중단"
                   % format(_round(k_close * (1 + gap / 100), 10), ",.0f"))
    if fx_val:
        checks1.append("원/달러 %s원 — %s원 위로 뛰면 외국인 환차손 부담으로 수급이 꺾입니다"
                       % (format(fx_val, ",.1f"), format(_round(fx_val * 1.006, 5), ",.0f")))
    else:
        checks1.append("원/달러 환율과 외국인 선물 동향을 함께 확인")

    if k_foreign < -300:
        f1 = "외국인 전일 %s 순매도 여파로 시초 매도 물량 소화 구간" % money(k_foreign)
    elif k_foreign > 300:
        f1 = "외국인 전일 %s 순매수 — 시초부터 대형주 위주 매수 유입 기대" % money(k_foreign)
    else:
        f1 = "외국인 전일 %s로 중립 — 개인 %s 수급이 시초 방향을 가릅니다" % (
            money(k_foreign), money(k_pers))
    if lead:
        f1 += " · %s 대장주(%s) 시초 호가 확인" % (
            lead["name"], lead["leaders"][0]["name"] if lead.get("leaders") else "-")

    strat1 = ("공격" if gap >= 1.0 and tone == "up" else
              "분할매수" if gap >= 0.35 else
              "관망" if gap <= -0.35 else "분할매수")
    # 해외 신호와 국내 약세 섹터의 충돌(예: SOX 급등 vs 반도체 약세) 점검
    cross = None
    semi_weak = next((w for w in weak if "반도체" in (w.get("name") or "")), None)
    if semi_weak and (sox.get("change_pct") or 0) >= 1.5:
        cross = ("SOX %s 급등 vs 전일 국내 반도체 %s — %s의 갭 반등 시도가 나올 수 있으나 "
                 "5일 %+.1f%% 낙폭을 되돌리는지로 진위 판단" % (
                     pcttxt(sox.get("change_pct")), pcttxt(semi_weak.get("day_chg")),
                     semi_weak["name"], semi_weak.get("ret5") or 0))
        checks1.append(cross)

    s1 = {
        "strategy": strat1,
        "flow": f1,
        "checks": checks1,
        "basis": "나스닥 %s · S&P500 %s · SOX %s · 원/달러 %s → 추정 갭 %s" % (
            pcttxt(n_pct), pcttxt(s_pct), pcttxt(x_pct), pcttxt(fx_pct), pcttxt(gap)),
        "range": "%s ~ %s" % (format(_round(open_lo, 10), ",.0f"),
                              format(_round(open_hi, 10), ",.0f")),
    }

    # ---- 2) 주도 섹터 형성
    f2 = ""
    if lead:
        f2 = "%s가 5일 %+.1f%%, 외인·기관 %s으로 자금이 가장 먼저 붙는 자리 — 대장주 %s" % (
            lead["name"], lead.get("ret5") or 0, money(lead.get("flow5")),
            ", ".join(l["name"] for l in (lead.get("leaders") or [])[:2]))
    if second:
        f2 += " · 2차 후보 %s(5일 %+.1f%%)" % (second["name"], second.get("ret5") or 0)
    checks2 = []
    if lead:
        checks2.append("%s 업종 지수가 +1.5%%를 넘고 상승 종목이 %d/%d 이상이면 주도주 확정"
                       % (lead["name"], max(1, int(lead["n"] * 0.6)), lead["n"]))
        checks2.append("기관 순매수 상위 업종에 %s가 들어오는지(장중 기관 매수 집계)" % lead["name"])
    if lead.get("leaders"):
        lc = lead["leaders"][0]
        checks2.append("%s가 전일 고가(%s원)를 거래량과 함께 돌파하는지"
                       % (lc["name"], format(_round((lc.get("price") or 0) * 1.02, 5), ",.0f")))
    checks2.append("코스닥 %s — 코스피 대비 강하면 개인 수급이 2차전지·바이오로 이동"
                   % pcttxt(kosdaq.get("change_pct")))
    if not lead:
        checks2.append("업종별 상승 종목 수 상위 3개 업종을 장중에 직접 확인")
        checks2.append("시초 강했던 종목이 10시까지 상승을 유지하는 업종을 주도 업종으로 판단")
    strat2 = "공격" if tone == "up" and lead else ("분할매수" if lead else "관망")
    s2 = {
        "strategy": strat2,
        "flow": f2 or "주도 섹터가 아직 뚜렷하지 않아 업종별 상승 종목 수로 후보를 압축합니다",
        "checks": checks2,
        "basis": "전일 코스피 %s · 기관 %s · 코스닥 %s" % (
            pcttxt(k_prev_pct), money(k_inst), pcttxt(kosdaq.get("change_pct"))),
        "range": "코스피 %s ~ %s" % (
            format(_round(k_close * (1 + (gap - 0.2) / 100), 10), ",.0f"),
            format(_round(k_close * (1 + (gap + 0.7) / 100), 10), ",.0f")),
    }

    # ---- 3) 점심 눌림 & 순환매
    f3 = ""
    if lead and dest:
        f3 = "%s 차익실현 물량 → %s 2차 순환매 이동 후보" % (lead["name"], _ro(dest["name"]))
    if lag:
        f3 += " · %s는 5일 %+.1f%%로 낙폭이 커 반등 시도 자리" % (
            lag["name"], lag.get("ret5") or 0)
    checks3 = [
        "코스피 20일선(%s) 위에서 눌림이 멈추는지 — 이탈하면 오후 반등은 제한적" %
        (format(k_ma20, ",.0f") if k_ma20 else "-"),
        "오전 상승 업종의 거래대금이 줄고 하락 업종에 늘면 순환매 신호",
        "점심시간(12:00~13:00) 거래 공백에 급락하는 종목은 오후 변동성 확대 위험",
    ]
    if lead.get("leaders"):
        s3_stock = lead["leaders"][0]
        checks3.append("%s 5일선(%s원 부근) 지지 여부로 1차 분할 자리 판단" % (
            s3_stock["name"],
            format(_round((s3_stock.get("price") or 0) * 0.96, 5), ",.0f")))
    s3 = {
        "strategy": "관망" if tone == "down" else "분할매수",
        "flow": f3 or "오전 주도주 차익실현과 저평가 업종 반등이 교차하는 구간",
        "checks": checks3,
        "basis": "강세 상위 %s / 약세 %s" % (
            ", ".join(s["name"] for s in strong[:3]) or "-",
            ", ".join(s["name"] for s in weak[:2]) or "-"),
        "range": "코스피 %s ~ %s" % (
            format(_round(k_close * (1 + (gap - 0.9) / 100), 10), ",.0f"),
            format(_round(k_close * (1 + (gap + 0.3) / 100), 10), ",.0f")),
    }

    # ---- 4) 오후 재쏠림
    f4 = ""
    if tone == "up":
        f4 = "외국인 프로그램 매수가 %s 쪽으로 재유입되면 추세 강화 — 오전 고점 돌파 시도" % (
            lead["name"] if lead else "대형주")
    elif tone == "down":
        f4 = "반등 시도가 나와도 %s 등 약세 업종에 매도가 이어지면 지수는 하단 재확인" % (
            lag["name"] if lag else "수출주")
    else:
        f4 = "%s와 %s 사이에서 오후 수급이 갈리는 구간 — 종목별 차별화" % (
            lead["name"] if lead else "강세 업종", lag["name"] if lag else "약세 업종")
    checks4 = [
        "오후 13:30 기관 순매수 상위 업종이 오전과 같은지(같으면 추세 지속, 바뀌면 순환매)",
        "코스피 60일선(%s) 회복 여부 — 회복 시 다음 주 추세 전환 후보" %
        (format(k_ma60, ",.0f") if k_ma60 else "-"),
        "당일 +5% 이상 급등 종목의 윗꼬리 길이 — 차익실현 시작 신호",
    ]
    if lead.get("leaders"):
        lc = lead["leaders"][0]
        checks4.append("%s 목표가 도달 시 1차 익절(보유량 30~50%%) 규칙 유지" % lc["name"])
    s4 = {
        "strategy": "공격" if tone == "up" else ("관망" if tone == "down" else "분할매수"),
        "flow": f4,
        "checks": checks4,
        "basis": "외국인·기관 5일 %s (강세 섹터 합산) · 전일 기관 %s" % (
            money(sum(s.get("flow5", 0) for s in strong[:3])),
            money(k_inst)),
        "range": "코스피 %s ~ %s" % (
            format(_round(k_close * (1 + (gap - 0.4) / 100), 10), ",.0f"),
            format(_round(k_close * (1 + (gap + 1.1) / 100), 10), ",.0f")),
    }

    # ---- 5) 동시호가·종가베팅
    cands = []
    for s in strong[:3]:
        for l in (s.get("leaders") or []):
            if (l.get("score") or 0) >= 50 and l.get("code"):
                cands.append("%s(%s, %s %d점)" % (l["name"], s["name"], l["code"],
                                                  l.get("score") or 0))
                break
    f5 = ("종가베팅 후보: " + " · ".join(cands)) if cands else "종가베팅 후보 없음 — 관망"
    checks5 = [
        "15:20 동시호가 진입 전 프로그램 매매 잔량 방향 확인",
        "종가 5분 거래량이 전일 대비 130% 이상이면 기관·외인 마감 매수로 해석",
        "당일 상승 업종 중 종가까지 고가권을 유지하는 업종이 다음 거래일 주도 후보",
    ]
    if lag:
        checks5.append("%s 업종은 종가 무렵 낙폭 축소 여부로 다음 주 반등 가능성 판단" % lag["name"])
    s5 = {
        "strategy": "분할매수" if tone != "down" else "관망",
        "flow": f5,
        "checks": checks5,
        "basis": "당일 갭 %s · 다음 거래일 시초까지 이어지는 수급은 종가에 결정" % pcttxt(gap),
        "range": "코스피 %s ~ %s (종가)" % (
            format(_round(k_close * (1 + (gap - 0.2) / 100), 10), ",.0f"),
            format(_round(k_close * (1 + (gap + 0.9) / 100), 10), ",.0f")),
    }

    # ---- 6) 15:40~20:00 NXT 애프터마켓
    s6 = {
        "strategy": "분할매수" if tone == "up" and cands else "관망",
        "flow": "장 마감 후 공시·수주·실적 발표가 NXT 애프터마켓(15:40~20:00)에 즉시 반영 — %s 시간외 수급 확인" % lead_nm,
        "checks": [
            "15:30~16:00 KRX 종가 기준 종가매매 체결 후 15:40부터 본격 애프터마켓 호가 재형성",
            "장마감 직후(15:30~17:00) 대형 수주·실적·자사주 공시 종목에 시간외 수급 쏠림 여부 체크",
            "미국 선물(나스닥100 선물) 저녁 흐름에 따라 18:00 이후 반도체·성장주 동조 반응",
        ],
        "basis": "NXT 애프터마켓(15:40~20:00) · 장중 주도 %s · 익일 갭 선행 시그널" % lead_nm,
        "range": "종가 대비 ±1.5%% 내외 변동성 유의",
    }

    slots = []
    for i, (start, end, title) in enumerate(SESSION_SLOTS):
        body = (s0, s1, s2, s3, s4, s5, s6)[i]
        slots.append({"start": start, "end": end, "title": title, **body})

    basis_lines = [
        "해외: 나스닥 %s · S&P500 %s · 다우 %s · SOX %s" % (
            pcttxt(n_pct), pcttxt(s_pct), pcttxt(d_pct), pcttxt(x_pct)),
        "환율: 원/달러 %s (%s)" % (
            format(fx_val, ",.1f") if fx_val else "-", pcttxt(fx_pct)),
        "전일 수급: 코스피 외국인 %s · 기관 %s · 개인 %s" % (
            money(k_foreign), money(k_inst), money(k_pers)),
        "전일 지수: 코스피 %s (%s) · 코스닥 %s (%s)" % (
            format(k_close, ",.2f") if k_close else "-", pcttxt(k_prev_pct),
            format(kosdaq.get("value") or 0, ",.2f"), pcttxt(kosdaq.get("change_pct"))),
    ]
    summary = "%s — 갭 %s, %s. %s" % (
        direction, pcttxt(gap),
        ("%s 주도 예상" % lead["name"]) if lead else "주도 섹터는 개장 후 확인",
        "오후까지 추세 유지 우위" if tone == "up" else
        "반등 시 매도 대응" if tone == "down" else "종목별 차별화 장세")
    return {
        "base_date": trade_date,
        "session": "다음 거래일",
        "gap": round(gap, 2), "tone": tone, "direction": direction,
        "kospi_base": k_close, "summary": summary,
        "cross": cross,
        "basis": basis_lines, "slots": slots,
    }


def save(conn, key, obj):
    conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)",
                 (key, json.dumps(obj, ensure_ascii=False)))
    conn.commit()
