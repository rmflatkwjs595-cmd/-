# -*- coding: utf-8 -*-
"""AI 주식 애널리스트 - Flask 백엔드.

GET /api/load            시장 브리핑 + Top Pick 카드 목록(64KB 미만) + 4대 타점별 추천 + rec_stats 요약
GET /api/forecast_20d   한 달(20거래일) 뒤 예상가 전 종목 목록(검색·정렬·페이지)
GET /api/recs            추천 이력 전체(목표가·손절가 도달 채점·복기 코멘트) — 트래커 필터/전체 보기용
GET /api/stock/<code>    종목 상세 리포트(DB) · 없으면 네이버 라이브 분석(신규상장주는 일봉 5개부터)
                         — 관리·거래정지·경보 종목은 분석은 그대로 보여 주고 경고 배지(warn)를 함께 준다
GET /api/search?q=       전 종목(all_stocks: 이름·코드·초성) + 네이버 자동완성

데이터는 analyst.db(SQLite)에 있고, 없으면 네이버 증권 API를 즉석 호출한다.
"""

import datetime
import json
import time
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading

from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, make_response, request, send_from_directory

import analyst
import build_db
import ml_model
import sectors

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR") or HERE
DB_PATH = os.path.join(DATA_DIR, "analyst.db")

CODE_RE = re.compile(r"^[0-9A-Za-z]{6}$")
JAMO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
SETUP_KEYS = ("bounce", "pre_rally", "breakout", "pullback")
SETUP_N = 10        # 타점별 추천 종목 수(/api/load 64KB 유지)
TOP_N = 15          # 탭별 카드 수
BUY_READY_N = 10    # 🎯 매수가 도달 TOP 10 종목 수
DAY_TRADE_N = 10    # ⚡ 당일 단타 TOP 10 종목 수
BUY_NEAR_LO = 0.985 # 매수가 하단 -1.5%까지는 '근접'으로 본다
BUY_NEAR_HI = 1.02  # 매수가 상단 +2%까지는 '근접'으로 본다
BUY_RR_FULL = 4.0   # 손익비 만점 기준(4.0 이상이면 100점)
CHART_BARS = 180    # 상세 차트 일봉 수
TF_LIMIT = {"day": CHART_BARS, "week": 156, "month": 120, "year": 15}

app = Flask(__name__)
# 한글을 \uXXXX로 풀어 쓰지 않는다 — /api/load 응답이 64KB 아래로 들어오게(약 22% 절감)
app.json.ensure_ascii = False


# ------------------------------------------------------- web / PWA (정적 화면)
# index.html(PWA 화면) · manifest · 서비스 워커 · 앱 아이콘을 같은 서버에서 서빙한다.
MANIFEST = {
    "name": "나만의 주식 애널리스트",
    "short_name": "주식애널",
    "description": "AI 주식 애널리스트 — 시장 브리핑, 타점별 추천, 종목 상세 분석",
    "lang": "ko",
    "start_url": "/",
    "scope": "/",
    "display": "standalone",
    "orientation": "any",
    "theme_color": "#0b0f17",
    "background_color": "#0b0f17",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
    ],
}

# 설치 조건(installability)을 만족하는 최소 서비스 워커.
# 캐시를 두지 않고 네트워크로 그대로 넘겨서, 서버 화면·시세가 항상 최신으로 보이게 한다.
SW_JS = """/* 나만의 주식 애널리스트 - PWA service worker (fetch pass-through) */
const VERSION = 'stock-analyst-v1';

self.addEventListener('install', (event) => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  event.respondWith(fetch(event.request, { cache: 'no-store' }));
});
"""


@app.get("/")
def index_page():
    """웹사이트 첫 화면(PWA).

    APK·WebView가 예전 index.html을 캐시해 새 화면(정량 칩·여백 수정)이 안 뜨는 문제가 있어,
    화면 파일은 어떤 캐시에도 남지 않게 no-store 헤더를 함께 보낸다.
    """
    resp = make_response(send_from_directory(HERE, "index.html", max_age=0))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    # 예전 파일로 304(Not Modified)가 돌아가지 않게 검증자도 함께 지운다
    for h in ("ETag", "Last-Modified"):
        try:
            del resp.headers[h]
        except KeyError:
            pass
    return resp


@app.get("/manifest.json")
def manifest():
    resp = jsonify(MANIFEST)
    resp.headers["Content-Type"] = "application/manifest+json; charset=utf-8"
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@app.get("/sw.js")
def service_worker():
    resp = app.response_class(SW_JS, mimetype="application/javascript")
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["Service-Worker-Allowed"] = "/"
    return resp


@app.get("/icon-192.png")
def icon_192():
    return send_from_directory(HERE, "icon-192.png", mimetype="image/png", max_age=604800)


@app.get("/icon-512.png")
def icon_512():
    return send_from_directory(HERE, "icon-512.png", mimetype="image/png", max_age=604800)


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(HERE, "icon-192.png", mimetype="image/png", max_age=604800)


# ------------------------------------------------------------------ helpers
def _keep_jerry_note(a, computed):
    """제리가 직접 쓴 ANALYST NOTE가 있으면 엔진 문장으로 덮지 않는다.

    compute_targets_and_note()는 저장된 리포트로 문단을 다시 만들기 때문에 그대로 두면
    제리가 확정한 문장이 요청마다 사라진다. jerry_updated가 있는 리포트는 문단·코멘트를
    저장본으로 되돌리고, 목표가·손절가 같은 계산 값만 새로 받는다.
    """
    stored = a.get("note_paras") if a.get("jerry_updated") else None
    merged = dict(a)
    merged.update(computed or {})
    if stored:
        merged["note_paras"] = stored
        merged["comment"] = a.get("comment") or " ".join(stored)
    return merged


def _recs_v2_done(conn):
    try:
        row = conn.execute("SELECT v FROM meta WHERE k='recs_v2_seeded'").fetchone()
        return bool(row and row[0] == "1")
    except sqlite3.Error:
        return False


def _migrate_recs_v2(conn, seed):
    """1회성: 목표가 +5% 하한 보정 전에 시드된 복기 이력을 최신 보정본으로 맞춘다.

    '함께 쓰기'로 격리된 DATA_DIR DB는 예전 시드 75건이 남아 승률이 83%로 보였다.
    시뮬(sim) 행과 2026-12-11 이전 행을 시드 값으로 UPDATE하고, 없으면 INSERT한다.
    """
    upd_cols = ["rec_price", "buy_low", "buy_high", "target_price", "stop_price",
                "score", "mlp_prob", "status", "resolved_date", "hold_days",
                "max_ret", "min_ret", "final_ret", "vol_ratio", "flip_day",
                "review_note", "updated_at"]
    upd = ("UPDATE recommendation_history SET " + ",".join("%s=?" % c for c in upd_cols) +
           " WHERE rec_date=? AND code=?")
    ins_cols = ["rec_date", "code", "name"] + upd_cols + ["source", "created_at"]
    ins = ("INSERT OR IGNORE INTO recommendation_history (%s) VALUES (%s)"
           % (",".join(ins_cols), ",".join("?" for _ in ins_cols)))
    for r in (seed.get("recs") or []):
        if not (r.get("source") == "sim" or str(r.get("rec_date") or "") < "2026-12-11"):
            continue
        cur = conn.execute(upd, [r.get(c) for c in upd_cols] +
                           [r.get("rec_date"), r.get("code")])
        if not cur.rowcount:
            conn.execute(ins, [r.get(c) for c in ins_cols])
    conn.execute("INSERT OR REPLACE INTO meta (k, v) VALUES ('recs_v2_seeded', '1')")


_SEED_MLP = [None]          # 시드 신경망(버전, JSON 원문) 캐시 — 프로세스당 한 번만 푼다


def _seed_mlp():
    if _SEED_MLP[0] is None:
        try:
            import _seed_recs
            raw = (_seed_recs.load_seed().get("metas") or {}).get("mlp_model") or ""
            _SEED_MLP[0] = (int(json.loads(raw).get("v") or 0), raw)
        except Exception:                                   # noqa: BLE001
            _SEED_MLP[0] = (0, "")
    return _SEED_MLP[0]


def _upgrade_model_from_seed(conn):
    """시드(_seed_recs.py)의 신경망이 DB보다 새 버전이면 그걸로 바꾼다.

    전체 재학습(build_db --rebuild-only)이 오래 걸리는 미니앱 샌드박스에서도 새 모델을
    바로 쓰게 하는 빠른 길이다. 저장된 분석 값은 재학습이 끝날 때 한 번에 맞춰지고,
    그 전에는 /api/stock이 지금 모델로 그 종목만 다시 계산해 보여 준다.
    """
    sv, raw = _seed_mlp()
    if not raw or sv <= 0:
        return False
    try:
        row = conn.execute("SELECT v FROM meta WHERE k='mlp_model'").fetchone()
        cur = int(json.loads(row[0]).get("v") or 0) if row and row[0] else 0
    except Exception:                                       # noqa: BLE001
        cur = 0
    if sv <= cur:
        return False
    try:
        conn.execute("INSERT OR REPLACE INTO meta(k, v) VALUES('mlp_model', ?)", (raw,))
        conn.commit()
    except sqlite3.Error:
        return False
    return True


_SECTORS_OK = False


def _ensure_sectors(conn):
    """업종(46~79개) → 실전 연관 섹터(16개) 일회성 변환.

    이미 새 섹터 체계로 만들어진 DB(meta.sectors_ver)면 아무 것도 하지 않는다.
    미니앱 안의 오래된 DB처럼 마이그레이션 전 데이터가 남아 있어도, 첫 요청에서
    종목·카드·섹터 요약을 새 체계로 맞춘다(종목 160개 · 1~2초).
    """
    global _SECTORS_OK
    if _SECTORS_OK:
        return
    try:
        row = conn.execute("SELECT v FROM meta WHERE k='sectors_ver'").fetchone()
        if row and str(row["v"] if hasattr(row, "keys") else row[0]) == sectors.SECTOR_VER:
            _SECTORS_OK = True
            return
        for col in ("raw_industry_no TEXT", "raw_industry_name TEXT"):
            try:
                conn.execute("ALTER TABLE stocks ADD COLUMN %s" % col)
            except sqlite3.Error:
                pass
        rows = conn.execute("SELECT code,name,industry_no,industry_name,"
                            "COALESCE(raw_industry_no,'') raw_no,"
                            "COALESCE(raw_industry_name,'') raw_nm FROM stocks").fetchall()
        for r in rows:
            code, nm = r["code"], r["name"] or ""
            # 네이버 업종 원본(raw)이 있으면 그것으로 섹터를 다시 계산한다
            base_no = sectors.raw_industry(code, r["raw_no"] or r["industry_no"] or "")
            base_nm = r["raw_nm"] or r["industry_name"] or ""
            sec_no, sec_nm = sectors.resolve(base_no, code, base_nm, nm)
            if sec_no == base_no and not sec_nm:
                sec_nm = r["industry_name"] or ""
            raw_no = base_no if (base_no and not sectors.is_theme(base_no)) else ""
            raw_nm = base_nm if raw_no else ""
            if sec_no != (r["industry_no"] or "") or sec_nm != (r["industry_name"] or "") \
                    or raw_no != (r["raw_no"] or ""):
                conn.execute("UPDATE stocks SET industry_no=?, industry_name=?,"
                             "raw_industry_no=?, raw_industry_name=? WHERE code=?",
                             (sec_no, sec_nm, raw_no, raw_nm, code))
        conn.execute("DELETE FROM sector_members")
        conn.executemany(
            "INSERT OR REPLACE INTO sector_members(sector_no,sector_name,code) VALUES(?,?,?)",
            [(r["industry_no"], r["industry_name"], r["code"]) for r in
             conn.execute("SELECT code,industry_no,industry_name FROM stocks "
                          "WHERE industry_no IS NOT NULL AND industry_no<>''")])
        for r in conn.execute("SELECT code,json FROM analysis").fetchall():
            try:
                a = json.loads(r["json"])
            except (TypeError, ValueError):
                continue
            s = conn.execute("SELECT industry_no,industry_name FROM stocks WHERE code=?",
                             (r["code"],)).fetchone()
            if s is None:
                continue
            if a.get("industry_no") == s["industry_no"] and a.get("industry") == s["industry_name"]:
                continue
            a["industry_no"], a["industry"] = s["industry_no"], s["industry_name"]
            conn.execute("UPDATE analysis SET json=? WHERE code=?",
                         (json.dumps(a, ensure_ascii=False), r["code"]))
        conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('sectors_ver',?)",
                     (sectors.SECTOR_VER,))
        conn.commit()
        build_db._rebuild_sectors(conn)      # 섹터 점수·장중 시나리오 다시 계산
        _SECTORS_OK = True
    except sqlite3.Error:
        _SECTORS_OK = True              # DB 구조가 다르면 건너뛰고 기존 화면을 유지한다


def _ensure_seeded(conn):
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recommendation_history'"
        ).fetchone()
        cnt = conn.execute("SELECT COUNT(*) FROM recommendation_history").fetchone()[0] if has_tbl else 0
        has_mlp = conn.execute("SELECT 1 FROM meta WHERE k='mlp_model'").fetchone()
        v2_done = _recs_v2_done(conn)
        if has_tbl and cnt > 0 and has_mlp and v2_done:
            _upgrade_model_from_seed(conn)      # 시드가 더 새 모델이면 그것으로
            return
        import _seed_recs
        seed = _seed_recs.load_seed()
        if not has_tbl or cnt == 0:
            conn.execute("""CREATE TABLE IF NOT EXISTS recommendation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rec_date TEXT NOT NULL, code TEXT NOT NULL, name TEXT NOT NULL,
                rec_price REAL, buy_low REAL, buy_high REAL,
                target_price REAL, stop_price REAL, score REAL, mlp_prob REAL,
                target_day INTEGER, target_swing INTEGER, target_long INTEGER,
                hit_day INTEGER DEFAULT 0, hit_swing INTEGER DEFAULT 0,
                hit_long INTEGER DEFAULT 0, hit_stage TEXT, stop_date TEXT,
                resolved_day_date TEXT, resolved_swing_date TEXT,
                resolved_long_date TEXT, days_day INTEGER, days_swing INTEGER,
                days_long INTEGER,
                status TEXT NOT NULL DEFAULT 'pending', resolved_date TEXT,
                hold_days INTEGER, max_ret REAL, min_ret REAL, final_ret REAL,
                vol_ratio REAL, flip_day INTEGER DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'live',
                review_note TEXT, created_at TEXT, updated_at TEXT,
                UNIQUE(rec_date, code))""")
            cols = ["rec_date", "code", "name", "rec_price", "buy_low", "buy_high",
                    "target_price", "stop_price", "score", "mlp_prob", "status",
                    "resolved_date", "hold_days", "max_ret", "min_ret", "final_ret",
                    "vol_ratio", "flip_day", "source", "review_note",
                    "created_at", "updated_at"]
            ph = ",".join("?" for _ in cols)
            sql = f"INSERT OR IGNORE INTO recommendation_history ({','.join(cols)}) VALUES ({ph})"
            for r in (seed.get("recs") or []):
                conn.execute(sql, [r.get(c) for c in cols])
        if not has_mlp:
            for k, v in (seed.get("metas") or {}).items():
                conn.execute("INSERT OR IGNORE INTO meta (k, v) VALUES (?, ?)", (k, v))
        if has_tbl and not v2_done:
            _migrate_recs_v2(conn, seed)
        conn.commit()
    except Exception:                                       # noqa: BLE001
        pass


_BUNDLE_SYNCED = False


def _parse_iso_ts(val):
    if not val:
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(str(val).replace("Z", "+00:00"))
    except Exception:
        return None


def _sync_bundle_db_if_newer():
    """함께 쓰기 격리 DATA_DIR 환경에서도 번들 analyst.db가 더 최신이면 자동 교체한다."""
    global _BUNDLE_SYNCED
    if _BUNDLE_SYNCED:
        return
    _BUNDLE_SYNCED = True
    bundle_db = os.path.join(HERE, "analyst.db")
    if not os.path.exists(bundle_db):
        return
    if os.path.abspath(bundle_db) == os.path.abspath(DB_PATH):
        return
    try:
        import shutil
        if not os.path.exists(DB_PATH):
            os.makedirs(DATA_DIR, exist_ok=True)
            tmp_dst = DB_PATH + ".bundle.tmp"
            shutil.copy2(bundle_db, tmp_dst)
            os.replace(tmp_dst, DB_PATH)
            return

        def _read_scan_time(path):
            c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2)
            try:
                r = c.execute("SELECT v FROM meta WHERE k='scan_time'").fetchone()
                return _parse_iso_ts(r[0]) if r else None
            finally:
                c.close()

        t_bundle = _read_scan_time(bundle_db)
        t_data = _read_scan_time(DB_PATH)
        if t_bundle and (t_data is None or t_bundle > t_data):
            tmp_dst = DB_PATH + ".bundle.tmp"
            shutil.copy2(bundle_db, tmp_dst)
            os.replace(tmp_dst, DB_PATH)
            return
    except Exception:                                       # noqa: BLE001
        pass


_STAGE_COLS_OK = False


def _ensure_stage_cols(conn):
    """3단계 목표가·달성 컬럼이 없는 DB(예전 번들·함께 쓰기 사본)를 한 번만 맞춘다."""
    global _STAGE_COLS_OK
    if _STAGE_COLS_OK:
        return
    try:
        have = {r["name"] for r in conn.execute(
            "PRAGMA table_info(recommendation_history)").fetchall()}
    except sqlite3.Error:
        _STAGE_COLS_OK = True
        return
    if not have:
        _STAGE_COLS_OK = True
        return
    added = False
    for col in ("target_day INTEGER", "target_swing INTEGER", "target_long INTEGER",
                "hit_day INTEGER DEFAULT 0", "hit_swing INTEGER DEFAULT 0",
                "hit_long INTEGER DEFAULT 0", "hit_stage TEXT", "stop_date TEXT",
                "resolved_day_date TEXT", "resolved_swing_date TEXT",
                "resolved_long_date TEXT",
                "days_day INTEGER", "days_swing INTEGER", "days_long INTEGER"):
        if col.split()[0] in have:
            continue
        try:
            conn.execute("ALTER TABLE recommendation_history ADD COLUMN %s" % col)
            added = True
        except sqlite3.Error:
            pass
    if added:
        conn.commit()
    try:
        build_db.backfill_stage_targets(conn)
    except Exception:                                       # noqa: BLE001
        pass
    _STAGE_COLS_OK = True


def db():
    _sync_bundle_db_if_newer()
    if not os.path.exists(DB_PATH):
        return None
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    _ensure_seeded(conn)
    _ensure_stage_cols(conn)
    _ensure_sectors(conn)
    return conn


def meta(conn, key, default=None):
    row = conn.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
    return row["v"] if row else default


def breadth(conn):
    try:
        r = conn.execute("SELECT SUM(change_pct>0) u, SUM(change_pct<0) d, "
                         "SUM(change_pct=0) f, COUNT(*) n FROM stocks").fetchone()
    except sqlite3.Error:
        return {"up": 0, "down": 0, "flat": 0, "n": 0}
    if not r:
        return {"up": 0, "down": 0, "flat": 0, "n": 0}
    return {"up": r["u"] or 0, "down": r["d"] or 0, "flat": r["f"] or 0, "n": r["n"] or 0}


def best_master(a):
    return max(a["masters"].values(), key=lambda m: m["score"])


def _regime(conn):
    try:
        market = json.loads(meta(conn, "market", "{}") or "{}")
        return market.get("regime")
    except (ValueError, sqlite3.Error):
        return None


def _market_meta():
    """meta의 market(지수 60일 종가 포함) — 라이브 분석의 상대강도 계산용."""
    conn = db()
    if conn is None:
        return {}
    try:
        return json.loads(meta(conn, "market", "{}") or "{}")
    except (ValueError, sqlite3.Error):
        return {}
    finally:
        conn.close()


def _index_closes(market_name):
    idx = {i.get("code"): i for i in (_market_meta().get("indices") or [])}
    code = "KOSPI" if "코스피" in (market_name or "") else "KOSDAQ"
    bars = (idx.get(code) or {}).get("bars") or []
    return [b[1] for b in bars if b and len(b) > 1]


def _analog_for(bars, code):
    """과거 유사 패턴 백테스트(패턴 풀은 build_db가 만들어 둔다)."""
    if not os.path.exists(DB_PATH):
        return None
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        try:
            return build_db.match_patterns(conn, bars, code)
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def all_stock(conn, code):
    """all_stocks 마스터 한 행(관리종목·거래정지 여부). 없으면 None."""
    if conn is None:
        return None
    try:
        return conn.execute(
            "SELECT code,name,market,is_managed,is_suspended,excluded,status "
            "FROM all_stocks WHERE code=?", (code,)).fetchone()
    except sqlite3.Error:
        return None


def mlp_model(conn):
    """meta에 저장된 자가학습 신경망 가중치(없으면 None). numpy는 ml_model 안에서만 쓴다."""
    if conn is None:
        return None
    try:
        return ml_model.load_model(conn)
    except Exception:                                       # noqa: BLE001
        return None


def mlp_summary(conn):
    """/api/load용 신경망 요약 — 학습 표본 수·최근 검증 적중률·Top 4 지표."""
    if conn is None:
        return None
    try:
        raw = ml_model.model_json(conn)
    except Exception:                                       # noqa: BLE001
        return None
    if not raw:
        return None
    try:
        m = json.loads(raw)
    except ValueError:
        return None
    val = m.get("val") or {}
    rec = m.get("rec") or {}
    c = m.get("cnn") or {}
    info = {"n": m.get("n"), "acc": val.get("acc"), "auc": val.get("auc"),
            "top": [x.get("label") for x in (m.get("importance") or [])[:4]],
            "rec": {"n": rec.get("cases"), "w": rec.get("w")} if rec.get("cases") else None,
            "at": m.get("trained_at"), "v": m.get("v"), "hours": m.get("hours")}
    if c:
        info["cnn"] = {"active": bool(c.get("active")),
                      "w": c.get("weight"),
                      "auc": (c.get("val") or {}).get("auc")}
    return info


# --------------------------------------------------- 추천 이력 · 복기 트래커
REC_RECENT = 10            # /api/load에 싣는 최근 추천·채점 건수(64KB 유지)
REC_TAG = {"hit_target": "hit", "hit_stop": "stop", "expired": "exp", "pending": "wait"}
REC_UNIQUE_DAYS = 5        # 유니크 승률 — 같은 종목이 직전 채택일로부터 이 거래일 안에 다시 나온 행 제외


def _rec_short_note(status, days, stage=None, hit_day=0):
    """트래커 목록용 한 줄 요약(긴 복기 코멘트는 /api/recs에서) — 달성 단계까지."""
    d = int(days or 0)
    if stage == "long":
        return "1·2·3차 모두 달성"
    if stage == "swing":
        return ("1·2차 달성 · 3차 대기" if hit_day else "2차 스윙까지 달성") if status != "hit_stop" \
            else "2차 스윙 터치 뒤 손절"
    if stage == "day":
        return "1차 단타 달성 · 2차 미달"
    if status == "hit_stop":
        return "%d거래일 만에 손절가 이탈" % d
    if status == "expired":
        return "%d거래일 만료" % d
    return "오늘 추천 · 채점 대기" if d <= 0 else "진행 중 %d거래일" % d


def _rec_row(r, brief=True):
    status = r["status"] or "pending"
    src = r["source"] or "live"
    row = {"d": (r["rec_date"] or "")[5:], "code": r["code"],
           "nm": r["name"] or r["code"], "st": REC_TAG.get(status, "wait"),
           "rec": r["rec_price"], "tg": r["target_price"], "sl": r["stop_price"],
           "src": ("sim" if src == "sim" else "universe" if src == "universe" else "live")}
    # 3단계 목표가와 달성 단계 — 복기 카드 배지·필터용
    hd, hs, hl = int(r["hit_day"] or 0), int(r["hit_swing"] or 0), int(r["hit_long"] or 0)
    row["td"] = r["target_day"]
    row["tl"] = r["target_long"]
    row["hd"], row["hs"], row["hl"] = hd, hs, hl
    row["stg"] = r["hit_stage"] or ""
    for key, col in (("mx", "max_ret"), ("mn", "min_ret")):
        v = r[col]
        row[key] = round(v, 1) if v is not None else None
    if r["final_ret"] is not None:
        row["ret"] = round(r["final_ret"], 1)
    row["dy"] = r["hold_days"]          # /api/recs 전체 목록에서도 '진행 중 N거래일' 표기
    if brief:
        row["dy"] = r["hold_days"]
        row["buy"] = [r["buy_low"], r["buy_high"]]
        row["note"] = _rec_short_note(status, r["hold_days"], r["hit_stage"], hd)
    else:
        row["res"] = r["resolved_date"]
        row["days"] = r["hold_days"]
        row["score"] = r["score"]
        row["mlp"] = r["mlp_prob"]
        row["buy"] = [r["buy_low"], r["buy_high"]]
        row["note"] = r["review_note"] or ""
    keys = r.keys() if hasattr(r, "keys") else ()
    if "cause_tags" in keys and r["cause_tags"]:
        try:
            row["ct"] = json.loads(r["cause_tags"])
        except Exception:                                   # noqa: BLE001
            row["ct"] = []
    if "cause_summary" in keys and r["cause_summary"]:
        row["cs"] = r["cause_summary"]
    return row


def _stage_pack(st):
    """3단계 달성 요약 — 분모는 '채점이 끝났거나 하루라도 지난' 건수."""
    st = st or {}
    den = int(st.get("den") or 0)
    d, sw, l = int(st.get("day") or 0), int(st.get("swing") or 0), int(st.get("long") or 0)
    pct = (lambda x: int(round(x * 100.0 / den)) if den else None)
    return {"den": den, "day": d, "swing": sw, "long": l,
            "pday": pct(d), "pswing": pct(sw), "plong": pct(l)}


def _rec_pack(cnt, win, loss, stages=None):
    """한 묶음(live/universe/sim)의 건수·적중률·이길 때/질 때 평균 + 3단계 달성."""
    hit, stop, exp, wait = cnt.get("hit", 0), cnt.get("stop", 0), cnt.get("exp", 0), cnt.get("wait", 0)
    graded = hit + stop + exp
    return {"n": hit + stop + exp + wait, "hit": hit, "stop": stop, "exp": exp,
            "wait": wait, "graded": graded,
            "win": (int(round(hit * 100.0 / graded)) if graded else None),
            "aw": (round(win, 1) if win is not None else None),
            "al": (round(loss, 1) if loss is not None else None),
            "stages": _stage_pack(stages)}


def _trading_dates(conn):
    """거래일 달력(오름차순) — 지수 일봉, 없으면 종목 일봉 날짜."""
    for tbl in ("index_bars", "bars"):
        try:
            ds = sorted({str(r[0])[:10] for r in conn.execute(
                "SELECT DISTINCT date FROM %s WHERE date IS NOT NULL" % tbl) if r[0]})
        except sqlite3.Error:
            ds = []
        if ds:
            return ds
    return []


def unique_live_pack(conn, days=REC_UNIQUE_DAYS):
    """source='live'의 5거래일 중복 제외 '유니크' 집계.

    rec_date 오름차순으로 훑어 같은 종목이 직전 채택일로부터 days 거래일 안에
    다시 나온 행은 뺀다(종목마다 먼저 채택한 행만 남긴다). 기존 이력 행은
    지우지 않고 이 집계에서만 제외한다.
    """
    try:
        rows = conn.execute(
            "SELECT rec_date,code,status,rec_price,target_price,stop_price,"
            "hit_day,hit_swing,hit_long,hold_days "
            "FROM recommendation_history WHERE source='live' "
            "ORDER BY rec_date, id").fetchall()
    except sqlite3.Error:
        return None
    if not rows:
        return None
    cal = set(_trading_dates(conn))
    cal.update(str(r["rec_date"])[:10] for r in rows if r["rec_date"])
    pos = {d: i for i, d in enumerate(sorted(cal))}
    last, keep = {}, []
    for r in rows:
        i = pos.get(str(r["rec_date"])[:10])
        if i is None:
            continue
        c = r["code"]
        if c in last and i - last[c] <= days:
            continue
        last[c] = i
        keep.append(r)
    cnt = {"hit": 0, "stop": 0, "exp": 0, "wait": 0}
    stg = {"den": 0, "day": 0, "swing": 0, "long": 0}
    win = [0.0, 0]
    loss = [0.0, 0]
    for r in keep:
        status = r["status"] or "pending"
        cnt[REC_TAG.get(status, "wait")] += 1
        if status != "pending" or (r["hold_days"] or 0) > 0:
            stg["den"] += 1
        stg["day"] += int(r["hit_day"] or 0)
        stg["swing"] += int(r["hit_swing"] or 0)
        stg["long"] += int(r["hit_long"] or 0)
        rp = r["rec_price"] or 0
        if rp > 0 and r["target_price"] and status == "hit_target":
            win[0] += (r["target_price"] * 1.0 / rp - 1) * 100
            win[1] += 1
        if rp > 0 and r["stop_price"] and status == "hit_stop":
            loss[0] += (r["stop_price"] * 1.0 / rp - 1) * 100
            loss[1] += 1
    pack = _rec_pack(cnt, (win[0] / win[1]) if win[1] else None,
                     (loss[0] / loss[1]) if loss[1] else None, stg)
    pack["days"] = days
    pack["dropped"] = len(rows) - len(keep)
    return pack


def rec_stats(conn, recent=REC_RECENT):
    """추천 이력 요약 — 전체/진행중/목표/손절/만료 건수, 승률, 최근 10건.

    /api/load에 실리므로 건수는 숫자만, 최근 목록은 한 줄 요약만 담는다.
    상단 KPI(기존 화면)는 Top Pick(source='live')과 과거 시뮬('sim') 기준을 유지하고,
    전 종목 복기(source='universe')는 src 항목으로 따로 내보내 화면에서 전환해 본다.
    """
    if conn is None:
        return None
    empty = {"n": 0, "hit": 0, "stop": 0, "exp": 0, "wait": 0, "graded": 0,
             "win": None, "live": 0, "sim": 0, "uni": 0, "w": ml_model.REPLAY_WEIGHT,
             "mon": 0, "day": {"date": None, "d": "", "hit": 0, "stop": 0},
             "recent": [], "src": {}}
    try:
        by = conn.execute("SELECT source,status,COUNT(*) FROM recommendation_history "
                          "GROUP BY 1,2").fetchall()
    except sqlite3.Error:
        return None
    if not by:
        return empty
    groups = {}
    for src, status, n in by:
        g = groups.setdefault(src or "live", {"hit": 0, "stop": 0, "exp": 0, "wait": 0})
        g[REC_TAG.get(status or "pending", "wait")] += n
    # 이길 때·질 때 평균은 목표가/손절가를 터치한 가격 기준 수익률(추천 당시 종가 대비)
    lvl = {}
    try:
        for src, aw, al in conn.execute(
                "SELECT source, AVG(CASE WHEN status='hit_target' AND rec_price>0 "
                "THEN (target_price*1.0/rec_price-1)*100 END), "
                "AVG(CASE WHEN status='hit_stop' AND rec_price>0 "
                "THEN (stop_price*1.0/rec_price-1)*100 END) "
                "FROM recommendation_history GROUP BY source").fetchall():
            lvl[src or "live"] = (aw, al)
    except sqlite3.Error:
        pass

    stage_groups = {}
    try:
        for src, den, d, sw, l in conn.execute(
                "SELECT source, SUM(CASE WHEN status<>'pending' OR COALESCE(hold_days,0)>0 "
                "THEN 1 ELSE 0 END), SUM(COALESCE(hit_day,0)), SUM(COALESCE(hit_swing,0)), "
                "SUM(COALESCE(hit_long,0)) FROM recommendation_history GROUP BY source").fetchall():
            stage_groups[src or "live"] = {"den": den or 0, "day": d or 0,
                                           "swing": sw or 0, "long": l or 0}
    except sqlite3.Error:
        stage_groups = {}

    # 전 종목 복기(universe)의 누적 일수·고유 종목 수 — '전 종목 13644'가 상장 종목 수가
    # 아니라 일별 추천 누적 건수임을 화면에서 함께 보여 주기 위한 값
    uni_days = uni_codes = 0
    try:
        row = conn.execute(
            "SELECT COUNT(DISTINCT rec_date), COUNT(DISTINCT code) "
            "FROM recommendation_history WHERE source='universe'").fetchone()
        uni_days, uni_codes = int(row[0] or 0), int(row[1] or 0)
    except sqlite3.Error:
        pass

    # 모니터링(진행중 pending) 고유 종목 수 — 누적 건수 대신 화면 메인 숫자로 쓴다
    mon = {}
    try:
        for src, c in conn.execute(
                "SELECT source, COUNT(DISTINCT code) FROM recommendation_history "
                "WHERE status='pending' GROUP BY source").fetchall():
            mon[src or "live"] = int(c or 0)
    except sqlite3.Error:
        mon = {}

    # 그날(최신 resolved_date) 확정 적중·손절 — 날마다 바뀐다
    day = {}
    try:
        latest = {}
        for src, d in conn.execute(
                "SELECT source, MAX(resolved_date) FROM recommendation_history "
                "WHERE resolved_date IS NOT NULL AND resolved_date<>'' "
                "GROUP BY source").fetchall():
            if d:
                latest[src or "live"] = str(d)[:10]
        for src, d in latest.items():
            r = conn.execute(
                "SELECT SUM(CASE WHEN status='hit_target' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN status='hit_stop' THEN 1 ELSE 0 END) "
                "FROM recommendation_history WHERE source=? AND resolved_date=?",
                (src, d)).fetchone()
            day[src] = {"date": d, "d": d[5:].replace("-", "/"),
                        "hit": int((r[0] if r else 0) or 0),
                        "stop": int((r[1] if r else 0) or 0)}
    except sqlite3.Error:
        day = {}

    def pack(key):
        cnt = groups.get(key) or {}
        aw, al = lvl.get(key) or (None, None)
        out = _rec_pack(cnt, aw, al, stage_groups.get(key))
        out["mon"] = mon.get(key, 0)
        out["day"] = day.get(key) or {"date": None, "d": "", "hit": 0, "stop": 0}
        if key == "live":
            uq = unique_live_pack(conn)
            if uq:
                out["uniq"] = uq
        return out

    pick = [k for k in ("live", "sim") if k in groups]          # 기존 화면(추천·시뮬) 묶음
    merged = {"hit": 0, "stop": 0, "exp": 0, "wait": 0}
    for k in pick:
        for f in merged:
            merged[f] += groups[k].get(f, 0)

    def _wavg(key, f, col):                    # 묶음별 평균을 건수로 가중 평균
        num = den = 0.0
        for k in pick:
            v = (lvl.get(k) or (None, None))[col]
            n = groups[k].get(f, 0)
            if v is not None and n:
                num += v * n
                den += n
        return (num / den) if den else None

    merged_stage = {"den": 0, "day": 0, "swing": 0, "long": 0}
    for k in pick:
        for f in merged_stage:
            merged_stage[f] += (stage_groups.get(k) or {}).get(f, 0)
    top = _rec_pack(merged, _wavg("live", "hit", 0), _wavg("live", "stop", 1),
                    merged_stage)
    # 합산 묶음(live+sim)의 모니터링 고유 종목 수와 최신 기준일 당일 적중·손절
    try:
        row = conn.execute(
            "SELECT COUNT(DISTINCT code) FROM recommendation_history "
            "WHERE status='pending' AND source IN ('live','sim')").fetchone()
        merged_mon = int((row[0] if row else 0) or 0)
    except sqlite3.Error:
        merged_mon = 0
    merged_day = {"date": None, "d": "", "hit": 0, "stop": 0}
    pdays = [day.get(k) for k in pick if day.get(k) and day[k].get("date")]
    if pdays:
        md = max(x["date"] for x in pdays)
        merged_day = {"date": md, "d": md[5:].replace("-", "/"),
                      "hit": sum(x["hit"] for x in pdays if x["date"] == md),
                      "stop": sum(x["stop"] for x in pdays if x["date"] == md)}
    # 채점된 결과를 먼저, 남는 자리는 가장 최근(오늘) 추천으로 채운다 — Top Pick 화면 기준
    try:
        resolve = conn.execute(
            "SELECT rec_date,code,name,status,source,rec_price,buy_low,buy_high,"
            "target_price,stop_price,score,mlp_prob,resolved_date,hold_days,"
            "max_ret,min_ret,final_ret,target_day,target_swing,target_long,"
            "hit_day,hit_swing,hit_long,hit_stage FROM recommendation_history "
            "WHERE source<>'universe' AND status<>'pending' "
            "ORDER BY rec_date DESC, score DESC LIMIT ?", (max(1, recent - 3),)).fetchall()
        pending = conn.execute(
            "SELECT rec_date,code,name,status,source,rec_price,buy_low,buy_high,"
            "target_price,stop_price,score,mlp_prob,resolved_date,hold_days,"
            "max_ret,min_ret,final_ret,target_day,target_swing,target_long,"
            "hit_day,hit_swing,hit_long,hit_stage FROM recommendation_history "
            "WHERE source<>'universe' AND status='pending' "
            "ORDER BY rec_date DESC, score DESC LIMIT ?", (recent,)).fetchall()
    except sqlite3.Error:
        resolve, pending = [], []
    rows_pick = list(resolve) + list(pending)
    uni = pack("universe")
    if uni_days:
        uni["days"] = uni_days
        uni["codes"] = uni_codes
        uni["perday"] = int(round(uni["n"] / float(uni_days)))
    live = pack("live")
    sim = pack("sim")
    return {"n": top["n"], "hit": top["hit"], "stop": top["stop"], "exp": top["exp"],
            "wait": top["wait"], "graded": top["graded"], "win": top["win"],
            "aw": top["aw"], "al": top["al"],
            "stages": top["stages"],
            "mon": merged_mon, "day": merged_day,
            "live": live["n"], "sim": sim["n"], "uni": uni["n"],
            "w": ml_model.REPLAY_WEIGHT,
            "recent": [_rec_row(r) for r in rows_pick[:recent]],
            "src": {"live": live, "sim": sim, "universe": uni}}


def status_fields(managed, suspended, row=None):
    """관리종목·거래정지 표시값. 추천에서는 제외된 종목임을 알리는 경고 배지용."""
    status = (row["status"] if row is not None and row["status"] else "") or ""
    if not status:
        parts = []
        if managed:
            parts.append("관리종목")
        if suspended:
            parts.append("거래정지")
        status = "·".join(parts)
    warn = None
    if managed:
        warn = {"managed": True, "suspended": bool(suspended), "status": status or "관리종목",
                "text": "⚠️ 관리종목 (추천 제외 대상)"}
    elif suspended:
        warn = {"managed": False, "suspended": True, "status": status or "거래정지",
                "text": "⚠️ 거래정지 종목 (추천 제외 대상)"}
    elif status:
        warn = {"managed": False, "suspended": False, "status": status,
                "text": "⚠️ %s 지정 (단기 변동성 주의)" % status}
    return {"managed": bool(managed), "suspended": bool(suspended),
            "status": status, "warn": warn}


def buy_zone(price, lo, hi):
    """현재가가 추천 매수가 구간에 대해 어디 있는지 → (상태, 괴리율%).

    괴리율은 구간 위·안이면 상단(buy_high) 대비, 구간 아래면 하단(buy_low) 대비 %다.

    in_zone: buy_low ~ buy_high 안 · near: 하단 -1.5% ~ 상단 +2% 안 · 그 밖은 None
    """
    if not price or not lo or not hi or hi <= 0 or lo <= 0:
        return None, None
    price, lo, hi = float(price), float(lo), float(hi)
    if lo <= price <= hi:                                   # 구간 안 — 상단 대비 깊이
        return "in_zone", round((price - hi) / hi * 100.0, 2)
    if price > hi:                                          # 구간 위 — 상단 대비 괴리율
        if price <= hi * BUY_NEAR_HI:
            return "near", round((price - hi) / hi * 100.0, 2)
        return None, None
    if price >= lo * BUY_NEAR_LO:                           # 구간 아래 — 하단 대비 괴리율
        return "near", round((price - lo) / lo * 100.0, 2)
    return None, None


def zone_label(zone, dist):
    """카드 배지 문구 — ✅ 매수가 도달 / 매수가 +0.8% 근접 / 매수가 하단 -0.5%"""
    if zone == "in_zone":
        return "✅ 매수가 도달"
    d = float(dist or 0)
    if d >= 0:
        return "매수가 +%.1f%% 근접" % d
    return "매수가 하단 %.1f%%" % d


def buy_quality(score, rr, flow):
    """'제일 괜찮은 종목' 순위 — 종합점수 60% + 손익비 25% + 수급 15%(각 100점 환산)."""
    rr_s = 0.0 if rr is None else max(0.0, min(100.0, float(rr) / BUY_RR_FULL * 100.0))
    flow_s = 55.0 if flow is None else max(0.0, min(100.0, float(flow)))
    return (float(score or 0) * 0.6) + (rr_s * 0.25) + (flow_s * 0.15)


def blocked_codes(conn):
    """관리종목·거래정지·투자경고 — 매수가 도달 목록에서 빼는 종목."""
    try:
        return {r["code"] for r in conn.execute(
            "SELECT code FROM all_stocks WHERE COALESCE(excluded,0)<>0 "
            "OR COALESCE(is_managed,0)<>0 OR COALESCE(is_suspended,0)<>0")}
    except sqlite3.Error:
        return set()


def _simple_card(code, name, market, price, chg, score, lo, hi, target, stop, rr, exp):
    """analysis에 없는(진행 중 추천만 있는) 종목의 카드 — 화면에 쓰는 필드만."""
    return {"code": code, "name": name, "market": market or "", "ind": "",
            "price": price, "chg": chg, "score": score,
            "buy_lo": lo, "buy_hi": hi, "target": target, "exp": exp,
            "stop": stop, "rr": rr,
            "stance": analyst.grade_of(score),
            "summary": "",
            "mtf_score": None, "mtf_badge": "", "su": [], "an": None, "mlp_p": None}


def _day_liq_score(value, us):
    """하루 평균 거래대금(원·달러)으로 본 단타 유동성 점수 — 로그 스케일 0~100."""
    if value <= 0:
        return 0.0
    lo, hi = (1e7, 1e9) if us else (1e9, 3e11)
    s = (math.log10(value) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * 100.0
    return max(0.0, min(100.0, s))


def _day_atr_score(p):
    """당일 단타에 알맞은 변동성(ATR%) 점수 — 2~3.5%가 가장 좋고 너무 낮거나 높으면 깎는다."""
    if p <= 1.0:
        return 20.0
    if p < 2.0:
        return 20.0 + (p - 1.0) * 40.0
    if p <= 3.5:
        return 60.0 + (p - 2.0) * (40.0 / 1.5)
    if p <= 5.0:
        return 100.0 - (p - 3.5) * (20.0 / 1.5)
    if p <= 7.0:
        return 80.0 - (p - 5.0) * 15.0
    return max(15.0, 50.0 - (p - 7.0) * 10.0)


def day_trade_ready(conn, items, n=DAY_TRADE_N):
    """⚡ 당일 단타 TOP n — 유동성·변동성·타점·수급을 종합한 당일 단타 적합도 순.

    거래대금/거래량 유동성(30) + ATR 적정 변동성(28) + 돌파·상승직전 타점(24)
    + 단기 수급(18)을 합산한다. 관리·거래정지·투자경고 종목은 뺀다.
    /api/load 64KB를 지키려고 경량 필드만 돌려준다(카드는 호출부에서 재사용).
    """
    blocked = blocked_codes(conn)
    cand = []
    for _, a in items:
        code = a.get("code")
        if not code or code in blocked:
            continue
        sig = a.get("signals") or {}
        chart = a.get("chart") or {}
        flow = a.get("flow") or {}
        scores = a.get("scores") or {}
        setup = (a.get("setups") or {}).get("scores") or {}
        try:
            price = float(a.get("price") or 0)
            avg_vol = float(flow.get("avg_volume20") or 0)
            atrp = float((sig.get("atr") or {}).get("pct") or 0)
        except (TypeError, ValueError):
            continue
        if price <= 0 or atrp <= 0:
            continue
        liq = _day_liq_score(price * avg_vol, analyst.is_us_market(a.get("market")))
        if liq < 30:                        # 거래대금이 너무 얇으면 단타 대상에서 뺀다
            continue
        atr_s = _day_atr_score(atrp)
        if atr_s < 25:                      # 변동성이 너무 작아 당일 +2% 목표가 안 나오는 종목
            continue
        mom = max(float(setup.get("breakout") or 0), float(setup.get("pre_rally") or 0))
        flow_s = float(scores.get("flow") or flow.get("score") or 50)
        q = liq * 0.30 + atr_s * 0.28 + mom * 0.24 + flow_s * 0.18
        dt = analyst.compute_day_target(a)
        if not dt or (dt.get("rr") or 0) < 1.0:   # 목표가 손절폭보다 작은 자리는 단타에서 뺀다
            continue
        rrb = min(float(dt["rr"]), 2.5) / 2.5 * 100.0
        cand.append((q * 0.8 + rrb * 0.2, dt, a))
    cand.sort(key=lambda t: -t[0])

    out = []
    for q, dt, a in cand:
        out.append({"code": a["code"],
                    "dt_target": dt["price"], "dt_pct": dt["pct"],
                    "dt_stop": dt["stop"], "dt_stop_pct": dt["stop_pct"],
                    "dt_rr": dt.get("rr"),
                    "dt_tag": dt.get("tag") or dt.get("basis_brief") or "",
                    "dt_basis": dt.get("basis_brief") or "",
                    "q": round(q, 1)})
        if len(out) >= n:
            break
    return out


def buy_ready(conn, items, n=BUY_READY_N):
    """추천 매수가에 도달(없으면 근접)한 종목 TOP n — 점수·손익비·수급 종합 순.

    매수가 구간은 진행 중인 추천(recommendation_history.pending)을 먼저 쓰고,
    없으면 analysis 시나리오의 매수 구간(buy_lo~buy_hi)을 쓴다.
    관리종목·거래정지·투자경고 종목은 뺀다.
    """
    by_code = {a["code"]: a for _, a in items}
    px = {}
    try:
        for r in conn.execute("SELECT code,price,change_pct,market FROM all_stocks"):
            px[r["code"]] = r
    except sqlite3.Error:
        px = {}
    blocked = blocked_codes(conn)

    cand = {}
    # 1순위 재료: 진행 중인 추천 — 추천 당시 제시한 매수가 구간
    try:
        pend = conn.execute(
            "SELECT code,name,rec_price,buy_low,buy_high,target_price,stop_price,score "
            "FROM recommendation_history WHERE status='pending' "
            "ORDER BY rec_date DESC, score DESC").fetchall()
    except sqlite3.Error:
        pend = []
    for r in pend:
        code = r["code"]
        if code in cand or code in blocked or not r["buy_low"] or not r["buy_high"]:
            continue
        a = by_code.get(code)
        row = px.get(code)
        price = (a or {}).get("price") or (row["price"] if row is not None else None)
        if not price:
            continue
        chg = (a or {}).get("change_pct")
        if chg is None and row is not None:
            chg = row["change_pct"]
        # 손익비·기대수익은 시나리오와 같은 기준(매수 구간 중간값 진입)으로 계산한다
        lo, hi = float(r["buy_low"]), float(r["buy_high"])
        entry = (lo + hi) / 2.0
        tgt, stp = r["target_price"], r["stop_price"]
        cand[code] = {
            "code": code, "name": r["name"] or code,
            "price": price, "chg": chg, "score": r["score"],
            "lo": r["buy_low"], "hi": r["buy_high"],
            "target": tgt, "stop": stp,
            "rr": (round((float(tgt) - entry) / (entry - float(stp)), 2)
                   if (tgt and stp and entry > float(stp)) else None),
            "exp": round((float(tgt) / entry - 1) * 100.0, 1) if tgt else None,
            "flow": ((a or {}).get("scores") or {}).get("flow"), "src": "rec"}

    # 2순위 재료: 분석된 종목의 시나리오 매수 구간
    for _, a in items:
        code = a["code"]
        if code in cand or code in blocked:
            continue
        sc = a.get("scenario") or {}
        cand[code] = {
            "code": code, "name": a["name"],
            "price": a["price"], "chg": a.get("change_pct"), "score": a["score"],
            "lo": sc.get("buy_lo"), "hi": sc.get("buy_hi"),
            "target": sc.get("target1"), "stop": sc.get("stop"),
            "rr": sc.get("rr"), "flow": (a.get("scores") or {}).get("flow"), "src": "sc"}

    picked = []
    for c in cand.values():
        zone, dist = buy_zone(c["price"], c["lo"], c["hi"])
        if not zone:
            continue
        c.setdefault("exp", None)
        c["zone"], c["dist"] = zone, dist
        c["q"] = buy_quality(c["score"], c["rr"], c["flow"])
        picked.append(c)
    # 정확 도달 우선 → 종합 점수 → 매수가에 가까운 순
    picked.sort(key=lambda c: (0 if c["zone"] == "in_zone" else 1,
                               -c["q"], abs(c["dist"] or 0)))

    out = []
    for c in picked[:n]:
        a = by_code.get(c["code"])
        card = (analyst.pick_fields(a) if a else _simple_card(
            c["code"], c["name"],
            px[c["code"]]["market"] if c["code"] in px else "",
            c["price"], c["chg"], c["score"], c["lo"], c["hi"],
            c["target"], c["stop"], c["rr"], c["exp"]))
        if c["src"] == "rec":
            # 배지가 가리키는 '추천 매수가'와 카드에 적히는 매수 구간을 일치시킨다
            card = dict(card)
            card.update({"buy_lo": c["lo"], "buy_hi": c["hi"],
                         "target": c["target"], "stop": c["stop"],
                         "rr": c["rr"], "exp": c["exp"]})
        out.append({"code": c["code"], "zone": c["zone"], "dist": c["dist"],
                    "label": zone_label(c["zone"], c["dist"]),
                    "q": round(c["q"], 1), "flow": c["flow"], "src": c["src"],
                    "card": card})
    return out


# ---------------------------------------------------- 서버 자체 백그라운드 자동 갱신
# 피클 스케줄이 없어도 서버가 스스로 DB를 최신 시세로 다시 만든다.
#
#  · /api/load는 절대 기다리지 않는다 — 조건이 맞으면 데몬 스레드만 띄우고 지금 DB로
#    곧바로 응답한다. 갱신이 끝나면 다음 /api/load부터 새 DB를 읽는다.
#  · build_db.py는 DATA_DIR/.auto_refresh/build/ 로 복사한 DB 사본에만 쓰고, 성공했을
#    때만 os.replace()로 통째 교체한다. 그래서 라이브 조회(/api/stock/...)가
#    'database is locked'로 부딪히지 않는다.
#  · 중복·과다 실행은 threading.Lock + 파일 잠금(flock) + 상태 파일로 막는다.
#    (미니앱 백엔드는 요청마다 새 프로세스라 메모리 상태가 사라지므로 상태 파일이 필요하다)
AUTO_REFRESH = os.environ.get("AUTO_REFRESH", "1").strip().lower() not in ("0", "off", "false", "no")
# 시장별 갱신 시간대(요일: 월=0, 분 단위) — 이 시간에는 '장중 갱신'
AUTO_REFRESH_MARKET = "KR"
AUTO_REFRESH_WINDOWS = (((0, 1, 2, 3, 4), 8 * 60, 20 * 60 + 30),)
REFRESH_STALE_MIN = 30       # 마지막 성공 스캔 뒤 이만큼(30분) 지나야 다시 갱신 — 장중 30분 스캔 주기와 맞춤
REFRESH_RETRY_MIN = 15       # 마지막 시도 뒤 이만큼 지나야 다시 시도
REFRESH_QUIET_H = 6          # 새 기준일이 없던 성공 뒤 쉬는 시간(주말 폭주 방지)
REFRESH_MAX_DAY = 10         # 하루 자동 갱신 상한
REFRESH_TIMEOUT = int(os.environ.get("AUTO_REFRESH_TIMEOUT") or 3600)
REFRESH_LIMIT = int(os.environ.get("AUTO_REFRESH_LIMIT") or 0)   # 검증용(0=전체 수집)
KST = datetime.timezone(datetime.timedelta(hours=9))
_REFRESH_LOCK = threading.Lock()
_REFRESH_RUNNING = {"on": False}
_REFRESH_MODE = {"mode": "full"}   # model=구버전 모델 재학습(--rebuild-only) / full=장 마감 수집


def _refresh_stamp_text(dt):
    return dt.astimezone(KST).isoformat(timespec="seconds") if dt else None


def _refresh_stamp(value):
    """meta·상태 파일의 시각 값 → KST datetime(모르면 None)."""
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d{9,11}", text):                   # epoch 초
        try:
            return datetime.datetime.fromtimestamp(int(text), KST)
        except (OverflowError, OSError, ValueError):
            return None
    dt = None
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.datetime.strptime(text[:19], fmt)
                break
            except ValueError:
                continue
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=KST)


def _refresh_dir():
    return os.path.join(DATA_DIR, ".auto_refresh")


def _refresh_state():
    try:
        with open(os.path.join(_refresh_dir(), "state.json"), encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_refresh_state(state):
    """상태 파일 저장 — 실패해도 조용히 넘어간다(/api/load를 막지 않는다)."""
    try:
        os.makedirs(_refresh_dir(), exist_ok=True)
        path = os.path.join(_refresh_dir(), "state.json")
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(state, fp, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def _last_scan_time(conn):
    """마지막 성공 스캔 시각 — meta의 scanned_ts → scanned_at/scan_date → built_at 순."""
    for key in ("scanned_ts", "scanned_at", "scan_date", "built_at"):
        try:
            row = conn.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        except sqlite3.Error:
            return None
        if not row:
            continue
        dt = _refresh_stamp(row[0])
        if dt:
            return dt
    return None


def _scan_trade_date(conn):
    try:
        row = conn.execute("SELECT v FROM meta WHERE k='trade_date'").fetchone()
    except sqlite3.Error:
        return None
    return str(row[0]) if row and row[0] else None


def _prev_weekday(day):
    """직전 평일(월~금) — 오늘이 무슨 요일이든 '이미 마감된 마지막 거래일'."""
    day -= datetime.timedelta(days=1)
    while day.weekday() >= 5:
        day -= datetime.timedelta(days=1)
    return day


def _in_refresh_window(now):
    minute = now.hour * 60 + now.minute
    return any(now.weekday() in days and start <= minute < end
               for days, start, end in AUTO_REFRESH_WINDOWS)


def _refresh_alive(state):
    """갱신이 아직 돌고 있는가 — 상태 표시가 8분 안이면 진행 중으로 본다.

    컨테이너가 다시 뜨면 자식만 사라지고 상태 파일에는 running이 남는다. 게다가 PID는
    좁은 컨테이너에서 재사용되어 '살아 있다'로 잘못 읽히기 쉬우므로, PID 대신 마지막 시도
    시각으로 판단한다. 진짜로 오래 걸리는 빌드는 build.lock 파일 잠금이 중복 실행을 막는다.
    """
    try:
        last_try = _refresh_stamp(state.get("last_try"))
    except Exception:                                       # noqa: BLE001
        last_try = None
    if not last_try:
        return False
    return datetime.datetime.now(KST) - last_try < datetime.timedelta(minutes=8)


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError, OverflowError):
        return False


def _auto_refresh_due(conn, now, state):
    """지금 갱신해도 되는가 — 가벼운 확인만 한다(네트워크·빌드 없음)."""
    last_try = _refresh_stamp(state.get("last_try"))
    if state.get("running") and _refresh_alive(state):
        # 재시작 뒤 pid가 재사용되면 끝난 빌드가 '실행 중'으로 남아 갱신을 영구히 막는다.
        # 20분 넘게 끝나지 않은 실행은 죽은 것으로 보고 다시 시도한다.
        stuck = last_try and now - last_try > datetime.timedelta(minutes=20)
        if not stuck:
            return "running"
    if _model_outdated(conn):
        return "model"            # 4구간 예측 등 새 모델 코드로 올라왔는데 DB 모델이 구버전
    # 0) DB가 직전 거래일보다 오래되었으면 GitHub 배포본 즉시 동기화
    try:
        trade_cur = _scan_trade_date(conn)
        prev_w = _prev_weekday(now.date()).isoformat()
        if not trade_cur or str(trade_cur)[:10] < prev_w or (now.hour >= 9 and str(trade_cur)[:10] < now.date().isoformat()):
            import urllib.request
            gh_url = "https://raw.githubusercontent.com/rmflatkwjs595-cmd/-/main/analyst.db"
            req = urllib.request.Request(gh_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                if resp.status == 200:
                    raw_data = resp.read()
                    if len(raw_data) > 10_000_000:
                        tmp_sync = DB_PATH + ".sync.tmp"
                        with open(tmp_sync, "wb") as f_sync:
                            f_sync.write(raw_data)
                        if _built_db_ok(tmp_sync):
                            os.replace(tmp_sync, DB_PATH)
                            return "fresh"
                        else:
                            try: os.remove(tmp_sync)
                            except OSError: pass
    except Exception:
        pass

    last_scan = _last_scan_time(conn)
    if last_scan and now - last_scan < datetime.timedelta(minutes=REFRESH_STALE_MIN):
        return "fresh"
    if last_try and now - last_try < datetime.timedelta(minutes=REFRESH_RETRY_MIN):
        return "retry_wait"
    quiet = _refresh_stamp(state.get("quiet_until"))
    if quiet and now < quiet:
        return "quiet"
    if state.get("day") == now.date().isoformat() and \
            int(state.get("count") or 0) >= REFRESH_MAX_DAY:
        return "daily_cap"
    if _in_refresh_window(now):
        return "window"
    trade = _scan_trade_date(conn)
    try:
        trade_day = datetime.date.fromisoformat(str(trade)[:10])
    except (TypeError, ValueError):
        return "stale" if not trade else "idle"
    return "stale" if trade_day < _prev_weekday(now.date()) else "idle"


def _model_outdated(conn):
    """DB에 저장된 MLP가 지금 코드의 모델 버전보다 낮은가(구조 변경 시 자동 재학습)."""
    try:
        row = conn.execute("SELECT v FROM meta WHERE k='mlp_model'").fetchone()
        if not row or not row[0]:
            return False
        return int(json.loads(row[0]).get("v") or 0) < int(ml_model.VERSION)
    except Exception:                                       # noqa: BLE001
        return False


def _maybe_trigger_auto_refresh():
    """`/api/load`에서 부른다 — 조건이 맞을 때만 백그라운드 스레드를 띄우고 즉시 돌아온다."""
    if not AUTO_REFRESH or not os.path.exists(DB_PATH):
        return None
    try:
        if _REFRESH_RUNNING["on"]:
            return None
        now = datetime.datetime.now(KST)
        conn = sqlite3.connect(DB_PATH, timeout=3)
        try:
            reason = _auto_refresh_due(conn, now, _refresh_state())
        finally:
            conn.close()
        if reason not in ("window", "stale", "model"):
            return None
        with _REFRESH_LOCK:                     # 같은 순간의 여러 요청도 시도 기록은 한 번만
            if _REFRESH_RUNNING["on"]:
                return None
            state = _refresh_state()
            last_try = _refresh_stamp(state.get("last_try"))
            if last_try and now - last_try < datetime.timedelta(minutes=REFRESH_RETRY_MIN):
                return None
            today = now.date().isoformat()
            state["count"] = (int(state.get("count") or 0) + 1) if state.get("day") == today else 1
            state["day"] = today
            state["last_try"] = _refresh_stamp_text(now)
            state["reason"] = reason
            state["running"] = True
            state.pop("child_pid", None)
            if not _save_refresh_state(state):
                return None      # 시도 기록을 남길 수 없는 환경(읽기 전용 DATA_DIR)이면 돌리지 않는다
            _REFRESH_RUNNING["on"] = True
        _REFRESH_MODE["mode"] = "model" if reason == "model" else "full"
        threading.Thread(target=_auto_refresh_worker, args=(reason, now), daemon=True).start()
        return reason
    except Exception:                                    # noqa: BLE001
        return None


def _db_trade_date(path):
    try:
        conn = sqlite3.connect(path, timeout=10)
        try:
            row = conn.execute("SELECT v FROM meta WHERE k='trade_date'").fetchone()
            return str(row[0]) if row and row[0] else None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def _built_db_ok(path):
    """새로 만든 DB가 쓸 만한지 — 무손상이고 분석 종목이 충분한가."""
    try:
        conn = sqlite3.connect(path, timeout=10)
        try:
            check = conn.execute("PRAGMA quick_check").fetchone()
            if not check or str(check[0]).lower() != "ok":
                return False
            n_new = conn.execute("SELECT COUNT(*) FROM analysis").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    try:
        conn = sqlite3.connect(DB_PATH, timeout=10)
        try:
            n_old = conn.execute("SELECT COUNT(*) FROM analysis").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        n_old = 0
    return n_new >= 20 and n_new >= int(n_old * 0.6)


def _take_refresh_lock():
    """프로세스 사이의 갱신 잠금 — 잡으면 파일 객체, 이미 잡혀 있으면 None."""
    try:
        os.makedirs(_refresh_dir(), exist_ok=True)
        fp = open(os.path.join(_refresh_dir(), "build.lock"), "a+")
    except OSError:
        return None
    try:
        import fcntl
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass                                         # fcntl이 없는 환경은 스레드 잠금만으로
    except OSError:
        fp.close()
        return None
    return fp


def _auto_refresh_worker(reason, started):
    """임시 폴더에서 build_db.py를 돌리고, 성공했을 때만 DB를 통째로 바꾼다."""
    build_dir = os.path.join(_refresh_dir(), "build")
    trade_old = _db_trade_date(DB_PATH)
    ok, error, trade_new = False, None, None
    # 다른 프로세스가 이미 갱신 중이면 임시 폴더도 상태 파일도 건드리지 않는다
    lock_fp = _take_refresh_lock()
    if lock_fp is None:
        # 다른 프로세스가 잡고 있으면 이번 시도는 비운다 — running 표시를 남기면
        # 다음 판단이 '진행 중'으로 오해하고 갱신을 미룬다.
        state = _refresh_state()
        state["running"] = False
        state.pop("child_pid", None)
        state["last_end"] = _refresh_stamp_text(datetime.datetime.now(KST))
        state["last_error"] = "이미 다른 갱신이 진행 중(build.lock)"
        _save_refresh_state(state)
        return
    try:
        # 0) GitHub 저장소에 배포된 최신 analyst.db가 있으면 먼저 동기화 다운로드 시도
        try:
            import urllib.request
            gh_url = "https://raw.githubusercontent.com/rmflatkwjs595-cmd/-/main/analyst.db"
            req = urllib.request.Request(gh_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    raw_data = resp.read()
                    if len(raw_data) > 10_000_000:
                        tmp_gh = DB_PATH + ".gh.tmp"
                        with open(tmp_gh, "wb") as f_gh:
                            f_gh.write(raw_data)
                        if _built_db_ok(tmp_gh):
                            os.replace(tmp_gh, DB_PATH)
                            finish = datetime.datetime.now(KST)
                            conn = sqlite3.connect(DB_PATH, timeout=30)
                            try:
                                conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('scanned_ts',?)",
                                             (str(int(finish.timestamp())),))
                                conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('scanned_at',?)",
                                             (_refresh_stamp_text(finish),))
                                conn.commit()
                            finally:
                                conn.close()
                            trade_new = _db_trade_date(DB_PATH)
                            ok = True
                            return
                        else:
                            try: os.remove(tmp_gh)
                            except OSError: pass
        except Exception:
            pass

        # 1) 지금 DB를 임시 폴더로 복사(추천 이력·MLP 가중치·패턴 풀을 그대로 이어 간다)
        shutil.rmtree(build_dir, ignore_errors=True)
        os.makedirs(build_dir, exist_ok=True)
        build_path = os.path.join(build_dir, "analyst.db")
        src = sqlite3.connect(DB_PATH, timeout=30)
        try:
            dst = sqlite3.connect(build_path)
            try:
                src.backup(dst)
            finally:
                dst.close()
        finally:
            src.close()
        # 2) build_db.py를 subprocess로 실행 — 작업 폴더(DATA_DIR)는 임시 폴더
        cmd = [sys.executable, os.path.join(HERE, "build_db.py")]
        if _REFRESH_MODE.get("mode") == "model":
            cmd += ["--rebuild-only"]        # 네트워크 없이 새 모델 재학습 + 전체 재분석
        elif REFRESH_LIMIT:
            cmd += ["--limit", str(REFRESH_LIMIT)]
        env = dict(os.environ, DATA_DIR=build_dir, PYTHONUNBUFFERED="1")
        log_path = os.path.join(_refresh_dir(), "build.log")
        with open(log_path, "w", encoding="utf-8") as log:
            log.write("[auto refresh %s] reason=%s market=%s\n"
                      % (_refresh_stamp_text(started), reason, AUTO_REFRESH_MARKET))
            log.flush()
            proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log,
                                    stderr=subprocess.STDOUT)
            state = _refresh_state()
            state["child_pid"] = proc.pid
            _save_refresh_state(state)
            try:
                code = proc.wait(timeout=REFRESH_TIMEOUT)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RuntimeError("build_db.py가 %d초 안에 끝나지 않아 중단" % REFRESH_TIMEOUT)
        if code != 0:
            raise RuntimeError("build_db.py 종료 코드 %s" % code)
        # 3) 사본 검증 → 4) WAL 잔여 정리 → 5) 원자 교체
        if not _built_db_ok(build_path):
            raise RuntimeError("새로 만든 DB 검증 실패(분석 종목 부족·손상)")
        trade_new = _db_trade_date(build_path)
        if os.path.exists(build_path + "-wal"):
            try:
                conn = sqlite3.connect(build_path)
                try:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                finally:
                    conn.close()
            except sqlite3.Error:
                pass
        for suffix in ("-wal", "-shm"):
            try:
                os.remove(build_path + suffix)
            except OSError:
                pass
        os.replace(build_path, DB_PATH)
        ok = True
        # 6) 새 DB에 마지막 성공 스캔 시각을 남긴다(다음 판단의 기준)
        finish = datetime.datetime.now(KST)
        try:
            conn = sqlite3.connect(DB_PATH, timeout=30)
            try:
                conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('scanned_ts',?)",
                             (str(int(finish.timestamp())),))
                conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('scanned_at',?)",
                             (_refresh_stamp_text(finish),))
                conn.commit()
            finally:
                conn.close()
            trade_new = _db_trade_date(DB_PATH) or trade_new
        except sqlite3.Error:
            pass
    except Exception as exc:                             # noqa: BLE001
        error = "%s: %s" % (type(exc).__name__, exc)
    finally:
        try:
            shutil.rmtree(build_dir, ignore_errors=True)
        except OSError:
            pass
        finish = datetime.datetime.now(KST)
        state = _refresh_state()
        state["running"] = False
        state.pop("child_pid", None)
        state["last_end"] = _refresh_stamp_text(finish)
        state["last_reason"] = reason
        if ok:
            state["last_ok"] = _refresh_stamp_text(finish)
            state["last_error"] = None
            state["ok_count"] = int(state.get("ok_count") or 0) + 1
            if reason != "model" and trade_old and trade_new \
                    and str(trade_new) <= str(trade_old) \
                    and not _in_refresh_window(finish):
                state["quiet_until"] = _refresh_stamp_text(
                    finish + datetime.timedelta(hours=REFRESH_QUIET_H))
        else:
            state["last_error"] = error or "중단"
            state["quiet_until"] = _refresh_stamp_text(
                finish + datetime.timedelta(minutes=REFRESH_RETRY_MIN * 2))
        _save_refresh_state(state)
        with _REFRESH_LOCK:
            _REFRESH_RUNNING["on"] = False
        if lock_fp is not None:
            try:
                lock_fp.close()
            except OSError:
                pass


# --------------------------------------------------------------------- load
@app.get("/api/sync")
def api_sync():
    """GitHub에 올라간 최신 DB 강제 동기화."""
    try:
        import urllib.request, time, json as _json
        gh_url = f"https://raw.githubusercontent.com/rmflatkwjs595-cmd/-/main/analyst.db?t={int(time.time())}"
        try:
            ref_req = urllib.request.Request(
                "https://api.github.com/repos/rmflatkwjs595-cmd/-/commits/main",
                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/vnd.github.v3+json"},
            )
            with urllib.request.urlopen(ref_req, timeout=8) as r_ref:
                if r_ref.status == 200:
                    sha = _json.loads(r_ref.read().decode("utf-8")).get("sha")
                    if sha:
                        gh_url = f"https://raw.githubusercontent.com/rmflatkwjs595-cmd/-/{sha}/analyst.db"
        except Exception:
            pass
        req = urllib.request.Request(gh_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status == 200:
                raw_data = resp.read()
                if len(raw_data) > 10_000_000:
                    tmp_p = DB_PATH + ".sync.tmp"
                    with open(tmp_p, "wb") as f_s:
                        f_s.write(raw_data)
                    if _built_db_ok(tmp_p):
                        os.replace(tmp_p, DB_PATH)
                        finish = datetime.datetime.now(KST)
                        conn = sqlite3.connect(DB_PATH, timeout=30)
                        try:
                            conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('scanned_ts',?)",
                                         (str(int(finish.timestamp())),))
                            conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('scanned_at',?)",
                                         (_refresh_stamp_text(finish),))
                            conn.commit()
                        finally:
                            conn.close()
                        state = _refresh_state()
                        state["running"] = False
                        state["last_ok"] = _refresh_stamp_text(finish)
                        _save_refresh_state(state)
                        return jsonify({"ok": True, "trade_date": _db_trade_date(DB_PATH), "size": len(raw_data)})
                    else:
                        try: os.remove(tmp_p)
                        except OSError: pass
                        return jsonify({"ok": False, "error": "db verification failed"}), 500
        return jsonify({"ok": False, "error": "download status not 200"}), 502
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.get("/api/load")
def load():
    _maybe_trigger_auto_refresh()          # 조건이 맞을 때만 스레드로 — 응답은 기다리지 않는다
    conn = db()
    if conn is None:
        return jsonify(error="db_missing",
                       message="분석 DB가 없습니다. build_db.py를 실행해 주세요."), 503
    try:
        market = json.loads(meta(conn, "market", "{}") or "{}")
        glob = json.loads(meta(conn, "global", "{}") or "{}")
        sect = json.loads(meta(conn, "sectors", "{}") or "{}")
        intra = json.loads(meta(conn, "intraday", "{}") or "{}")
        trade_date = meta(conn, "trade_date", "-")
        rows = conn.execute("SELECT score,json FROM analysis ORDER BY score DESC").fetchall()

        items = []
        for r in rows:
            try:
                items.append((r["score"], json.loads(r["json"])))
            except ValueError:
                continue

        top_items = items[:TOP_N]
        wave_items = sorted(
            [t for t in items if t[1]["wave"]["phase"] in ("w3", "w2", "w5", "w4")],
            key=lambda t: (-t[1]["wave"]["score"], -t[0]))[:TOP_N]
        master_items = sorted(
            [t for t in items if best_master(t[1])["score"] >= 60],
            key=lambda t: (-best_master(t[1])["score"], -t[0]))[:TOP_N]
        flow_items = sorted(
            [t for t in items if t[1]["scores"]["flow"] >= 62
             and t[1]["scores"]["news"] >= 55],
            key=lambda t: -(t[1]["scores"]["flow"] * 0.6 + t[1]["scores"]["news"] * 0.4))[:TOP_N]

        # 4대 타점(바닥 반등·상승 직전·돌파 매매·눌림목) 별 추천
        setup_lists = {}
        for key in SETUP_KEYS:
            ranked = sorted(
                [t for t in items
                 if ((t[1].get("setups") or {}).get("scores") or {}).get(key, 0) >= 45],
                key=lambda t: -(((t[1]["setups"]["scores"] or {}).get(key, 0))))[:SETUP_N]
            setup_lists[key] = ranked

        cards, lists = {}, {}
        for name, group in (("top", top_items), ("wave", wave_items),
                            ("masters", master_items), ("flow", flow_items)):
            lists[name] = []
            for score, a in group:
                code = a["code"]
                if code not in cards:
                    cards[code] = analyst.pick_fields(a)
                lists[name].append(code)

        # 섹터 필터용: 통합 섹터별 종목 코드
        sector_map = {}
        try:
            for r in conn.execute("SELECT code,name,industry_no,industry_name FROM stocks "
                                  "WHERE industry_no IS NOT NULL AND industry_no<>''"):
                sec_no, _nm = sectors.resolve(r["industry_no"], r["code"],
                                              r["industry_name"] or "", r["name"] or "")
                if sec_no:
                    sector_map.setdefault(sec_no, []).append(r["code"])
        except sqlite3.Error:
            sector_map = {}

        # 섹터 대장주·약세 섹터 대장주도 카드가 있어야 필터 목록에서 바로 열린다
        extra = set()
        for s in (sect.get("strong") or []) + (sect.get("weak") or []):
            for l in s.get("leaders") or []:
                extra.add(l["code"])
        by_code = {a["code"]: a for _, a in items}
        for code in extra:
            if code not in cards and code in by_code:
                cards[code] = analyst.pick_fields(by_code[code])

        # 타점 목록은 카드가 있는 종목만 남긴다(새 카드는 몇 개만 — 64KB 유지)
        setup_out = {key: [] for key in SETUP_KEYS}
        budget = [8]
        max_len = max([len(v) for v in setup_lists.values()] or [0])
        for slot in range(max_len):
            for key in SETUP_KEYS:            # 타점별로 번갈아 카드를 채운다
                ranked = setup_lists.get(key) or []
                if slot >= len(ranked):
                    continue
                a = ranked[slot][1]
                code = a["code"]
                if code not in cards:
                    if budget[0] <= 0:
                        continue
                    cards[code] = analyst.pick_fields(a)
                    budget[0] -= 1
                setup_out[key].append(code)
        setup_lists = setup_out

        # 🎯 추천 매수가에 도달한(·근접한) 종목 TOP 10 — 카드도 함께 실어 준다
        try:
            buy = buy_ready(conn, items)
        except (sqlite3.Error, ValueError):
            buy = []
        lists["buy_ready"] = []
        buy_cards = {}          # 매수 구간이 카드와 달라 따로 보여 줘야 하는 카드(64KB 유지)
        for rank, b in enumerate(buy, 1):
            card = b.pop("card")
            cur = cards.get(b["code"])
            if cur is None:                      # 이미 실린 카드는 다시 담지 않는다
                cards[b["code"]] = card
            elif (cur.get("buy_lo"), cur.get("buy_hi")) != (card["buy_lo"], card["buy_hi"]):
                buy_cards[b["code"]] = card      # 추천 당시 매수가가 지금 시나리오와 다른 종목
            b["rank"] = rank
            lists["buy_ready"].append(b)

        # ⚡ 당일 단타 TOP 10 — 카드도 함께 실어 준다(같은 종목은 재사용)
        try:
            dts = day_trade_ready(conn, items)
        except (sqlite3.Error, ValueError):
            dts = []
        lists["day_trade"] = []
        for rank, d in enumerate(dts, 1):
            code = d["code"]
            if code not in cards:
                a = by_code.get(code)
                if a is None:
                    continue
                cards[code] = analyst.pick_fields(a)
            d.pop("q", None)
            d["rank"] = rank
            lists["day_trade"].append(d)

        # 등급 배지는 항상 점수 기준 7단계 표와 일치시킨다
        for _card in list(cards.values()) + list(buy_cards.values()):
            _card["stance"] = analyst.grade_of(_card.get("score"))

        # sector_map은 cards에 포함된 종목만 유지해 초기 페이로드를 64KB 미만으로 유지
        sector_map = {k: [c for c in v if c in cards] for k, v in sector_map.items()}
        sector_map = {k: v for k, v in sector_map.items() if v}

        # /api/load은 64KB 미만 유지: 전체 업종 표는 화면에 쓰는 필드만 남긴다
        sect_lite = dict(sect)
        if isinstance(sect_lite.get("all"), list):
            sect_lite["all"] = [{"no": r.get("no"), "name": r.get("name"),
                                "score": r.get("score"), "day_chg": r.get("day_chg"),
                                "ret5": r.get("ret5"), "flow5": r.get("flow5")}
                               for r in sect["all"]]

        return jsonify(
            trade_date=trade_date,
            # market.indices의 60일 종가 시계열(bars)은 화면에서 쓰지 않는다 — /api/load 64KB 유지
            market=dict(market, breadth=breadth(conn),
                        indices=[{k: v for k, v in i.items() if k != "bars"}
                                 for i in (market.get("indices") or [])]),
            global_market=glob,
            sectors=sect_lite,
            intraday=intra,
            sector_map=sector_map,
            lists=dict(lists, **{"setups": setup_lists}),
            buy_cards=buy_cards,
            stocks=cards,
            mlp_info=mlp_summary(conn),
            forecast=_forecast_meta(conn),
            rec_stats=rec_stats(conn),
            count=len(items),
            built_at=meta(conn, "built_at", ""),
        )
    finally:
        conn.close()



# ------------------------------------------------- 한 달 뒤 예상가 API
def _forecast_model_info(conn):
    """ forecast_20d 화면용 신경망 요약(D+20 포함). """
    try:
        raw = ml_model.model_json(conn)
        if not raw:
            return None
        m = json.loads(raw)
    except Exception:                                       # noqa: BLE001
        return None
    vh = (m.get("val_h") or {}).get("d20") or {}
    c = m.get("cnn") or {}
    cvh = (c.get("val_h") or {}).get("d20") or {}
    return {
        "v": m.get("v"), "hours": m.get("hours"),
        "trained_at": m.get("trained_at"),
        "d20": {"auc": vh.get("auc"), "acc": vh.get("acc"),
                "rmse": vh.get("rmse"), "base": vh.get("base")},
        "cnn_active": bool(c.get("active")), "cnn_weight": c.get("weight"),
        "cnn_d20": {"auc": cvh.get("auc"), "acc": cvh.get("acc")},
    }


def _forecast_meta(conn):
    try:
        row = conn.execute(
            "SELECT COUNT(*), MAX(updated_at), MAX(trade_date) FROM forecast_20d"
        ).fetchone()
        n, upd, td = int(row[0] or 0), row[1], row[2]
    except sqlite3.Error:
        try:
            build_db.ensure_forecast_table(conn)
            conn.commit()
        except Exception:                                   # noqa: BLE001
            pass
        n, upd, td = 0, None, None
    return {"n": n, "updated_at": upd, "trade_date": td,
            "horizon": analyst.FORECAST_HORIZON,
            "notice": analyst.FORECAST_NOTICE}


@app.get("/api/forecast_20d")
def forecast_20d_api():
    """한 달(20거래일) 뒤 예상가 전 종목 목록 — 검색·정렬·페이지네이션.

    q: 종목명·코드·초성 검색 / sort: ret_desc|ret_asc|score_desc|price_desc
    (+ prob_desc·change_desc·name) / page(1부터) · limit(기본 60, 최대 300)
    """
    conn = db()
    if conn is None:
        return jsonify(error="db_missing",
                       message="분석 DB가 없습니다. build_db.py를 실행해 주세요."), 503
    try:
        q = (request.args.get("q") or "").strip()
        sort = (request.args.get("sort") or "ret_desc").strip().lower()
        try:
            page = max(1, int(request.args.get("page") or 1))
        except ValueError:
            page = 1
        try:
            limit = max(1, min(int(request.args.get("limit") or 60), 300))
        except ValueError:
            limit = 60
        orders = {
            "ret_desc": "COALESCE(pred_20d_ret, -999) DESC, score DESC",
            "ret_asc": "COALESCE(pred_20d_ret, 999) ASC, score DESC",
            "score_desc": "score DESC, COALESCE(pred_20d_ret, -999) DESC",
            "price_desc": "price DESC, score DESC",
            "prob_desc": "prob_d20 DESC, COALESCE(pred_20d_ret, -999) DESC",
            "change_desc": "change_pct DESC, COALESCE(pred_20d_ret, -999) DESC",
            "name": "name ASC, code ASC",
        }
        order = orders.get(sort) or orders["ret_desc"]
        if sort not in orders:
            sort = "ret_desc"
        where, params = "", []
        if q:
            like = "%" + q + "%"
            where = (" WHERE (name LIKE ? OR code LIKE ? OR code IN "
                     "(SELECT code FROM all_stocks WHERE choseong LIKE ?))")
            params = [like, q.upper() + "%", q.replace(" ", "") + "%"]
        try:
            build_db.ensure_forecast_table(conn)
            total = conn.execute(
                "SELECT COUNT(*) FROM forecast_20d" + where, params).fetchone()[0]
            rows = conn.execute(
                "SELECT code,name,market,price,change_pct,score,prob_d20,ret_d20,"
                "pred_20d_price,pred_20d_low,pred_20d_high,band_pct,trade_date "
                "FROM forecast_20d" + where + " ORDER BY " + order +
                " LIMIT ? OFFSET ?", params + [limit, (page - 1) * limit]).fetchall()
        except sqlite3.Error:
            rows, total = [], 0
        items = []
        for r in rows:
            items.append({
                "code": r[0], "name": r[1], "market": r[2],
                "price": r[3], "chg": r[4], "score": r[5],
                "prob20": r[6], "ret20": r[7], "pred20": r[8],
                "lo20": r[9], "hi20": r[10], "band": r[11], "date": r[12],
            })
        meta = _forecast_meta(conn)
        used = (page - 1) * limit + len(items)
        return jsonify(items=items, total=int(total), page=page, limit=limit,
                       more=used < int(total), sort=sort, q=q,
                       meta=meta, model=_forecast_model_info(conn),
                       notice=analyst.FORECAST_NOTICE,
                       horizon=analyst.FORECAST_HORIZON)
    finally:
        conn.close()

@app.get("/api/recs")
def recs():
    """추천 이력 전체(복기 코멘트 포함) — 트래커의 필터·전체 보기용.

    /api/load 64KB를 지키려고 목록은 여기서 따로 준다(앱에서는 이 호출로 전체를 받고,
    보기 전용 링크처럼 막힌 환경에서는 /api/load의 최근 10건으로 동작한다).
    · src=live(기본) — Top Pick·과거 시뮬(live·sim) 이력. 응답이 무한정 커지지 않게 최근 500건.
    · src=universe — 전 종목 복기. 채점된 건을 먼저, 남는 자리는 최근 추천(진행중)으로 채운다.
    """
    conn = db()
    if conn is None:
        return jsonify(error="db_missing",
                       message="분석 DB가 없습니다. build_db.py를 실행해 주세요."), 503
    src = (request.args.get("src") or "live").lower()
    st = (request.args.get("st") or "").lower()
    # 응답이 192KB를 넘지 않게 목록 수를 제한한다 — 넘으면 미니앱 백엔드가 응답을 버린다
    try:
        limit = int(request.args.get("limit") or (260 if src == "universe" else 300))
    except ValueError:
        limit = 300 if src != "universe" else 260
    limit = max(20, min(limit, 3000))
    cols = ("rec_date,code,name,status,source,rec_price,buy_low,buy_high,"
            "target_price,stop_price,score,mlp_prob,resolved_date,hold_days,"
            "max_ret,min_ret,final_ret,review_note,target_day,target_swing,"
            "target_long,hit_day,hit_swing,hit_long,hit_stage,stop_date,"
            "resolved_day_date,resolved_swing_date,resolved_long_date,"
            "days_day,days_swing,days_long,cause_tags,cause_summary")
    try:
        if src == "universe":
            if st == "wait":
                # 모니터링 중인 전 종목 — 진행중(pending)만 최신 추천 순으로
                rows = conn.execute(
                    "SELECT " + cols + " FROM recommendation_history "
                    "WHERE source='universe' AND status='pending' "
                    "ORDER BY rec_date DESC, score DESC LIMIT ?",
                    (limit,)).fetchall()
            else:
                rows = conn.execute(
                    "SELECT " + cols + " FROM recommendation_history WHERE source='universe' "
                    "ORDER BY status='pending', rec_date DESC, score DESC LIMIT ?",
                    (limit,)).fetchall()
        else:
            rows = conn.execute(
                "SELECT " + cols + " FROM recommendation_history WHERE source<>'universe' "
                "ORDER BY rec_date DESC, status='pending', score DESC LIMIT ?",
                (limit,)).fetchall()
    except sqlite3.Error:
        conn.close()
        return jsonify(items=[], stats=None, message="추천 이력 테이블이 없습니다.")
    ri = None
    try:
        ri_row = conn.execute("SELECT v FROM meta WHERE k='review_rules'").fetchone()
        if ri_row and ri_row[0]:
            ri = json.loads(ri_row[0])
    except Exception:                                       # noqa: BLE001
        ri = None
    out = jsonify(items=[_rec_row(r, brief=False) for r in rows],
                  stats=rec_stats(conn), src=src, review_insights=ri)
    conn.close()
    return out


# -------------------------------------------------------------------- stock
def db_report(conn, code):
    row = conn.execute("SELECT json FROM analysis WHERE code=?", (code,)).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["json"])
    except ValueError:
        return None


def db_chart(conn, code, limit=CHART_BARS):
    r = conn.execute("SELECT date,open,high,low,close,volume FROM bars WHERE code=? "
                     "ORDER BY date DESC LIMIT ?", (code, limit)).fetchall()
    return [[x["date"], x["open"], x["high"], x["low"], x["close"], x["volume"]]
            for x in reversed(r)]


def db_candles(conn, code, tf, limit):
    try:
        r = conn.execute("SELECT date,open,high,low,close,volume FROM candles_tf "
                         "WHERE code=? AND tf=? ORDER BY date DESC LIMIT ?",
                         (code, tf, limit)).fetchall()
    except sqlite3.Error:
        return []
    return [[x["date"], x["open"], x["high"], x["low"], x["close"], x["volume"]]
            for x in reversed(r)]


def _dicts(rows):
    return [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
            for r in rows or []]


def tf_payload(day, week, month):
    """일·주·월·년봉 시계열과 타임프레임별 이평선 배열."""
    if not week:
        week = analyst.aggregate_weekly(_dicts(day))
    if not month:
        month = analyst.aggregate_monthly(_dicts(week))
    year = analyst.aggregate_yearly(_dicts(month))[-TF_LIMIT["year"]:]
    year = [[y["d"], y["o"], y["h"], y["l"], y["c"], y["v"]] for y in year]
    candles = {"day": day, "week": week, "month": month, "year": year}
    mas = {k: analyst.ma_arrays_for(_dicts(v), k) for k, v in candles.items()}
    return candles, mas


def live_report(code, regime=None, row=None, model=None):
    """DB에 없는 종목은 네이버에서 바로 받아 분석한다. 저장된 신경망 가중치로 MLP 추론도 함께 한다."""
    sess = build_db.session()
    basic = build_db.get_json(sess, build_db.STOCK_BASIC.format(code=code))
    if not basic:
        return None
    exch = (basic.get("stockExchangeType") or {}).get("code")
    item = {"code": code, "name": basic.get("stockName") or code,
            "market": "코스피" if exch == "KS" else "코스닥",
            "price": analyst.to_float(basic.get("closePrice")), "market_value": 0}
    res = build_db.collect_stock(sess, item, log=lambda *a: None, min_bars=5)
    if not res or res.get("error"):
        return None
    ind_no = res.get("industry_no") or ""
    ind_name = ""
    if ind_no:
        try:
            groups = sectors.collect_industry_groups(sess)
            ind_name = (groups.get(ind_no) or {}).get("name") or ""
        except Exception:                                   # noqa: BLE001
            ind_name = ""
    item["industry_no"], item["industry_name"] = ind_no, ind_name
    # 라이브 분석도 실전 연관 섹터로 — 에스피지를 새로 분석해도 '로봇'으로 뜨게
    ind_no, ind_name = sectors.resolve(item["industry_no"], code, item["industry_name"],
                                       item.get("name") or "")
    item["industry_no"], item["industry_name"] = ind_no, ind_name
    analog = _analog_for(res["bars"], code)
    # 오늘의 제리 판단 신호(뉴스·재료·수급·모멘텀)와 뉴스·공시를 함께 신경망에 넣는다
    jsig = analyst.jerry_signal(res["bars"], res.get("flows"), res.get("news"),
                                res.get("disclosures"), res.get("research"),
                                res.get("consensus"))
    mlp = ml_model.predict_for_bars(res["bars"], model, jerry_signal=jsig,
                                    news=res.get("news"), disclosures=res.get("disclosures"),
                                    research=res.get("research"))
    a = analyst.analyze_stock(item, res["bars"], res["metrics"], res["fundamentals"],
                              res["flows"], res["news"], res["disclosures"],
                              res["research"], res["consensus"], regime=regime,
                              weekly=res.get("weekly"), monthly=res.get("monthly"),
                              analog=analog, index_closes=_index_closes(item["market"]),
                              mlp=mlp)
    if not a:
        return None
    if mlp:
        a["mlp"] = dict(a.get("mlp") or mlp, model=ml_model.public_info(model))
    chart = [[b["d"], b["o"], b["h"], b["l"], b["c"], b["v"]]
             for b in res["bars"][-CHART_BARS:]]
    week = [[b["d"], b["o"], b["h"], b["l"], b["c"], b["v"]]
            for b in (res.get("weekly") or [])[-TF_LIMIT["week"]:]]
    month = [[b["d"], b["o"], b["h"], b["l"], b["c"], b["v"]]
             for b in (res.get("monthly") or [])[-TF_LIMIT["month"]:]]
    a["live"] = True
    a["industry"] = ind_name
    a["industry_no"] = ind_no
    # 관리종목·거래정지면 경고 배지 정보를 함께 싣는다(분석 자체는 동일하게 보여 준다)
    managed = bool(basic.get("isManagement")) or bool(row is not None and row["is_managed"])
    suspended = ((basic.get("tradeStopType") or {}).get("name") == "HALTED"
                 or (basic.get("tradableStatus") or "") in ("halt", "stop")
                 or bool(row is not None and row["is_suspended"]))
    a.update(status_fields(managed, suspended, row))
    return a, chart, week, month


def _mlp_stale(a, model):
    """저장된 리포트의 신경망 값이 지금 코드·모델보다 오래됐는가.

    구모델(2출력)·구버전(v4, CNN 없음)로 만든 분석이면 상세 화면이 옛 확률을
    보여 주게 되므로, 그럴 때만 요청 시점에 다시 계산한다.
    """
    if not model:
        return False
    m = (a or {}).get("mlp") or {}
    if not m or any(m.get("prob_d%d" % h) is None for h in (1, 3, 5, 10, 20)):
        return True
    if (model.get("cnn") or {}) and "cnn" not in m:
        return True
    try:
        return int(m.get("v") or 0) < int(model.get("v") or 0)
    except (TypeError, ValueError):
        return False


def _fresh_mlp(conn, code, model):
    """DB 일봉·뉴스·수급으로 MLP + 1D CNN을 지금 모델로 다시 계산한다(종목 1개 ~10ms).

    미니앱 샌드박스처럼 전체 재학습(build_db --rebuild-only)이 오래 걸리는 곳에서도
    상세 화면이 새 앙상블을 바로 보여 주도록 하는 빠른 경로다. 재학습이 끝나 저장된
    분석에 새 값이 들어가면 이 경로는 더 이상 쓰이지 않는다.
    """
    try:
        rows = conn.execute("SELECT date,open,high,low,close,volume FROM bars "
                            "WHERE code=? ORDER BY date DESC LIMIT 300", (code,)).fetchall()
    except sqlite3.Error:
        return None
    if not rows or len(rows) < 30:
        return None
    bars = [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
            for r in reversed(rows)]
    news, discs, research, flows, metrics = [], [], [], [], {}
    try:
        news = [{"dt": r[0], "title": r[1]} for r in conn.execute(
            "SELECT dt,title FROM news WHERE code=? ORDER BY dt DESC", (code,)).fetchall()]
        discs = [{"dt": r[0], "title": r[1]} for r in conn.execute(
            "SELECT dt,title FROM disclosures WHERE code=? ORDER BY dt DESC",
            (code,)).fetchall()]
        research = [{"dt": r[0], "title": r[1]} for r in conn.execute(
            "SELECT dt,title FROM research WHERE code=? ORDER BY dt DESC",
            (code,)).fetchall()]
        flows = [{"date": r[0], "foreign": r[1], "organ": r[2], "individual": r[3],
                  "foreign_rate": r[4], "close": r[5], "volume": r[6]}
                 for r in conn.execute("SELECT date,frgn,organ,indiv,foreign_rate,"
                                       "close,volume FROM flows WHERE code=? ORDER BY date DESC",
                                       (code,)).fetchall()]
        mrow = conn.execute("SELECT json FROM metrics WHERE code=?", (code,)).fetchone()
        metrics = json.loads(mrow[0]) if mrow and mrow[0] else {}
    except (sqlite3.Error, ValueError):
        pass
    try:
        jsig = analyst.jerry_signal(bars, flows, news, discs, research,
                                    {"target": (metrics or {}).get("target"),
                                     "recomm": None, "date": None})
    except Exception:                                       # noqa: BLE001
        jsig = None
    try:
        return ml_model.predict_for_bars(bars, model, jerry_signal=jsig,
                                         news=news, disclosures=discs, research=research)
    except Exception:                                       # noqa: BLE001
        return None


def _rec_hist(conn, code, limit=6):
    """상세 화면용 추천 복기 이력 — 그 종목이 어떤 단계까지 달성했는지."""
    try:
        rows = conn.execute(
            "SELECT rec_date,status,source,rec_price,stop_price,target_day,target_swing,"
            "target_long,hit_day,hit_swing,hit_long,hit_stage,days_day,days_swing,"
            "days_long,stop_date,hold_days,max_ret,min_ret,final_ret,review_note,"
            "resolved_day_date,resolved_swing_date,resolved_long_date,created_at "
            "FROM recommendation_history WHERE code=? ORDER BY rec_date DESC, id DESC LIMIT ?",
            (code, limit)).fetchall()
    except sqlite3.Error:
        return []
    out = []
    for r in rows:
        out.append({
            "d": (r["rec_date"] or "")[5:], "rd": r["rec_date"] or "",
            "at": r["created_at"] or "", "rp": r["rec_price"],
            "st": REC_TAG.get(r["status"] or "pending", "wait"),
            "src": r["source"] or "live", "rec": r["rec_price"], "sl": r["stop_price"],
            "td": r["target_day"], "ts": r["target_swing"], "tl": r["target_long"],
            "hd": int(r["hit_day"] or 0), "hs": int(r["hit_swing"] or 0),
            "hl": int(r["hit_long"] or 0), "stg": r["hit_stage"] or "",
            "dd": r["days_day"], "ds": r["days_swing"], "dl": r["days_long"],
            "dy": r["hold_days"], "mx": (round(r["max_ret"], 1) if r["max_ret"] is not None else None),
            "mn": (round(r["min_ret"], 1) if r["min_ret"] is not None else None),
            "ret": (round(r["final_ret"], 1) if r["final_ret"] is not None else None),
            "note": r["review_note"] or ""})
    return out


@app.get("/api/stock/<code>")
def stock(code):
    if not CODE_RE.match(code):
        return jsonify(error="bad_code"), 400
    conn = db()
    regime = _regime(conn) if conn is not None else None
    row = all_stock(conn, code)
    model = mlp_model(conn)               # 자가학습 신경망 가중치(있으면 라이브 추론에도 사용)
    if conn is not None:
        try:
            a = db_report(conn, code)
            if a:
                # 저장된 리포트가 예전 로직으로 만들어 quant가 없으면 지금 재무로 즉석 계산
                if not a.get("quant"):
                    _q = None
                    try:
                        frow = conn.execute("SELECT json FROM fundamentals WHERE code=?",
                                            (code,)).fetchone()
                        mrow = conn.execute("SELECT json FROM metrics WHERE code=?",
                                            (code,)).fetchone()
                        if frow and frow["json"]:
                            _q = analyst.quant_block(
                                json.loads(frow["json"]),
                                json.loads(mrow["json"]) if mrow and mrow["json"] else {},
                                market=a.get("market"), price=a.get("price"),
                                industry=a.get("industry") or "")
                    except Exception:                       # noqa: BLE001
                        _q = None
                    if _q:
                        a["quant"] = _q
                day = db_chart(conn, code)
                week = db_candles(conn, code, "W", TF_LIMIT["week"])
                month = db_candles(conn, code, "M", TF_LIMIT["month"])
                candles, mas = tf_payload(day, week, month)
                a = dict(a)
                a["live"] = False
                managed = bool(row["is_managed"]) if row is not None else False
                suspended = bool(row["is_suspended"]) if row is not None else False
                a.update(status_fields(managed, suspended, row))
                if model:
                    if _mlp_stale(a, model):        # 구모델로 만든 분석은 지금 모델로 다시 계산
                        fresh = _fresh_mlp(conn, code, model)
                        if fresh:
                            a["mlp"] = fresh
                    a["mlp"] = dict(a.get("mlp") or {}, model=ml_model.public_info(model))
                # 저장된 리포트만으로 단기·중장기 목표가와 새 ANALYST NOTE를 즉시 계산한다
                _fbars = [{"d": x[0], "o": x[1], "h": x[2], "l": x[3], "c": x[4], "v": x[5]}
                          for x in day] if day else None
                a = _keep_jerry_note(a, analyst.compute_targets_and_note(a, bars=_fbars))
                analyst.sync_stance(a)          # 점수와 7단계 등급을 항상 맞춘다
                return jsonify(report=a, bars=candles["day"], ma=mas["day"],
                               candles_day=candles["day"], candles_week=candles["week"],
                               candles_month=candles["month"], candles_year=candles["year"],
                               mas=mas, rec_hist=_rec_hist(conn, code))
        finally:
            conn.close()

    live = live_report(code, regime, row=row, model=model)
    if not live:
        return jsonify(error="not_found",
                       message="해당 종목의 데이터를 가져오지 못했습니다."), 404
    a, day, week, month = live
    candles, mas = tf_payload(day, week, month)
    _lbars = [{"d": x[0], "o": x[1], "h": x[2], "l": x[3], "c": x[4], "v": x[5]}
              for x in candles["day"]] if candles.get("day") else None
    a.update(analyst.compute_targets_and_note(a, bars=_lbars))   # 라이브 분석도 같은 규칙의 목표가·노트
    analyst.sync_stance(a)          # 점수와 7단계 등급을 항상 맞춘다
    return jsonify(report=a, bars=candles["day"], ma=mas["day"],
                   candles_day=candles["day"], candles_week=candles["week"],
                   candles_month=candles["month"], candles_year=candles["year"],
                   mas=mas)


# ------------------------------------------------------------------- search
def is_jamo(text):
    return bool(text) and all(ch in JAMO or ch.isspace() for ch in text)


def search_all(conn, q, limit=12):
    """all_stocks(코스피·코스닥 전 종목)에서 이름·코드·초성으로 찾는다."""
    score_join = ("LEFT JOIN (SELECT code, MAX(score) AS score FROM analysis "
                  "GROUP BY code) a ON a.code = s.code ")
    if is_jamo(q):
        rows = conn.execute(
            "SELECT s.code,s.name,s.market,s.price,s.change_pct,s.is_managed,"
            "s.is_suspended,s.excluded,s.status,a.score "
            "FROM all_stocks s " + score_join +
            "WHERE s.choseong LIKE ? "
            "ORDER BY s.excluded, LENGTH(s.name), s.market_value DESC LIMIT ?",
            (q.replace(" ", "") + "%", limit)).fetchall()
    else:
        rows = conn.execute(
            "SELECT s.code,s.name,s.market,s.price,s.change_pct,s.is_managed,"
            "s.is_suspended,s.excluded,s.status,a.score "
            "FROM all_stocks s " + score_join +
            "WHERE s.name LIKE ? OR s.code LIKE ? "
            "ORDER BY (s.code=?) DESC, (s.name LIKE ?) DESC, s.excluded, "
            "LENGTH(s.name), COALESCE(a.score,-1) DESC LIMIT ?",
            ("%" + q + "%", q + "%", q, q + "%", limit)).fetchall()
    out = []
    for r in rows:
        out.append({"code": r["code"], "name": r["name"], "market": r["market"],
                    "price": r["price"], "chg": round(r["change_pct"] or 0, 2),
                    "score": r["score"], "is_managed": bool(r["is_managed"]),
                    "is_suspended": bool(r["is_suspended"]),
                    "status": r["status"] or "",
                    "src": "db" if r["score"] is not None else "all"})
    return out


# ------------------------------------------------------- 섹터 전 종목(업종 통합)
SECTOR_API = build_db.BASE + "/api/stocks/industry/{no}?page={page}&pageSize=100"
SECTOR_TTL = 300                     # 섹터 구성·시세 5분 캐시
_SECTOR_CACHE = {}
_SECTOR_LOCK = threading.Lock()
PREFERRED_RE = re.compile(r"우(?:B|C|\(전환\))?$|\d우")


def _sector_row(x):
    """네이버 업종 목록의 한 종목 → 화면용 시세."""
    code = str(x.get("itemCode") or "")
    if not CODE_RE.match(code):
        return None
    nm = str(x.get("stockName") or code)
    return {
        "code": code, "name": nm,
        "price": analyst.to_float(x.get("closePrice")),
        "chg": analyst.to_float(x.get("fluctuationsRatio"), 0.0),
        "market": "코스피" if str(x.get("sosok")) == "0" else "코스닥",
        "value": analyst.to_float(x.get("accumulatedTradingValue"), 0.0) or 0.0,
        "preferred": bool(PREFERRED_RE.search(nm)),
    }


def _industry_page(sess, no, total=None):
    """업종 한 개의 구성 종목 전부(100개씩 페이지) + 업종명·전체 수."""
    rows_out, name = [], ""
    for page in (1, 2, 3, 4, 5, 6):
        d = build_db.get_json(sess, SECTOR_API.format(no=no, page=page),
                              tries=1, timeout=6) or {}
        gi = d.get("groupInfo") or {}
        name = name or gi.get("name") or ""
        if total is None and gi.get("totalCount") is not None:
            total = int(gi.get("totalCount") or 0)
        rows = d.get("stocks") or []
        for x in rows:
            it = _sector_row(x)
            if it:
                rows_out.append(it)
        if not rows or len(rows) < 100 or (total and len(rows_out) >= total):
            break
    return rows_out, name, total


def _quote_extras(codes):
    """업종에 없는 대표 테마 종목 시세 — 네이버 종목 기본+통합 조회를 병렬로."""
    out = {}
    if not codes:
        return out

    def work(code):
        sess = build_db.session()
        try:
            b = build_db.get_json(sess, build_db.STOCK_BASIC.format(code=code),
                                  tries=1, timeout=6) or {}
            if not b.get("closePrice"):
                return code, None
            val = 0.0
            try:
                integ = build_db.get_json(sess, build_db.INTEGRATION.format(code=code),
                                          tries=1, timeout=6) or {}
                info = {i.get("code"): i.get("value")
                        for i in (integ.get("totalInfos") or [])}
                val = analyst.parse_amount(info.get("accumulatedTradingValue")) or 0.0
            except Exception:                           # noqa: BLE001
                val = 0.0
            nm = str(b.get("stockName") or code)
            exch = (b.get("stockExchangeType") or {}).get("code")
            return code, {
                "code": code, "name": nm,
                "price": analyst.to_float(b.get("closePrice")),
                "chg": analyst.to_float(b.get("fluctuationsRatio"), 0.0),
                "market": "코스피" if exch == "KS" else "코스닥",
                "value": (val or 0.0) / 1e8,
                "preferred": bool(PREFERRED_RE.search(nm)),
            }
        finally:
            sess.close()

    with ThreadPoolExecutor(max_workers=6) as ex:
        for code, it in ex.map(work, codes):
            if it:
                out[code] = it
    return out


def _sector_theme_live(no):
    """통합 섹터(로봇·제약·바이오 …) 전 종목 — 매핑된 네이버 업종들 + 대표 테마 종목.

    업종 안에서 다른 섹터로 덮어쓴 종목(전기제품의 에스피지 → 로봇)은 원래 업종
    목록에서 빼고, 이 섹터 목록에만 넣는다. DB에 있는 종목은 네이버가 막혀도 함께 싣는다.
    """
    own_inds = tuple(sectors.SECTOR_INDUSTRIES.get(no) or ())
    scan_inds = tuple(sectors.SECTOR_SCAN.get(no) or ())
    extras = sectors.SECTOR_EXTRAS.get(no) or ()
    name = sectors.sector_name(no)
    got = []

    def work(ind):
        sess = build_db.session()
        try:
            return ind, _industry_page(sess, ind)[0]
        except Exception:                               # noqa: BLE001
            return ind, []
        finally:
            sess.close()

    if own_inds or scan_inds:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for ind, rows in ex.map(work, own_inds + scan_inds):
                got.append((ind, rows))
    items, seen = [], set()
    for ind, rows in got:
        own = ind in own_inds          # 이 섹터에 그대로 속하는 업종인가
        for it in rows:
            code = it["code"]
            if code in seen:
                continue
            # 코드·이름이 다른 섹터를 가리키면(에스피지→로봇, 포스코퓨처엠→2차전지) 제외.
            # 훑어보기용 업종(기계 등)에서는 이 섹터로 확정된 종목만 남긴다.
            sec = sectors.resolve("", code, "", it["name"])[0]
            if sec != no and not (own and sec == ""):
                continue
            seen.add(code)
            it["sector"] = sec or ind
            items.append(it)
    quotes = _quote_extras([c for c in extras if c not in seen])
    for code in extras:
        it = quotes.get(code)
        if it and code not in seen:
            seen.add(code)
            items.append(it)
    # DB에만 있는 종목(네이버 업종 목록에 없거나 수집이 막힌 경우)도 함께 보여 준다
    conn = db()
    if conn is not None:
        try:
            for r in conn.execute("SELECT code,name,market,price,change_pct,"
                                  "trading_value,industry_no,industry_name FROM stocks"):
                sec_no, _nm = sectors.resolve(r["industry_no"], r["code"],
                                              r["industry_name"] or "", r["name"] or "")
                if sec_no != no or r["code"] in seen:
                    continue
                seen.add(r["code"])
                items.append({"code": r["code"], "name": r["name"], "market": r["market"],
                              "price": r["price"], "chg": round(r["change_pct"] or 0, 2),
                              "value": (r["trading_value"] or 0) / 1e8, "preferred": False})
        except sqlite3.Error:
            pass
        finally:
            conn.close()
    total = len(items)
    return items, name, total


def _sector_live(no):
    """네이버 업종 한 개의 구성 종목(전 종목) — 실패하면 빈 목록.

    다른 섹터로 덮어쓴 종목(전기제품의 에스피지)은 그 업종 목록에서 빼 둔다.
    """
    try:
        sess = build_db.session()
        rows, name, total = _industry_page(sess, no)
        return [it for it in rows if not sectors.overridden(it["code"], it["name"])], name, total
    except Exception:                                       # noqa: BLE001
        return [], "", None
    finally:
        try:
            sess.close()
        except Exception:                                   # noqa: BLE001
            pass


def _sector_db(no):
    """DB sector_members 폴백 — 네이버가 막혔을 때."""
    items, name = [], ""
    conn = db()
    if conn is None:
        return items, name
    try:
        row = conn.execute("SELECT sector_name FROM sector_members WHERE sector_no=? LIMIT 1",
                           (no,)).fetchone()
        name = (row[0] if row else "") or ""
        for r in conn.execute(
                "SELECT s.code,s.name,s.market,s.price,s.change_pct,s.trading_value "
                "FROM sector_members m JOIN stocks s ON s.code=m.code "
                "WHERE m.sector_no=? ORDER BY s.market_value DESC", (no,)):
            items.append({"code": r["code"], "name": r["name"], "market": r["market"],
                          "price": r["price"], "chg": round(r["change_pct"] or 0, 2),
                          "value": (r["trading_value"] or 0) / 1e8, "preferred": False})
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return items, name


@app.get("/api/sector/<no>")
def sector(no):
    """섹터 구성 전 종목 — 누르면 그 종목 실시간 분석으로 연결된다.

    통합 섹터(T_ROBOT 등)와 네이버 업종 번호(278 등)를 모두 받는다.
    """
    no = (no or "").strip()
    if not re.match(r"^(?:\d{1,4}|T_[A-Z]+)$", no):
        return jsonify(error="bad_sector"), 400
    now = time.time()
    with _SECTOR_LOCK:
        hit = _SECTOR_CACHE.get(no)
    if hit and now - hit[0] < SECTOR_TTL:
        return jsonify(hit[1])
    if sectors.is_theme(no):
        items, name, total = _sector_theme_live(no)
    else:
        items, name, total = _sector_live(no)
    src = "naver"
    if not items:
        items, db_name = _sector_db(no)
        name = name or db_name
        src = "db"
    items.sort(key=lambda x: (x.get("value") or 0), reverse=True)
    payload = {"ok": True, "no": no, "name": name or "",
               "total": total if total else len(items), "src": src,
               "items": items}
    with _SECTOR_LOCK:
        _SECTOR_CACHE[no] = (now, payload)
    return jsonify(payload)


@app.get("/api/search")
def search():
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify(items=[])
    out, seen = [], set()
    conn = db()
    if conn is not None:
        try:
            out = search_all(conn, q)
            seen = {r["code"] for r in out}
        except sqlite3.Error:
            out, seen = [], set()
        finally:
            conn.close()

    # DB에 없는 종목은 네이버 자동완성으로 보강
    if len(out) < 12:
        try:
            sess = build_db.session()
            url = build_db.AC_API.format(q=build_db.requests.utils.quote(q))
            d = build_db.get_json(sess, url) or {}
            for it in ((d.get("result") or {}).get("items") or [])[:12]:
                code = it.get("code")
                if not code or code in seen:
                    continue
                if it.get("stockEndType") != "stock" or it.get("isEtf"):
                    continue
                name = it.get("name") or code
                if build_db.is_preferred(name) or "스팩" in name or "기업인수목적" in name:
                    continue
                out.append({"code": code, "name": name,
                            "market": it.get("typeName") or "",
                            "price": None, "chg": None, "score": None,
                            "is_managed": False, "is_suspended": False,
                            "status": "", "src": "live"})
                seen.add(code)
        except Exception:                                   # noqa: BLE001
            pass
    return jsonify(items=out[:12])


@app.post("/api/_import_recs")
def import_recs():
    role = request.headers.get("X-User-Role")
    if role and role != "owner":
        return jsonify(error="forbidden"), 403
    data = request.get_json(silent=True) or {}
    recs = data.get("recs") or []
    metas = data.get("metas") or {}
    if not os.path.exists(DB_PATH):
        return jsonify(error="no_db"), 500
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS recommendation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rec_date TEXT NOT NULL, code TEXT NOT NULL, name TEXT NOT NULL,
            rec_price REAL, buy_low REAL, buy_high REAL,
            target_price REAL, stop_price REAL, score REAL, mlp_prob REAL,
            status TEXT NOT NULL DEFAULT 'pending', resolved_date TEXT,
            hold_days INTEGER, max_ret REAL, min_ret REAL, final_ret REAL,
            vol_ratio REAL, flip_day INTEGER DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'live',
            review_note TEXT, created_at TEXT, updated_at TEXT,
            UNIQUE(rec_date, code))""")
        cols = ["rec_date", "code", "name", "rec_price", "buy_low", "buy_high",
                "target_price", "stop_price", "score", "mlp_prob", "status",
                "resolved_date", "hold_days", "max_ret", "min_ret", "final_ret",
                "vol_ratio", "flip_day", "source", "review_note",
                "created_at", "updated_at"]
        ph = ",".join("?" for _ in cols)
        upd = ",".join(f"{c}=excluded.{c}" for c in cols if c not in ("rec_date", "code"))
        sql = (f"INSERT INTO recommendation_history ({','.join(cols)}) VALUES ({ph}) "
               f"ON CONFLICT(rec_date, code) DO UPDATE SET {upd}")
        for r in recs:
            conn.execute(sql, [r.get(c) for c in cols])
        for k, v in metas.items():
            conn.execute("INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)", (k, v))
        conn.commit()
        n = conn.execute("SELECT COUNT(*) FROM recommendation_history").fetchone()[0]
    finally:
        conn.close()
    return jsonify(ok=True, count=n)


@app.get("/api/health")
def health():
    """서버 상태 + 백그라운드 자동 갱신 상태(검증용)."""
    conn = db()
    n, scan, trade = 0, None, None
    if conn is not None:
        try:
            n = conn.execute("SELECT COUNT(*) FROM analysis").fetchone()[0]
            scan = _last_scan_time(conn)
            trade = _scan_trade_date(conn)
        except sqlite3.Error:
            pass
        finally:
            conn.close()
    state = _refresh_state()
    today = datetime.datetime.now(KST).date().isoformat()
    return jsonify(
        ok=True, stocks=n, market=AUTO_REFRESH_MARKET,
        trade_date=trade,
        scan_time=_refresh_stamp_text(scan),
        auto_refresh=AUTO_REFRESH,
        auto_refreshing=bool(_REFRESH_RUNNING["on"] or state.get("running")),
        last_refresh_try=state.get("last_try"),
        last_refresh_ok=state.get("last_ok"),
        last_refresh_end=state.get("last_end"),
        last_refresh_reason=state.get("last_reason") or state.get("reason"),
        last_refresh_error=state.get("last_error"),
        refresh_count_today=int(state.get("count") or 0) if state.get("day") == today else 0,
        refresh_count_ok=state.get("ok_count"),
        refresh_quiet_until=state.get("quiet_until"),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5057, debug=False)
