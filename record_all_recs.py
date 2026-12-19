#!/usr/bin/env python3
"""코스피·코스닥 전 종목 경량 추천 복기(record_all_recs).

Top Pick 15개만이 아니라 관리·경보·거래정지를 뺀 전 종목(약 2,300개)을 대상으로
- 네이버 fchart 일봉(최근 180~200일)을 병렬로 받아 메모리에서만 분석하고
- analyst.py 경량 분석으로 점수·매수구간·target1·stop을 뽑아
- recommendation_history에 source='universe'로 기록한 뒤
- 기존 pending 건(source='live'·'universe')을 fchart/bars로 일괄 채점한다.

일봉을 bars 테이블에 쌓지 않으므로 DB는 GitHub 100MB 제한을 크게 밑돈다.
매일 2,300행씩 늘어나므로 오래된 universe 행은 --keep-days(거래일) 기준으로 정리한다.

사용:
  python3 record_all_recs.py                    # 전 종목 기록 + pending 채점 + 정리
  python3 record_all_recs.py --limit 30         # 앞 30종목만(시험)
  python3 record_all_recs.py --dry-run          # DB에 쓰지 않고 결과만 확인
  python3 record_all_recs.py --no-prune         # 오래된 universe 행 정리 생략
"""
import argparse
import json
import os
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import analyst                                    # noqa: E402
import build_db                                  # noqa: E402
import ml_model                                  # noqa: E402

STATS = {"fetch_ok": 0, "fetch_fail": 0, "no_bars": 0, "stale": 0, "analyzed": 0,
         "scored": 0, "inserted": 0, "skipped_live": 0, "forecast": 0, "errors": []}
LOCK = threading.Lock()
_TLS = threading.local()


def sess():
    """스레드별 requests 세션(fchart 과도한 동시 연결을 피한다)."""
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = build_db.session()
        _TLS.sess = s
    return s


def fetch_day(code, count):
    """fchart 일봉 → [(date,o,h,l,c,v)] (오래된 순). 실패하면 []."""
    bars = build_db.get_chart(sess(), code, count, "day")
    return [(b["d"], b["o"], b["h"], b["l"], b["c"], b["v"]) for b in (bars or [])]


def to_dicts(rows):
    return [{"d": r[0], "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]}
            for r in rows]


def work(item, rec_date, count, eval_cache, cache_bars, log_every=None, model=None):
    """한 종목: 일봉 수집 → 경량 분석 → 기록할 행(dict) 반환.

    model(신경망)이 있으면 D+20 예상가(forecast_20d)도 함께 계산해 돌려준다.
    """
    code, name, market = item
    try:
        rows = fetch_day(code, count)
    except Exception as exc:                                # noqa: BLE001
        with LOCK:
            STATS["fetch_fail"] += 1
            STATS["errors"].append((code, "fetch: %s" % exc))
        return None
    if not rows:
        with LOCK:
            STATS["fetch_fail"] += 1
        return None
    with LOCK:
        STATS["fetch_ok"] += 1
    if len(rows) < 60:
        with LOCK:
            STATS["no_bars"] += 1
        return None
    if rows[-1][0] != rec_date:                 # 오늘 거래가 없는 종목(정지·신규 미매매)
        with LOCK:
            STATS["stale"] += 1
        return None
    if eval_cache is not None:
        eval_cache[code] = rows[-cache_bars:]
    bars = to_dicts(rows[-count:])
    price = int(rows[-1][4])
    # 한 달(20거래일) 뒤 예상가용 신경망 추론 — 227봉 이상 있어야 피처가 완성된다
    mlp = None
    if model is not None and len(bars) >= 230:
        try:
            mlp = ml_model.predict_for_bars(bars, model)
        except Exception:                                   # noqa: BLE001
            mlp = None
    try:
        a = analyst.analyze_stock({"code": code, "name": name, "market": market},
                                  bars, {}, {}, [], [], [], [], {}, regime=None, mlp=mlp)
    except Exception as exc:                                # noqa: BLE001
        with LOCK:
            STATS["errors"].append((code, "analyze: %s" % exc))
        return None
    with LOCK:
        STATS["analyzed"] += 1
    if not a:
        return None
    f20 = a.get("forecast_20d")
    fdata = None
    if f20 and f20.get("price") is not None:
        fdata = {"name": name, "market": market, "price": price,
                 "chg": a.get("change_pct"), "score": int(a.get("score") or 0),
                 "forecast": f20}
        with LOCK:
            STATS["forecast"] += 1
    sc = a.get("scenario") or {}
    if not sc.get("target1") or not sc.get("stop") or price <= 0:
        return ({"_forecast_only": True, **fdata} if fdata else None)
    st = analyst.stage_targets(a)                 # 1차 단타 · 2차 스윙 · 3차 중장기
    if not st:
        return ({"_forecast_only": True, **fdata} if fdata else None)
    with LOCK:
        STATS["scored"] += 1
    out = {"code": code, "name": name, "rec_date": rec_date, "price": price,
           "buy_lo": int(sc.get("buy_lo") or 0), "buy_hi": int(sc.get("buy_hi") or 0),
           "target": st["target_swing"], "stop": int(sc["stop"]),
           "target_day": st["target_day"], "target_swing": st["target_swing"],
           "target_long": st["target_long"],
           "score": int(a.get("score") or 0), "trade_date": a.get("trade_date")}
    if fdata:
        out.update(fdata)
    return out


def save_forecasts(conn, results, rec_date, log=print, dry=False):
    """결과 전체로 forecast_20d(한 달 뒤 예상가 경량 테이블)를 통째로 갱신한다.

    뉴스·수급·재무까지 반영해 analysis에 저장된 종목(스캔 171종목)은 그 리포트의
    forecast_20d·score를 그대로 쓴다 — 상세 화면·카드와 같은 값으로 맞춘다.
    """
    full = {}
    try:
        for code, raw in conn.execute("SELECT code, json FROM analysis").fetchall():
            try:
                full[code] = json.loads(raw)
            except (TypeError, ValueError):
                pass
    except sqlite3.Error:
        full = {}
    rows = []
    for r in results or []:
        code = r.get("code")
        if not code:
            continue
        fa = full.get(code) or {}
        f = fa.get("forecast_20d") or r.get("forecast")
        if not f or f.get("price") is None:
            continue
        rows.append((code, fa.get("name") or r.get("name"), fa.get("market") or r.get("market"),
                     fa.get("price") if fa.get("price") is not None else r["price"],
                     fa.get("change_pct") if fa.get("change_pct") is not None else r.get("chg"),
                     fa.get("score") if fa.get("score") is not None else r.get("score"),
                     f.get("prob"), f.get("ret"),
                     f.get("price"), f.get("ret"), f.get("low"), f.get("high"),
                     f.get("band_pct"), rec_date, build_db._now()))
    if dry:
        log("    (dry-run: forecast_20d %d종목 계산됨)" % len(rows))
        return len(rows)
    build_db.ensure_forecast_table(conn)
    conn.execute("DELETE FROM forecast_20d")
    conn.executemany(
        "INSERT OR REPLACE INTO forecast_20d(" + ",".join(build_db.FORECAST_COLS) + ") "
        "VALUES(" + ",".join("?" * len(build_db.FORECAST_COLS)) + ")", rows)
    conn.commit()
    log("    한 달 뒤 예상가 forecast_20d: %d종목 저장" % len(rows))
    return len(rows)


def insert_rows(conn, rows, dry=False, log=print):
    """source='universe'로 INSERT OR IGNORE — 같은 날 이미 live로 기록된 종목은 남긴다."""
    cur = conn.cursor()
    now, n_ign, n_live = build_db._now(), 0, 0
    recorded = set()
    if rows:
        codes = [r["code"] for r in rows]
        for i in range(0, len(codes), 400):
            chunk = codes[i:i + 400]
            recorded |= set(r[0] for r in cur.execute(
                "SELECT code FROM recommendation_history WHERE rec_date=? AND code IN (%s)"
                % ",".join("?" * len(chunk)),
                [rows[0]["rec_date"]] + chunk).fetchall())
    inserted = 0
    for r in rows:
        if r["code"] in recorded:
            n_live += 1
            continue
        note = analyst.rec_review_note({
            "status": "pending", "days": 0, "rec_price": r["price"],
            "target_price": r["target"], "target_day": r["target_day"],
            "target_swing": r["target_swing"], "target_long": r["target_long"],
            "stop_price": r["stop"], "score": r["score"], "source": "universe"})
        if dry:
            inserted += 1
            continue
        cur.execute(
            "INSERT OR IGNORE INTO recommendation_history(rec_date,code,name,rec_price,"
            "buy_low,buy_high,target_price,stop_price,score,mlp_prob,status,source,"
            "target_day,target_swing,target_long,hit_day,hit_swing,hit_long,hit_stage,"
            "review_note,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,NULL,'pending','universe',?,?,?,0,0,0,'pending',?,?,?)",
            (r["rec_date"], r["code"], r["name"], r["price"], r["buy_lo"], r["buy_hi"],
             r["target"], r["stop"], r["score"], r["target_day"], r["target_swing"],
             r["target_long"], note, now, now))
        inserted += cur.rowcount if (cur.rowcount or 0) > 0 else 0
        if not (cur.rowcount or 0):
            n_ign += 1
    if not dry:
        conn.commit()
    if log:
        log("    기록: 신규 %d건 · 이미 기록됨(live 등) %d건 · 중복무시 %d건" % (
            inserted, n_live, n_ign))
    return inserted


def latest_trade_date(conn, sample_codes, count=10):
    """기준일 — 표본 종목 일봉의 마지막 날짜(휴장일에도 실제 거래일로 잡힌다)."""
    dates = {}
    for code in sample_codes:
        rows = fetch_day(code, count)
        if rows:
            dates[rows[-1][0]] = dates.get(rows[-1][0], 0) + 1
    if dates:
        return max(dates.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return build_db._trade_date(conn)


def prune_universe(conn, keep_days, log=print, dry=False):
    """오래된 universe 행 정리 — 최근 keep_days 거래일만 남긴다(DB 100MB 제한 대비)."""
    maxd = conn.execute("SELECT MAX(rec_date) FROM recommendation_history").fetchone()[0]
    if not maxd:
        return 0
    trading = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM bars WHERE date<=? ORDER BY date DESC LIMIT ?",
        (maxd, keep_days)).fetchall()]
    if len(trading) < keep_days:
        trading = [r[0] for r in conn.execute(
            "SELECT DISTINCT rec_date FROM recommendation_history WHERE rec_date<=? "
            "ORDER BY rec_date DESC LIMIT ?", (maxd, keep_days)).fetchall()]
    if not trading:
        return 0
    cutoff = min(trading)
    n = conn.execute("SELECT COUNT(*) FROM recommendation_history "
                     "WHERE source='universe' AND status<>'pending' AND rec_date<?",
                     (cutoff,)).fetchone()[0]
    if n and not dry:
        conn.execute("DELETE FROM recommendation_history WHERE source='universe' "
                     "AND status<>'pending' AND rec_date<?", (cutoff,))
        conn.commit()
    if log and n:
        log("    오래된 universe 복기 정리: %d건 삭제(%s 이전, 최근 %d거래일 유지)" % (
            n, cutoff, keep_days))
    return n


def db_size_mb(path):
    try:
        return os.path.getsize(path) / 1048576.0
    except OSError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="앞 N종목만(시험용)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--bars", type=int, default=300,
                    help="받을 일봉 수(300 — 신경망 224일선 피처·D+20 예상가에 230봉 필요)")
    ap.add_argument("--missing-max", type=int, default=300,
                    help="대상 목록 밖 pending 종목을 따로 조회할 최대 수")
    ap.add_argument("--cache-bars", type=int, default=90, help="채점용으로 남길 봉 수")
    ap.add_argument("--keep-days", type=int, default=30, help="universe 복기 보관 거래일")
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--no-evaluate", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--vacuum-mb", type=float, default=60.0,
                    help="DB가 이 크기를 넘으면 VACUUM으로 줄인다(0이면 생략)")
    args = ap.parse_args()

    t0 = time.time()
    conn = build_db.db()
    log = print
    model = None
    try:
        model = ml_model.load_model(conn)
    except Exception:                                       # noqa: BLE001
        model = None
    if model:
        log("[모델] 한 달 뒤 예상가 신경망: v%s · 구간 %s" % (
            model.get("v"), model.get("hours")))
    else:
        log("[모델] 저장된 신경망이 없어 한 달 뒤 예상가는 건너뜁니다")

    # 1) 대상 종목 — 관리·경보·거래정지 제외 일반 상장종목
    rows = conn.execute("SELECT code,name,market FROM all_stocks "
                        "WHERE excluded=0 AND code<>'' ORDER BY market_value DESC").fetchall()
    if not rows:
        rows = conn.execute("SELECT code,name,market FROM stocks").fetchall()
    items = [(r[0], r[1] or r[0], r[2] or "코스피") for r in rows]
    if args.limit:
        items = items[:args.limit]
    log("[전 종목 복기] 대상 %d종목 · 일봉 %d개 병렬 수집(워커 %d)" % (
        len(items), args.bars, args.workers))

    # 2) 기준일 — 실제 마지막 거래일(휴장일에 돌아도 안전)
    sample = [i[0] for i in items[:12]] or ["005930"]
    rec_date = latest_trade_date(conn, sample)
    if not rec_date:
        log("    기준일을 확인하지 못했습니다 — 중단")
        return 1
    log("    기준일 %s" % rec_date)

    # 3) pending 채점에 쓸 일봉 캐시 대상
    pending_codes = set(r[0] for r in conn.execute(
        "SELECT DISTINCT code FROM recommendation_history WHERE status='pending'").fetchall())
    eval_cache = {}

    done = [0]

    def task(item):
        r = work(item, rec_date, args.bars, eval_cache, args.cache_bars, model=model)
        with LOCK:
            done[0] += 1
            if done[0] % 200 == 0:
                log("    ... %d/%d (%.0fs · 성공 %d · 실패 %d)" % (
                    done[0], len(items), time.time() - t0,
                    STATS["fetch_ok"], STATS["fetch_fail"]))
        return r

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for r in ex.map(task, items):
            if r:
                results.append(r)
    log("    수집 완료: 성공 %d · 응답없음 %d · 봉부족 %d · 오늘 미거래 %d · 분석 %d · 채점가능 %d · 예상가 %d (%.0fs)" % (
        STATS["fetch_ok"], STATS["fetch_fail"], STATS["no_bars"], STATS["stale"],
        STATS["analyzed"], STATS["scored"], STATS["forecast"], time.time() - t0))

    # 3.5) 한 달 뒤 예상가 경량 테이블 갱신(전 종목)
    if model is not None:
        save_forecasts(conn, results, rec_date, log=log, dry=args.dry_run)

    # 4) universe로 기록
    rec_rows = [r for r in results if not r.get("_forecast_only")]
    if rec_rows:
        insert_rows(conn, rec_rows, dry=args.dry_run, log=log)
    else:
        log("    기록할 종목이 없습니다")

    # 5) pending 일괄 채점 — 방금 받은 일봉을 우선 쓰고, 없으면 fchart에서 즉석 조회
    graded = None
    if not args.no_evaluate:
        target_codes = set(i[0] for i in items)
        # 대상 목록에 아예 없는 종목(관리 지정 등으로 빠진 종목)만 따로 받아 온다 —
        # 대상 종목인데 봉이 없던 경우는 이미 확인한 것이라 다시 받지 않는다.
        missing = [c for c in pending_codes
                   if c not in eval_cache and c not in target_codes][:args.missing_max]
        if missing:
            def fetch_missing(code):
                try:
                    rws = fetch_day(code, args.bars)
                except Exception:                          # noqa: BLE001
                    rws = None
                return code, rws
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                for code, rws in ex.map(fetch_missing, missing):
                    if rws:
                        eval_cache[code] = rws[-args.cache_bars:]
        log("[채점] pending %d종목 · 일봉 확보 %d종목 (대상밖 추가조회 %d종목)" % (
            len(pending_codes), len(eval_cache), len(missing)))

        def bars_for(code):
            return eval_cache.get(code)

        if args.dry_run:
            log("    (dry-run: 채점 생략)")
        else:
            graded = build_db.evaluate_recommendations(conn, log=log, bars_for=bars_for)
            stats = conn.execute("SELECT status, COUNT(*) FROM recommendation_history "
                                 "GROUP BY status").fetchall()
            log("    채점 결과: " + " · ".join("%s %d" % (s, n) for s, n in stats))

    # 6) 오래된 universe 행 정리 + 필요하면 VACUUM
    if not args.no_prune and not args.dry_run:
        prune_universe(conn, args.keep_days, log=log)
    size = db_size_mb(build_db.DB_PATH)
    rows_n = conn.execute("SELECT source, COUNT(*) FROM recommendation_history "
                          "GROUP BY source").fetchall()
    log("[결과] 소요 %.0fs · 복기 %s · DB %.1fMB" % (
        time.time() - t0,
        " · ".join("%s %d건" % (s, n) for s, n in rows_n), size))
    if not args.dry_run and args.vacuum_mb and size > args.vacuum_mb:
        log("    VACUUM (%.1fMB > %.0fMB)" % (size, args.vacuum_mb))
        conn.execute("VACUUM")
        log("    VACUUM 완료 → %.1fMB" % db_size_mb(build_db.DB_PATH))
    if STATS["errors"]:
        log("    오류 %d건: %s" % (len(STATS["errors"]), STATS["errors"][:3]))
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
