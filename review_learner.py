# -*- coding: utf-8 -*-
"""적중·손절 원인 분석 및 복기 자가학습 엔진.

추천 이력(recommendation_history)의 적중(hit_target)·손절(hit_stop)·만료(expired)
사례를 진입 시점 일봉(이격도·RSI·거래량·추세·손절폭) 및 보유 기간 시장 지수(KOSPI)와
대조해:
  1) 종목별 원인 태그(cause_tags)와 원인 분석 요약(cause_summary)을 기록하고,
  2) 조건별 실제 적중률을 베이즈 평활로 계산해 점수 엔진(analyst.py)의 가감점 규칙
     (meta['review_rules'])으로 환류한다.
"""

import json
from datetime import datetime


def ensure_columns(conn):
    cols = {r[1] for r in conn.execute("PRAGMA table_info(recommendation_history)").fetchall()}
    if "cause_tags" not in cols:
        conn.execute("ALTER TABLE recommendation_history ADD COLUMN cause_tags TEXT")
    if "cause_summary" not in cols:
        conn.execute("ALTER TABLE recommendation_history ADD COLUMN cause_summary TEXT")


def _rsi14(closes):
    if len(closes) < 15:
        return 50.0
    gains, losses = [], []
    for i in range(-14, 0):
        diff = closes[i] - closes[i - 1]
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    ag = sum(gains) / 14.0
    al = sum(losses) / 14.0
    if al <= 0:
        return 100.0 if ag > 0 else 50.0
    return 100.0 - (100.0 / (1.0 + ag / al))


def _entry_features(bars_desc, rec_price, target_price, stop_price):
    """rec_date 이하 최근 65일봉(내림차순) → 진입 당시 상태 지표."""
    if not bars_desc or len(bars_desc) < 20:
        return None
    bars = list(reversed(bars_desc))
    closes = [float(b[4]) for b in bars]
    vols = [float(b[5] or 0) for b in bars]
    c0 = closes[-1]
    if c0 <= 0:
        return None
    ma5 = sum(closes[-5:]) / 5.0
    ma20 = sum(closes[-20:]) / 20.0
    ma60 = sum(closes[-60:]) / min(60, len(closes))
    dev5 = (c0 / ma5 - 1.0) * 100.0 if ma5 > 0 else 0.0
    dev20 = (c0 / ma20 - 1.0) * 100.0 if ma20 > 0 else 0.0
    dev60 = (c0 / ma60 - 1.0) * 100.0 if ma60 > 0 else 0.0
    ret5 = (c0 / closes[-6] - 1.0) * 100.0 if len(closes) >= 6 and closes[-6] > 0 else 0.0
    avg_v20 = sum(vols[-21:-1]) / max(1, len(vols[-21:-1]))
    entry_vr = vols[-1] / avg_v20 if avg_v20 > 0 else 1.0
    rsi = _rsi14(closes)
    rp = float(rec_price or c0)
    stop_pct = (float(stop_price) / rp - 1.0) * 100.0 if (rp > 0 and stop_price) else -6.0
    tgt_pct = (float(target_price) / rp - 1.0) * 100.0 if (rp > 0 and target_price) else 8.0
    return {
        "dev5": round(dev5, 2),
        "dev20": round(dev20, 2),
        "dev60": round(dev60, 2),
        "ret5": round(ret5, 2),
        "entry_vr": round(entry_vr, 2),
        "rsi": round(rsi, 1),
        "stop_pct": round(stop_pct, 2),
        "tgt_pct": round(tgt_pct, 2),
        "aligned": (dev20 > 0 and dev60 > 0),
        "reverse_align": (dev20 < 0 and dev60 < 0),
    }


def _classify_cause(status, feat, mkt_ret, vol_ratio, mlp_prob, score, max_ret, min_ret, final_ret):
    """상태 + 진입·시장 지표 → (cause_tags list, cause_summary str)."""
    tags = []
    reasons = []
    vr_exit = float(vol_ratio) if vol_ratio is not None else None
    mlp = float(mlp_prob) if mlp_prob is not None else None

    if status == "hit_stop":
        if mkt_ret is not None and mkt_ret <= -2.0:
            tags.append("시장 역풍")
            reasons.append("보유 중 코스피 %+.1f%% 하락 등 시장 역풍에 동반 이탈" % mkt_ret)
        if feat:
            if feat["dev20"] >= 12.0 or feat["rsi"] >= 72.0:
                tags.append("과열 추격")
                reasons.append("20일선 이격 %+.1f%%·RSI %.0f 과열 구간 추격 후 차익 매물 출회" % (
                    feat["dev20"], feat["rsi"]))
            elif feat["reverse_align"]:
                tags.append("역배열·하락추세")
                reasons.append("20·60일선 역배열 구간에서 추세 전환 실패")
            elif 0.0 <= feat["dev20"] < 6.0 and feat["entry_vr"] < 1.2:
                tags.append("저이격·약수급")
                reasons.append("20일선 부근에서 거래량(%.1f배) 없이 횡보하다 지지 이탈" % feat["entry_vr"])
            if feat["stop_pct"] > -4.5:
                tags.append("타이트한 손절폭")
                reasons.append("손절폭(%.1f%%)이 일봉 변동성 대비 좁아 조기 터치" % feat["stop_pct"])
        if vr_exit is not None and vr_exit >= 1.4:
            tags.append("이탈일 매물 출회")
            reasons.append("손절일 거래량 %.1f배 급증과 함께 매물 출회" % vr_exit)
        if mlp is not None and mlp >= 55:
            tags.append("고확률 오답(신경망)")
            reasons.append("신경망 %d%% 상승 예측과 달리 하방 압력 우세 — 4.8배 가중 재학습" % int(mlp))
        if not tags:
            if vr_exit is not None and vr_exit < 0.8:
                tags.append("수급 부진 이탈")
                reasons.append("매수세 유입(거래량 %.1f배) 부족으로 지지선 하회" % vr_exit)
            else:
                tags.append("단기 변동성 이탈")
                reasons.append("목표가 도달 전 단기 하락(%s)으로 손절가 이탈" % (
                    ("%+.1f%%" % min_ret) if min_ret is not None else "조정"))

    elif status == "hit_target":
        if feat and (feat["entry_vr"] >= 1.3 or (vr_exit is not None and vr_exit >= 1.4)):
            vr_show = max(feat["entry_vr"], vr_exit or 0.0)
            tags.append("거래량 동반 돌파")
            reasons.append("거래량(%.1f배) 유입과 함께 목표가 돌파" % vr_show)
        elif vr_exit is not None and vr_exit >= 1.4:
            tags.append("거래량 동반 돌파")
            reasons.append("적중일 거래량 %.1f배 유입으로 목표가 돌파" % vr_exit)
        if feat and feat["aligned"] and feat["ret5"] >= 3.0:
            tags.append("정배열 모멘텀")
            reasons.append("20·60일선 정배열 추세와 단기 모멘텀(%+.1f%%) 지속" % feat["ret5"])
        if mkt_ret is not None and mkt_ret >= 1.0:
            tags.append("시장 순풍")
            reasons.append("코스피 %+.1f%% 강세장 수급 동반" % mkt_ret)
        if feat and -5.0 <= feat["dev20"] < 4.0 and feat["rsi"] < 55.0:
            tags.append("눌림목 반등")
            reasons.append("단기 눌림목(이격 %+.1f%%) 지지 확인 후 반등" % feat["dev20"])
        if not tags:
            tags.append("추세 목표 도달")
            reasons.append("수급·추세 흐름이 유지되며 목표가 달성(%s)" % (
                ("%+.1f%%" % max_ret) if max_ret is not None else "적중"))

    else:  # expired
        if mkt_ret is not None and mkt_ret <= -2.0:
            tags.append("시장 횡보·약세")
            reasons.append("코스피 %+.1f%% 약세 영향으로 기간 내 목표 미달" % mkt_ret)
        elif max_ret is not None and max_ret >= 4.0:
            tags.append("목표 근접 후 되돌림")
            reasons.append("최고 %+.1f%%까지 올랐으나 목표가 직전 차익 실현" % max_ret)
        else:
            tags.append("탄력 부족 횡보")
            reasons.append("20거래일 내 방향성 없이 박스권 횡보 만료")

    return tags[:3], " · ".join(reasons[:2]) + "."


RULE_DEFS = [
    ("vol_breakout", "거래량 동반(1.3배↑)", lambda f: f["entry_vr"] >= 1.3),
    ("vol_dry", "거래량 부진(0.8배↓)", lambda f: f["entry_vr"] < 0.8),
    ("aligned", "20·60일선 정배열", lambda f: f["aligned"]),
    ("reverse_align", "20·60일선 역배열", lambda f: f["reverse_align"]),
    ("mid_band_weak", "20일선 부근 약수급", lambda f: 0.0 <= f["dev20"] < 6.0 and f["entry_vr"] < 1.2),
    ("momentum_up", "5일 +8%↑ 모멘텀", lambda f: f["ret5"] >= 8.0),
    ("overheat", "과열 구간(이격12%↑/RSI72↑)", lambda f: f["dev20"] >= 12.0 or f["rsi"] >= 72.0),
    ("tight_stop", "타이트 손절(-4.5% 이내)", lambda f: f["stop_pct"] > -4.5),
]


def analyze_and_learn(conn, log=print):
    """모든 채점 완료 추천의 원인을 분석·기록하고, 학습 규칙을 meta['review_rules']에 저장."""
    ensure_columns(conn)
    cur = conn.cursor()

    idx_rows = cur.execute(
        "SELECT date, close FROM index_bars WHERE code='KOSPI' ORDER BY date"
    ).fetchall()
    idx_map = {d: float(c) for d, c in idx_rows if c}

    rows = cur.execute("""
        SELECT id, code, rec_date, resolved_date, status, source, score, mlp_prob,
               rec_price, target_price, stop_price, max_ret, min_ret, final_ret, vol_ratio
        FROM recommendation_history
        WHERE status IN ('hit_target', 'hit_stop', 'expired')
    """).fetchall()

    feat_samples = []
    hit_tag_stats = {}
    stop_tag_stats = {}
    updates = []

    for r in rows:
        (rid, code, rd, resd, st, src, sc, mlp, rp, tp, sp, mx, mn, fn, vr) = r
        bars_desc = cur.execute(
            "SELECT date,open,high,low,close,volume FROM bars "
            "WHERE code=? AND date<=? ORDER BY date DESC LIMIT 65",
            (code, rd or "9999-99-99"),
        ).fetchall()
        feat = _entry_features(bars_desc, rp, tp, sp)
        mkt_ret = None
        if rd in idx_map and resd in idx_map and idx_map[rd] > 0:
            mkt_ret = (idx_map[resd] / idx_map[rd] - 1.0) * 100.0

        tags, summary = _classify_cause(st, feat, mkt_ret, vr, mlp, sc, mx, mn, fn)
        updates.append((json.dumps(tags, ensure_ascii=False), summary, rid))

        ret_v = fn if fn is not None else (mx if st == "hit_target" else mn)
        if st == "hit_target":
            for t in tags:
                d = hit_tag_stats.setdefault(t, {"tag": t, "count": 0, "rets": []})
                d["count"] += 1
                if ret_v is not None:
                    d["rets"].append(float(ret_v))
        elif st == "hit_stop":
            for t in tags:
                d = stop_tag_stats.setdefault(t, {"tag": t, "count": 0, "rets": []})
                d["count"] += 1
                if ret_v is not None:
                    d["rets"].append(float(ret_v))

        if feat and st in ("hit_target", "hit_stop"):
            feat_samples.append((st == "hit_target", feat))

    if updates:
        cur.executemany(
            "UPDATE recommendation_history SET cause_tags=?, cause_summary=? WHERE id=?",
            updates,
        )

    # 조건별 적중률 계산 + 베이즈 평활 가감점 산출
    n_feat = len(feat_samples)
    base_wr = (sum(1 for w, _ in feat_samples if w) / n_feat) if n_feat else 0.5
    learned_rules = []
    if n_feat >= 15:
        prior = 10.0
        for key, label, pred in RULE_DEFS:
            sub = [w for w, f in feat_samples if pred(f)]
            n = len(sub)
            if n < 6:
                continue
            wins = sum(1 for w in sub if w)
            raw_wr = wins / n
            smoothed_wr = (wins + prior * base_wr) / (n + prior)
            delta = round(max(-6.0, min(5.0, (smoothed_wr - base_wr) * 35.0)), 1)
            if n >= 8 and abs(delta) >= 1.5:
                learned_rules.append({
                    "key": key,
                    "label": label,
                    "n": n,
                    "wins": wins,
                    "win_rate": round(raw_wr * 100.0, 1),
                    "delta": delta,
                    "kind": "boost" if delta > 0 else "penalty",
                })
        learned_rules.sort(key=lambda x: abs(x["delta"]), reverse=True)

    def _pack_tags(mp):
        total = sum(v["count"] for v in mp.values()) or 1
        out = []
        for v in sorted(mp.values(), key=lambda x: x["count"], reverse=True)[:4]:
            avg_r = round(sum(v["rets"]) / len(v["rets"]), 1) if v["rets"] else None
            out.append({
                "tag": v["tag"],
                "count": v["count"],
                "pct": round(v["count"] / total * 100.0, 1),
                "avg_ret": avg_r,
            })
        return out

    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total_resolved": len(rows),
        "analyzed_n": n_feat,
        "base_wr": round(base_wr * 100.0, 1),
        "hit_causes": _pack_tags(hit_tag_stats),
        "stop_causes": _pack_tags(stop_tag_stats),
        "rules": learned_rules,
    }
    cur.execute(
        "INSERT OR REPLACE INTO meta(k, v) VALUES ('review_rules', ?)",
        (json.dumps(payload, ensure_ascii=False),),
    )
    conn.commit()
    if log:
        log("    원인 분석 완료: 총 %d건(지표 분석 %d건, 기준 적중률 %.1f%%) · 학습 규칙 %d개" % (
            len(rows), n_feat, payload["base_wr"], len(learned_rules)))
    return payload


def load_rules(conn):
    try:
        row = conn.execute("SELECT v FROM meta WHERE k='review_rules'").fetchone()
        return json.loads(row[0]) if (row and row[0]) else None
    except Exception:                                       # noqa: BLE001
        return None


def apply_rules(bars, stop_price, close, rules_pack):
    """현재 종목 일봉·손절폭에 학습된 review_rules를 적용해 (delta_sum, matched_notes) 반환."""
    if not rules_pack or not rules_pack.get("rules") or not bars or len(bars) < 20:
        return 0.0, []
    bars_desc = [(b.get("d"), b.get("o"), b.get("h"), b.get("l"), b.get("c"), b.get("v"))
                 for b in reversed(bars[-65:])]
    feat = _entry_features(bars_desc, close, None, stop_price)
    if not feat:
        return 0.0, []
    pred_map = {k: fn for k, _, fn in RULE_DEFS}
    delta_sum = 0.0
    notes = []
    for r in rules_pack["rules"]:
        fn = pred_map.get(r["key"])
        if fn and fn(feat):
            d = float(r["delta"])
            delta_sum += d
            notes.append({
                "key": r["key"],
                "label": r["label"],
                "win_rate": r["win_rate"],
                "delta": d,
                "kind": r["kind"],
            })
    delta_sum = round(max(-6.0, min(5.0, delta_sum)), 1)
    return delta_sum, notes
