# -*- coding: utf-8 -*-
"""PWA/앱 아이콘 생성 (192, 512, 안드로이드 mipmap).

    python3 tools/make_icons.py

디자인: 어두운 남색 배경(#0b0f17) 위에 금색 상승 캔들 3개 + 우상향 추세선.
"""
import os
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BG_TOP = (11, 15, 23)
BG_BOT = (18, 24, 38)
GOLD = (224, 180, 100)
GOLD_SOFT = (154, 116, 32)
UP = (251, 77, 109)
GRID = (32, 37, 46)


def rounded_icon(size):
    S = size
    img = Image.new("RGB", (S, S), BG_TOP)
    d = ImageDraw.Draw(img)
    # 세로 그라데이션 배경
    for y in range(S):
        t = y / max(1, S - 1)
        c = tuple(int(BG_TOP[i] + (BG_BOT[i] - BG_TOP[i]) * t) for i in range(3))
        d.line([(0, y), (S, y)], fill=c)

    # 은은한 그리드
    step = S // 8
    for x in range(step, S, step):
        d.line([(x, 0), (x, S)], fill=GRID)
    for y in range(step, S, step):
        d.line([(0, y), (S, y)], fill=GRID)

    # 캔들 3개 (상승)
    def candle(cx, body_top, body_bot, half_w, wick_top, wick_bot, color):
        d.line([(cx, wick_top), (cx, wick_bot)], fill=color, width=max(2, S // 90))
        d.rounded_rectangle([cx - half_w, body_top, cx + half_w, body_bot],
                            radius=max(2, S // 90), fill=color)

    u = S / 512.0
    candle(int(150 * u), int(300 * u), int(392 * u), int(26 * u), int(270 * u), int(420 * u), GOLD_SOFT)
    candle(int(256 * u), int(246 * u), int(340 * u), int(26 * u), int(214 * u), int(372 * u), GOLD)
    candle(int(362 * u), int(176 * u), int(272 * u), int(26 * u), int(146 * u), int(304 * u), UP)

    # 우상향 추세선 + 화살촉
    pts = [(int(92 * u), int(338 * u)), (int(196 * u), int(286 * u)),
           (int(300 * u), int(232 * u)), (int(420 * u), int(150 * u))]
    w = max(3, int(S * 0.026))
    d.line(pts, fill=GOLD, width=w, joint="curve")
    ax, ay = pts[-1]
    d.polygon([(ax, ay), (ax - int(46 * u), ay + int(6 * u)),
               (ax - int(8 * u), ay + int(48 * u))], fill=GOLD)

    # 모서리 라운딩 (안드로이드/PWA 공통)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22), fill=255)
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    return out


def main():
    for size in (192, 512):
        rounded_icon(size).save(os.path.join(HERE, "icon-%d.png" % size))
        print("icon-%d.png" % size)

    # 안드로이드 런처 아이콘: 투명 모서리가 잘리지 않도록 배경을 꽉 채운 사각형 사용
    densities = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
    for name, px in densities.items():
        d = os.path.join(HERE, "android", "app", "src", "main", "res", "mipmap-" + name)
        os.makedirs(d, exist_ok=True)
        flat = Image.new("RGB", (px, px), BG_TOP)
        ic = rounded_icon(px * 4).resize((px, px), Image.LANCZOS)
        flat.paste(ic, (0, 0), ic)
        flat.save(os.path.join(d, "ic_launcher.png"))
        print("mipmap-%s/ic_launcher.png" % name)


if __name__ == "__main__":
    main()
