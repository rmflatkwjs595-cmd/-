# -*- coding: utf-8 -*-
"""PWA/앱 아이콘 생성 (192, 512, 안드로이드 mipmap + adaptive icon).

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


def _art(d, S, scale=1.0, offset=(0.0, 0.0)):
    """캔들 3개 + 우상향 추세선을 S 기준 좌표로 그린다(scale·offset으로 축소 이동)."""
    u = S / 512.0 * scale
    ox, oy = offset

    def X(v):
        return ox + v * u

    def Y(v):
        return oy + v * u

    def candle(cx, body_top, body_bot, half_w, wick_top, wick_bot, color):
        d.line([(X(cx), Y(wick_top)), (X(cx), Y(wick_bot))], fill=color, width=max(2, int(S / 90 * scale)))
        d.rounded_rectangle([X(cx - half_w), Y(body_top), X(cx + half_w), Y(body_bot)],
                            radius=max(2, int(S / 90 * scale)), fill=color)

    candle(150, 300, 392, 26, 270, 420, GOLD_SOFT)
    candle(256, 246, 340, 26, 214, 372, GOLD)
    candle(362, 176, 272, 26, 146, 304, UP)

    pts = [(X(92), Y(338)), (X(196), Y(286)), (X(300), Y(232)), (X(420), Y(150))]
    w = max(3, int(S * 0.026 * scale))
    d.line(pts, fill=GOLD, width=w, joint="curve")
    ax, ay = pts[-1]
    d.polygon([(ax, ay), (ax - 46 * u, ay + 6 * u), (ax - 8 * u, ay + 48 * u)], fill=GOLD)


def rounded_icon(size):
    S = size
    img = Image.new("RGB", (S, S), BG_TOP)
    d = ImageDraw.Draw(img)
    for y in range(S):
        t = y / max(1, S - 1)
        c = tuple(int(BG_TOP[i] + (BG_BOT[i] - BG_TOP[i]) * t) for i in range(3))
        d.line([(0, y), (S, y)], fill=c)

    step = S // 8
    for x in range(step, S, step):
        d.line([(x, 0), (x, S)], fill=GRID)
    for y in range(step, S, step):
        d.line([(0, y), (S, y)], fill=GRID)

    _art(d, S)

    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22), fill=255)
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    return out


def adaptive_foreground(size):
    """adaptive 아이콘 전경: 투명 배경 + 안전 영역(108dp 중 66dp)에 맞춘 아트."""
    S = size
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    art_px = S * 0.66
    off = (S - art_px) / 2.0
    _art(d, S, scale=art_px / S, offset=(off, off))
    return img


ADAPTIVE_XML = """<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/ic_launcher_background" />
    <foreground android:drawable="@mipmap/ic_launcher_foreground" />
</adaptive-icon>
"""

COLORS_XML = """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <color name="ic_launcher_background">#0b0f17</color>
</resources>
"""


def main():
    for size in (192, 512):
        rounded_icon(size).save(os.path.join(HERE, "icon-%d.png" % size))
        print("icon-%d.png" % size)

    densities = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
    fg_densities = {"mdpi": 108, "hdpi": 162, "xhdpi": 216, "xxhdpi": 324, "xxxhdpi": 432}
    for name, px in densities.items():
        d = os.path.join(HERE, "android", "app", "src", "main", "res", "mipmap-" + name)
        os.makedirs(d, exist_ok=True)
        flat = Image.new("RGB", (px, px), BG_TOP)
        ic = rounded_icon(px * 4).resize((px, px), Image.LANCZOS)
        flat.paste(ic, (0, 0), ic)
        flat.save(os.path.join(d, "ic_launcher.png"))
        print("mipmap-%s/ic_launcher.png" % name)

    for name, px in fg_densities.items():
        d = os.path.join(HERE, "android", "app", "src", "main", "res", "mipmap-" + name)
        os.makedirs(d, exist_ok=True)
        adaptive_foreground(px).save(os.path.join(d, "ic_launcher_foreground.png"))
        print("mipmap-%s/ic_launcher_foreground.png" % name)

    res = os.path.join(HERE, "android", "app", "src", "main", "res")
    anydpi = os.path.join(res, "mipmap-anydpi-v26")
    os.makedirs(anydpi, exist_ok=True)
    with open(os.path.join(anydpi, "ic_launcher.xml"), "w", encoding="utf-8") as f:
        f.write(ADAPTIVE_XML)
    with open(os.path.join(res, "values", "colors.xml"), "w", encoding="utf-8") as f:
        f.write(COLORS_XML)
    print("mipmap-anydpi-v26/ic_launcher.xml, values/colors.xml")


if __name__ == "__main__":
    main()
