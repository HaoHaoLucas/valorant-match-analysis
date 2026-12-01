"""Render analysis polygon boundaries over local minimaps for visual review."""
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/design/event-screenshots"
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT / "src/team_analysis/regions/polygons.json").read_text(encoding="utf-8"))

GROUP_COLORS = {
    "A": (255, 110, 90),
    "B": (80, 195, 255),
    "C": (195, 130, 255),
    "Mid": (255, 215, 85),
    "Defender Side": (95, 230, 155),
    "Attacker Side": (255, 155, 210),
}


def _load_font(candidates, size):
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _contains(pt, poly):
    x, y = pt
    inside = False
    for i, (ax, ay) in enumerate(poly):
        bx, by = poly[i - 1]
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def _label_anchor(poly):
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    if _contains((cx, cy), poly):
        return cx, cy
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    best = (cx, cy)
    best_d = -1.0
    for ix in range(1, 10):
        for iy in range(1, 10):
            px = min(xs) + (max(xs) - min(xs)) * ix / 10
            py = min(ys) + (max(ys) - min(ys)) * iy / 10
            if _contains((px, py), poly):
                d = min(math.hypot(px - p[0], py - p[1]) for p in poly)
                if d > best_d:
                    best_d = d
                    best = (px, py)
    return best


font_zh = _load_font(["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arial.ttf"], 12)
font_en = _load_font(["C:/Windows/Fonts/arial.ttf"], 10)
font_title = _load_font(["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"], 14)

sheet = Image.new("RGB", (1800, 780), "#171615")
sheet_draw = ImageDraw.Draw(sheet)

for i, (name, m) in enumerate(data["maps"].items()):
    im = Image.open(ROOT / f"web/public/minimaps/{name}.png").convert("RGBA").resize((720, 720))
    overlay = Image.new("RGBA", (720, 720), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for r in m["regions"]:
        color = GROUP_COLORS.get(r["group"], (93, 229, 173))
        pts = [(x * 7.2, y * 7.2) for x, y in r["polygon"]]
        draw.polygon(pts, fill=(*color, 44), outline=(*color, 225))
        for k in range(len(pts)):
            draw.line([pts[k], pts[(k + 1) % len(pts)]], fill=(*color, 225), width=2)
    for r in m["sites"]:
        pts = [(x * 7.2, y * 7.2) for x, y in r["polygon"]]
        for k in range(len(pts)):
            draw.line([pts[k], pts[(k + 1) % len(pts)]], fill=(255, 136, 102, 235), width=2)
    for r in m["regions"]:
        ax, ay = _label_anchor(r["polygon"])
        tx, ty = ax * 7.2, ay * 7.2
        draw.text((tx, ty - 6), r["name"], font=font_zh, fill=(255, 255, 255, 255), anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, 255))
        draw.text((tx, ty + 6), r["original_name"], font=font_en, fill=(235, 242, 200, 235), anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, 255))
    rendered = Image.alpha_composite(im, overlay).convert("RGB")
    rendered.save(OUT / f"regions-{name}.png")
    sheet.paste(rendered.resize((360, 360)), (i % 5 * 360, i // 5 * 390 + 25))
    sheet_draw.text((i % 5 * 360 + 10, i // 5 * 390 + 5), name, font=font_title, fill="white")

sheet.save(OUT / "regions-all.png")
