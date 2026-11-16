"""Render analysis polygon boundaries over local minimaps for visual review."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/design/event-screenshots'
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT/'src/team_analysis/regions/polygons.json').read_text())
font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 13)
sheet = Image.new('RGB',(1800,780),'#171615')
for i,(name,m) in enumerate(data['maps'].items()):
    im=Image.open(ROOT/f'web/public/minimaps/{name}.png').convert('RGB').resize((720,720))
    draw=ImageDraw.Draw(im)
    for r in m['regions']:
        pts=[(x*7.2,y*7.2) for x,y in r['polygon']]
        draw.polygon(pts,outline='#5de5ad',width=2)
        draw.text(pts[0],r['original_name'],font=font,fill='#fff89f',stroke_width=1,stroke_fill='black')
    for r in m['sites']:
        pts=[(x*7.2,y*7.2) for x,y in r['polygon']]
        draw.polygon(pts,outline='#ff8866',width=3)
        draw.text(pts[0],r['id'],font=font,fill='white')
    im.save(OUT/f'regions-{name}.png')
    sheet.paste(im.resize((360,360)),(i%5*360,i//5*390+25))
    ImageDraw.Draw(sheet).text((i%5*360+10,i//5*390+5),name,font=font,fill='white')
sheet.save(OUT/'regions-all.png')
