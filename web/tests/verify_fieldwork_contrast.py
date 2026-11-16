"""Check semantic text and focus colors, not a complete accessibility audit."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

def luminance(color):
    rgb = [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]
    linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb]
    return sum(v * w for v, w in zip(linear, (.2126, .7152, .0722)))

def contrast(a, b):
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + .05) / (lo + .05)

results = []
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto('http://127.0.0.1:5174/')
    for theme in ('light', 'dark'):
        page.get_by_label('颜色主题').select_option(theme)
        tokens = page.evaluate('''() => {
          const s = getComputedStyle(document.documentElement);
          return Object.fromEntries(['text-0','text-1','text-2','bg-0','bg-1','bg-2','brand','primary-foreground'].map(k => [k,s.getPropertyValue('--'+k).trim()]));
        }''')
        for fg in ('text-0', 'text-1', 'text-2'):
            for bg in ('bg-0', 'bg-1', 'bg-2'):
                ratio = contrast(tokens[fg], tokens[bg])
                results.append(dict(theme=theme, foreground=fg, background=bg, ratio=round(ratio, 2)))
                assert ratio >= 4.5, results[-1]
        assert contrast(tokens['brand'], tokens['primary-foreground']) >= 4.5
        assert contrast(tokens['brand'], tokens['bg-1']) >= 3
    browser.close()
out = Path(__file__).resolve().parents[2] / 'docs/design/applied-screenshots/contrast.json'
out.write_text(json.dumps(results, indent=2), encoding='utf-8')
print('Semantic text, primary button and focus color contrast passed')
