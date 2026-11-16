"""Real browser/API checks; no formal correction journals are written."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def run(base, output):
    with urlopen(base+'/api/maps/270-m1/rounds/2/enrichment', timeout=60) as response:
        data = json.load(response)
    rows = data['omen_smokes']['rows']
    item = next(r for r in rows if r['estimate'] and r['evidence'])
    href = f"{base}/?view=replay&map=270-m1&round=2&omen_smoke={item['cast_id']}"
    checks = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel='msedge')
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        errors = []; page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(href, wait_until='domcontentloaded', timeout=60000)
        panel = page.get_by_role('region', name='Omen 施放与烟位')
        expect(panel).to_be_visible(timeout=60000)
        expect(panel.locator('.ve-omen-detail')).to_have_attribute('data-cast-id', item['cast_id'])
        slider = page.get_by_label('回合时间游标', exact=True)
        marker = page.locator(f'.ve-omen-estimates [data-cast-id="{item["cast_id"]}"]')
        def seek(ms):
            # Native range sanitization can differ by a floating-point epsilon
            # with a negative min; Playwright.fill rejects that valid value.
            slider.evaluate("(el,value)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,value);el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}));}", f'{ms/1000:.2f}')
            assert abs(float(slider.input_value())-ms/1000) < .011
        seek(item['estimate']['start_ms']-20); expect(marker).to_have_count(0)
        seek(item['estimate']['start_ms']+20); expect(marker).to_have_count(1)
        seek(item['estimate']['end_ms']-20); expect(marker).to_have_count(1)
        seek(item['estimate']['end_ms']+20); expect(marker).to_have_count(0)
        checks.append('half-open estimated lifecycle drives replay centre')
        seek(item['estimate']['start_ms']+100)
        checkbox = panel.get_by_role('checkbox', name='估算 Omen 烟位', exact=True)
        checkbox.uncheck(); expect(marker).to_have_count(0)
        checkbox.check(); expect(marker).to_have_count(1)
        low = next((r for r in rows if r['estimate'] and r['confidence'] == 'low'), None)
        if low:
            seek(low['estimate']['start_ms']+20)
            low_marker = page.locator(f'.ve-omen-estimates [data-cast-id="{low["cast_id"]}"]')
            expect(low_marker).to_have_count(1)
            panel.get_by_role('checkbox', name='显示低置信归属').uncheck()
            expect(low_marker).to_have_count(0)
            panel.get_by_role('checkbox', name='显示低置信归属').check()
            checks.append('low confidence filter')
        with page.expect_download() as downloaded:
            panel.get_by_role('button', name='导出本回合 Omen JSON').click()
        exported = json.loads(Path(downloaded.value.path()).read_text(encoding='utf-8'))
        assert exported['rows'] == rows
        checks.append('download exactly matches live API')
        panel.get_by_role('button', name='烟位证据 1 ·', exact=False).click()
        page.wait_for_function("ms=>{const v=document.querySelector('.ve-omen-detail video');return v&&v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-ms/1000)<.04}", arg=item['evidence'][0]['video_ms'], timeout=60000)
        checks.append('evidence seeks actual native video')
        page.reload(wait_until='domcontentloaded')
        expect(panel.locator('.ve-omen-detail')).to_have_attribute('data-cast-id', item['cast_id'], timeout=60000)
        output.parent.mkdir(parents=True, exist_ok=True)
        for theme in ('light', 'dark'):
            page.get_by_label('颜色主题', exact=True).select_option(theme)
            for width in (1440, 390):
                page.set_viewport_size({'width': width, 'height': 1000})
                panel.scroll_into_view_if_needed()
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
                panel.screenshot(path=str(output.with_name(f'omen-{theme}-{width}.png')))
                checks.append(f'{theme} {width}px')
        page.get_by_role('button', name='第 3 回合，', exact=False).click()
        expect(page.locator('.ve-omen-detail')).to_have_count(0)
        checks.append('round switch clears previous selection')
        with urlopen(base+'/api/maps/270-m1/rounds/1/enrichment', timeout=60) as response:
            low_data = json.load(response)
        low = next(r for r in low_data['omen_smokes']['rows'] if r['confidence']=='low' and r['estimate'] and r['estimate']['start_ms'] > 1000)
        page.goto(f"{base}/?view=replay&map=270-m1&round=1", wait_until='domcontentloaded')
        expect(panel).to_be_visible(timeout=60000)
        seek(low['estimate']['start_ms']+20)
        low_marker = page.locator(f'.ve-omen-estimates [data-cast-id="{low["cast_id"]}"]')
        expect(low_marker).to_have_count(1)
        panel.get_by_role('checkbox', name='显示低置信归属').uncheck()
        expect(low_marker).to_have_count(0)
        panel.get_by_role('checkbox', name='显示低置信归属').check()
        expect(low_marker).to_have_count(1)
        low_marker.click()
        expect(panel.locator('.ve-omen-detail')).to_have_attribute('data-cast-id', low['cast_id'])
        page.wait_for_function("id=>new URL(location.href).searchParams.get('omen_smoke')===id", arg=low['cast_id'])
        seek(low['estimate']['start_ms']+1000)
        page.reload(wait_until='domcontentloaded')
        expect(panel.locator('.ve-omen-detail')).to_have_attribute('data-cast-id', low['cast_id'], timeout=60000)
        checks.append('actual low-confidence marker filters and opens persistent cast detail')
        gap_case = None
        for candidate in low_data['omen_smokes']['rows']:
            if not candidate['estimate']:
                continue
            spans = sorted((min(s['action_ms'] for s in o['samples']), max(s['action_ms'] for s in o['samples']))
                for o in low_data.get('smoke_position_candidates', [])
                if o['id'] in candidate['observation_ids'] and o['samples'])
            if not spans:
                continue
            end = spans[0][1]
            for start, stop in spans[1:]:
                middle = (end+start)/2
                if start-end > 500 and candidate['estimate']['start_ms'] < middle < min(candidate['estimate']['end_ms'], low_data['action_end_ms']):
                    gap_case = candidate, middle
                    break
                end = max(end, stop)
            if gap_case:
                break
        assert gap_case, 'Need a real fragmented observation to exercise gap display'
        candidate, middle = gap_case
        seek(middle)
        expect(page.locator(f'.ve-omen-estimates [data-cast-id="{candidate["cast_id"]}"]')).to_have_count(1)
        checks.append('estimated centre remains visible during actual observation-fragment gap')
        assert not errors, errors
        output.write_text(json.dumps({'checks': checks, 'page_errors': errors, 'manual_writes': False}, ensure_ascii=False, indent=2), encoding='utf-8')
        browser.close()
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--base', default='http://127.0.0.1:5173')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(run(args.base, args.output), ensure_ascii=False))
