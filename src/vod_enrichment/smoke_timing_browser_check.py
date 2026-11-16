"""Browser QA; optional save/undo appends and reverts an unchanged review."""
import argparse
import json
from playwright.sync_api import sync_playwright, expect
from .store import ROOT, atomic_json
from .storage import cache_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save-undo', action='store_true')
    parser.add_argument('--round', dest='round_num', type=int, default=2, choices=range(1, 29))
    args = parser.parse_args()
    base_endpoint = f'/api/maps/270-m1/rounds/{args.round_num}/enrichment'
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        response = page.request.get('http://127.0.0.1:8001' + base_endpoint, timeout=60000)
        assert response.ok
        data = response.json()
        item = next(u for u in data['utility_instances'] if u.get('ability_id') == 'dark-cover' and u.get('source_active_spans'))
        at = item['geometry_frames'][0]['action_ms'] / 1000
        url = f'http://127.0.0.1:5173/?view=replay&map=270-m1&round={args.round_num}&event_t={at}&utility={item["id"]}'
        page.goto(url, wait_until='networkidle', timeout=60000)
        panel = page.get_by_role('region', name='技能与大招补充数据')
        expect(panel).to_be_visible(timeout=30000)
        detail = panel.get_by_role('region', name='烟机制与生效时间')
        expect(detail).to_be_visible()
        expect(detail).to_contain_text('已有原视频生效片段')
        expect(detail).to_contain_text('助手视觉复核')
        panel.locator('details.ve-smoke-timing > summary').click()
        ledger = panel.locator('details.ve-smoke-timing')
        expect(ledger).to_contain_text('Viper')
        expect(ledger).to_contain_text('缺少可靠烟位')
        ledger.get_by_role('button', name='定位施放线索视频').first.click()
        expect(ledger.locator('video')).to_be_visible()
        page.wait_for_function("()=>{const v=document.querySelector('details.ve-smoke-timing video');return v&&v.readyState>=2&&!v.seeking}")
        ledger.locator('video').evaluate('(v)=>v.pause()')
        detail.get_by_role('button', name='查看烟位证据').click()
        evidence = item['evidence'][0]
        page.wait_for_function('''ms=>{const v=document.querySelector('.ve-evidence video');
          return v && v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-ms/1000)<.05}''',
                              arg=evidence['video_ms'], timeout=30000)
        video = panel.locator('.ve-evidence video')
        assert video.evaluate('(v)=>v.videoWidth===1920 && v.error===null')
        detail.get_by_role('button', name='生效片段起点证据').first.click()
        span = item['source_active_spans'][0]
        page.wait_for_function('''ms=>{const v=document.querySelector('.ve-evidence video');
          return v && v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-ms/1000)<.05}''',
                              arg=span['video_start_ms'], timeout=30000)
        save_undo = False
        boundaries = [e for e in item.get('lifecycle_events', []) if e['kind'] in {'activation_start', 'activation_end'}]
        for event in boundaries:
            block = detail.get_by_role('article', name='实测遮挡边界').filter(
                has_text='开始遮挡' if event['kind']=='activation_start' else '结束遮挡').first
            expect(block).to_contain_text('行动时间范围')
            for index, label in enumerate(('边界前原始帧', '边界后原始帧')):
                block.get_by_role('button', name=label).click()
                page.wait_for_function('''ms=>{const v=document.querySelector('.ve-evidence video');
                  return v && v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-ms/1000)<.05}''',
                                      arg=event['evidence'][index]['video_ms'], timeout=30000)
        if args.save_undo:
            panel.locator('details.ve-review-disclosure > summary').click()
            editor = page.get_by_role('region', name='标注编辑工作区')
            note = 'Browser integration QA: save unchanged source review, then undo; no new visual reference.'
            editor.get_by_label('复核依据', exact=True).fill(note)
            saved_revision = None
            endpoint = base_endpoint + '/corrections'
            try:
                with page.expect_response(lambda r: endpoint in r.url and r.request.method == 'POST', timeout=60000) as pending:
                    editor.get_by_role('button', name='保存修正', exact=True).click()
                response = pending.value
                assert response.ok, response.text()
                saved = response.json(); saved_revision = saved['revision']
                actual = next(u for u in saved['utility_instances'] if u['id'] == item['id'])
                assert actual['source_active_spans'] == item['source_active_spans']
                assert actual['lifecycle_events'] == item['lifecycle_events']
                editor.locator('details > summary').filter(has_text='修正历史').click()
                history = editor.locator('.ve-history').filter(has_text=f'#{saved_revision} · {note}')
                with page.expect_response(lambda r: endpoint in r.url and r.request.method == 'POST', timeout=60000) as pending:
                    history.get_by_role('button', name='撤销这次修正').click()
                response = pending.value
                assert response.ok, response.text()
                reverted = response.json()
                actual = next(u for u in reverted['utility_instances'] if u['id'] == item['id'])
                assert actual == item, 'Save/undo changed the effective source review'
                saved_revision = None; save_undo = True
            finally:
                # A failed UI assertion must not leave the QA upsert applied.
                if saved_revision is not None:
                    current = page.request.get('http://127.0.0.1:8001' + base_endpoint).json()
                    already = any(h.get('operation') == 'revert' and h.get('revert_revision') == saved_revision for h in current['history'])
                    if not already:
                        restored = page.request.post('http://127.0.0.1:8001' + endpoint, data={
                            'expected_revision': current['revision'], 'generation': current['generation'],
                            'operation': 'revert', 'revert_revision': saved_revision, 'note': 'Restore failed browser QA unchanged upsert'})
                        assert restored.ok, restored.text()
            panel.locator('details.ve-review-disclosure > summary').click()
        screenshots = []
        directory = cache_root(ROOT).parent / 'qa'
        directory.mkdir(parents=True, exist_ok=True)
        for theme in ('light', 'dark'):
            page.get_by_role('combobox', name='颜色主题').select_option(theme)
            for width in (1440, 390):
                page.set_viewport_size({'width': width, 'height': 1000 if width == 1440 else 844})
                assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
                path = directory / f'smoke-timing-r{args.round_num}-{theme}-{width}.png'
                detail.screenshot(path=str(path)); screenshots.append(str(path))
        page.reload(wait_until='networkidle')
        expect(page.get_by_role('region', name='烟机制与生效时间')).to_be_visible()
        assert not errors, errors
        result = {'real_api': True, 'ledger_visible': True, 'reviewed_source_span_visible': True,
                  'reviewed_span_video_seek': True,
                  'native_video_seek': True, 'deep_link_refresh': True, 'themes_and_widths': True,
                  'errors': errors, 'screenshots': screenshots, 'save_undo_verified': save_undo,
                  'round_num': args.round_num, 'native_boundaries_checked': len(boundaries),
                  'manual_records_written': args.save_undo, 'effective_review_changed': False}
        atomic_json(directory / f'smoke-timing-browser-r{args.round_num}.json', result)
        print(json.dumps(result)); browser.close()


if __name__ == '__main__':
    main()
