"""Browser integration on an isolated fixture; never labels real data as human truth.

Uses a real pilot VOD with synthetic lifecycle windows to exercise rendering,
queue paging, correction save/undo, and the blind-reference submission gate.
"""
from __future__ import annotations

import copy
import argparse
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright, expect

from src.api.enrichment import router
from . import references, review_queue, store
from .storage import cache_root
from .utility_lifecycle import compile_lifecycle


def main(base_url='http://127.0.0.1:5173', channel=None):
    original_root = store.ROOT
    base, _ = store.load('270-m1', 2)
    assert base
    base = copy.deepcopy(base)
    item = next((u for u in base['utility_instances'] if u['category'] == 'smoke'
                 and u.get('player_id') and u.get('ability_id') and u.get('geometry_frames')
                 and (u.get('attribution') or {}).get('status') in ('inferred', 'reviewed')), None)
    assert item is not None, 'Browser fixture requires an attributed smoke with source geometry'
    frame = item['geometry_frames'][0]
    start = frame['action_ms']
    end = frame['valid_until_ms']
    mid = (start + end) / 2
    quality = dict(status='candidate', method='observed', score=.5, time_error_ms=1500,
                   spatial_error_percent=None, reason='Synthetic browser integration fixture')
    item['possible_active_intervals'] = [{'start_ms': start, 'end_ms': end}]
    item['active_intervals'] = [{'start_ms': mid, 'end_ms': end}]
    item['lifecycle_quality'] = quality
    item['lifecycle_events'] = [{'id': 'qa-first-visible', 'kind': 'first_seen',
        'window': {'earliest_ms': None, 'latest_ms': start}, 'alignment_error_ms': 1500,
        'observation_error_ms': 16.683, 'evidence': [frame['evidence']], 'quality': quality}]
    base['generation'] = 'synthetic-browser-lifecycle-fixture'
    original_load, original_append = store.load, store.append_correction
    with tempfile.TemporaryDirectory(prefix='vlr-utility-browser-') as temporary:
        scratch = Path(temporary)
        store.atomic_json(store.round_dir('270-m1', 2, scratch) / 'automatic.json', base)
        review_queue.write_index(base, 0, scratch)
        references.create_source({'reference_id': 'qa-blind-source', 'map_id': '270-m1', 'round_num': 2,
            'category': 'smoke', 'source_version': 'qa-v1', 'evidence': [frame['evidence']],
            'video_window_ms': {'earliest_ms': frame['evidence']['video_ms'] - 1000,
                                'latest_ms': frame['evidence']['video_ms'] + 1000}}, scratch)
        store.ROOT = scratch
        store.load = lambda mid, rn: original_load(mid, rn, scratch)
        store.append_correction = lambda mid, rn, change: original_append(mid, rn, change, scratch)
        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        loaded = client.get('/api/maps/270-m1/rounds/2/enrichment').json()
        current_item = next(row for row in loaded['utility_instances'] if row['id'] == item['id'])
        segment = next(s for s in loaded['alignment'] if s['kind'] == 'live'
                       and s['video_start_ms'] <= frame['evidence']['video_ms'] < s['video_end_ms'])
        source_start = max(segment['video_start_ms'] + 2000, min(frame['evidence']['video_ms'], segment['video_end_ms'] - 12000))
        source_end = source_start + 8000
        assert source_end + 40 < segment['video_end_ms'], 'Fixture needs continuous source footage'
        def ev(pts):
            return {**frame['evidence'], 'video_ms': pts, 'frame_ms': 1000 / 60}
        def boundary(identifier, kind, before, after):
            return {'id': identifier, 'kind': kind, 'before': ev(before), 'after': ev(after),
                    'before_obstruction': kind == 'activation_end', 'after_obstruction': kind == 'activation_start',
                    'reference_id': identifier, 'note': 'Synthetic browser fixture, excluded from accuracy acceptance'}
        proposal = compile_lifecycle(current_item, loaded['alignment'], {
            'map_id': '270-m1', 'round_num': 2, 'record_id': item['id'],
            'alignment_version': store.digest(loaded['alignment']), 'source_asset_id': frame['evidence']['asset_id'],
            'reviewer': 'browser-fixture', 'reviewer_type': 'assistant_visual_review',
            'note': 'Synthetic compiler fixture for browser integration only',
            'boundaries': [boundary('qa-proposal-open', 'activation_start', source_start - 20, source_start),
                           boundary('qa-proposal-close', 'activation_end', source_end, source_end + 20)],
            'observed_spans': [{'video_start_ms': source_start, 'video_end_ms': source_end, 'state': 'obstructing',
                'continuous': True, 'evidence': [ev(source_start), ev(source_end)], 'reference_id': 'qa-span',
                'note': 'Synthetic continuous interval for testing, not real annotation'}],
        })
        proposal.update(map_id='270-m1', round_num=2, record_id=item['id'],
                        submit_to='/api/maps/270-m1/rounds/2/enrichment/corrections')
        proposal['correction'] = {'operation': 'upsert', 'collection': 'utility_instances', 'record_id': item['id'],
            'record': copy.deepcopy(proposal['record']), 'generation': loaded['generation'],
            'expected_revision': loaded['revision'], 'note': 'Synthetic lifecycle proposal import / save / undo check'}
        opening = next(event for event in proposal['record']['lifecycle_events'] if event['kind'] == 'activation_start')
        opening_id = opening['id']
        queue_probe = review_queue.query(root=scratch, status='pending', offset=0, limit=10)
        result = {'fixture': 'synthetic lifecycle with real source video; not an accuracy test', 'source_utility_id': item['id']}
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, **({'channel': channel} if channel else {}))
                page = browser.new_page(viewport={'width': 1440, 'height': 1000})
                errors = []
                page.on('pageerror', lambda e: errors.append(str(e)))
                def intercept(route):
                    parsed = urlsplit(route.request.url)
                    path = parsed.path + ('?' + parsed.query if parsed.query else '')
                    response = client.request(route.request.method, path, content=route.request.post_data,
                                              headers={'content-type': 'application/json'})
                    route.fulfill(status=response.status_code, content_type='application/json', body=response.content)
                page.route('**/api/maps/270-m1/rounds/2/enrichment', intercept)
                page.route('**/api/maps/270-m1/rounds/2/enrichment/**', intercept)
                page.route('**/api/enrichment/review-queue?*', intercept)
                page.goto(f'{base_url}/?view=replay&map=270-m1&round=2&event_t={(start+1)/1000}', wait_until='networkidle', timeout=60000)
                panel = page.get_by_role('region', name='技能与大招补充数据', exact=True)
                panel.wait_for(timeout=30000)
                panel.get_by_label('归属选手筛选', exact=True).select_option(item['player_id'])
                panel.get_by_label('技能地图图层', exact=True).select_option('activation')
                result['possible_shape'] = panel.locator('.ve-possible-shape').count() > 0
                result['possible_track'] = panel.locator('.ve-track .ve-possible').count() > 0
                panel.get_by_label('显示可能生效范围').uncheck()
                result['possible_toggle'] = panel.locator('.ve-possible-shape').count() == 0
                panel.get_by_label('显示可能生效范围').check()
                panel.locator('.ve-track-row > button').filter(has_text=item['ability_id']).first.click()
                expect(panel.get_by_label('生命周期与独立质量')).to_be_visible()
                result['censored_boundary'] = '不晚于' in panel.get_by_label('生命周期与独立质量').inner_text()
                panel.get_by_role('button', name='下一原生帧', exact=True).click()
                source_video = panel.locator('.ve-evidence video')
                page.wait_for_function('()=>{const v=document.querySelector(".ve-evidence video");return v && v.readyState>=2 && !v.seeking}', timeout=30000)
                result['native_video'] = source_video.evaluate('(v)=>v.videoWidth===1920 && v.error===null')
                disclosure=panel.locator('summary').filter(has_text='补充数据复核')
                if disclosure.count()==0:
                    disclosure=panel.locator('summary').filter(has_text='标注与复核')
                disclosure.click()
                queue = panel.get_by_role('region', name='烟墙疑难复核队列')
                expect(queue).to_be_visible()
                expect(queue.locator('.ve-queue-list li').first).to_contain_text('时间对齐')
                # The isolated fixture has fewer than ten pending items after
                # attribution groups are de-duplicated. Assert that the rendered
                # page respects the configured page size without fabricating rows.
                rendered_queue_items = queue.locator('.ve-queue-list li').count()
                expected_queue_items = min(10, queue_probe['total'])
                result['queue_priority_and_batch'] = (
                    queue_probe['limit'] == 10
                    and rendered_queue_items == expected_queue_items
                    and queue_probe['items'] == sorted(
                        queue_probe['items'], key=lambda row: (row['priority'], row['map_id'], row['round_num'], row['id'])
                    )
                )
                editor = panel.get_by_role('region', name='标注编辑工作区')
                expect(editor.get_by_label('复核依据')).to_be_visible()
                editor.locator('summary').filter(has_text='导入生命周期提案').click()
                invalid_proposal = copy.deepcopy(proposal)
                invalid_proposal['submit_to'] = '/api/maps/271-m1/rounds/2/enrichment/corrections'
                editor.get_by_label('生命周期提案 JSON').fill(json.dumps(invalid_proposal))
                editor.get_by_role('button', name='校验并导入草稿').click()
                expect(editor.get_by_role('status')).to_contain_text('地图或回合')
                result['proposal_identity_rejected'] = not store.journal(store.round_dir('270-m1', 2, scratch))
                editor.get_by_label('生命周期提案 JSON').fill(json.dumps(proposal))
                editor.get_by_role('button', name='校验并导入草稿').click()
                expect(editor.get_by_role('status')).to_contain_text('已导入草稿')
                result['proposal_import_without_write'] = not store.journal(store.round_dir('270-m1', 2, scratch))
                boundary_box = editor.locator(f'[data-boundary-id="{opening_id}"]')
                expect(boundary_box).to_contain_text('源视频范围')
                expect(boundary_box).to_contain_text('对齐误差')
                expect(boundary_box).to_contain_text('视觉边界误差')
                result['boundary_error_breakdown'] = True
                for label, pts in [('前帧', source_start - 20), ('后帧', source_start)]:
                    boundary_box.get_by_role('button').filter(has_text=label).click()
                    page.wait_for_function('(pts)=>{const v=document.querySelector(".ve-review .ve-evidence video");return v && v.readyState>=2 && !v.seeking && Math.abs(v.currentTime*1000-pts)<100}', arg=pts, timeout=30000)
                result['boundary_before_after_seek'] = True
                boundary_box.locator('input').first.fill(str(opening['window']['earliest_ms'] / 1000 - .2))
                expect(editor.get_by_role('alert')).to_contain_text('生效边界待重新复核')
                expect(editor.get_by_role('button', name='保存修正', exact=True)).to_be_disabled()
                expect(boundary_box).to_contain_text('源视频范围 待重新核对')
                result['edited_boundary_blocks_stale_save'] = True
                editor.get_by_label('我确认仅保存待复核边界，生效区间与时间精度保持未知').check()
                editor.get_by_label('复核依据').fill('Synthetic browser save / undo check')
                editor.get_by_role('button', name='保存修正', exact=True).click()
                expect(editor.get_by_role('status')).to_contain_text('已保存')
                journal_rows = store.journal(store.round_dir('270-m1', 2, scratch))
                result['save'] = len(journal_rows) == 1
                saved = journal_rows[-1]['record']
                saved_boundary = next(event for event in saved['lifecycle_events'] if event['id'] == opening_id)
                result['saved_without_stale_derivatives'] = (saved['active_intervals'] == []
                    and saved['possible_active_intervals'] == [] and saved['activation_state'] == 'unknown'
                    and saved['lifecycle_quality']['status'] == 'unknown' and saved['lifecycle_quality']['time_error_ms'] is None
                    and saved_boundary['video_window_ms'] is None and saved_boundary['alignment_error_ms'] is None
                    and saved_boundary['observation_error_ms'] is None and saved_boundary['quality']['time_error_ms'] is None)
                editor.locator('summary').filter(has_text='修正历史').click()
                editor.get_by_role('button', name='撤销这次修正').last.click()
                expect(editor.get_by_role('status')).to_contain_text('已保存')
                result['undo'] = len(store.journal(store.round_dir('270-m1', 2, scratch))) == 2
                restored, _ = original_load('270-m1', 2, scratch)
                restored_item = next(row for row in restored['utility_instances'] if row['id'] == item['id'])
                result['undo_restores_original_intervals'] = restored_item['active_intervals'] == current_item['active_intervals']
                page.set_viewport_size({'width': 390, 'height': 844})
                for theme in ('light', 'dark'):
                    theme_control = page.get_by_role('combobox', name='颜色主题')
                    if theme_control.count():
                        theme_control.select_option(theme)
                    else:
                        page.evaluate('(theme)=>{document.documentElement.dataset.theme=theme;}', theme)
                    expect(editor.get_by_label('生命周期提案 JSON')).to_be_visible()
                    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
                result['proposal_editor_themes_narrow'] = True
                page.set_viewport_size({'width': 1440, 'height': 1000})
                panel.get_by_role('button', name='独立参考标注（隐藏预测）').click()
                blind = page.get_by_role('region', name='独立参考隐藏预测标注')
                blind.get_by_role('button', name='qa-blind-source · 烟').click()
                result['predictions_hidden'] = not page.locator('.ve-reference-comparison').count() and not page.get_by_role('region', name='技能与大招补充数据', exact=True).count()
                expect(blind.get_by_role('button', name='提交后查看自动结果')).to_be_disabled()
                blind.get_by_label('独立参考依据').fill('Synthetic browser unknown reference, excluded from acceptance')
                blind.get_by_role('button', name='提交独立参考', exact=True).click()
                expect(blind.locator('.ve-message')).to_contain_text('独立参考已保存')
                blind.get_by_role('button', name='提交后查看自动结果').click()
                expect(blind.locator('.ve-reference-comparison')).to_be_visible()
                result['reference_gate'] = True
                for theme in ('light', 'dark'):
                    theme_control = page.get_by_role('combobox', name='颜色主题')
                    if theme_control.count():
                        theme_control.select_option(theme)
                    else:
                        page.evaluate('(theme)=>{document.documentElement.dataset.theme=theme;}', theme)
                page.set_viewport_size({'width':390,'height':844})
                result['narrow_no_overflow'] = not page.evaluate('document.documentElement.scrollWidth>innerWidth')
                page.goto(f'{base_url}/?view=replay&map=270-m1&round=2&event_t={(start+1)/1000}&enrichment_review=1&utility={item["id"]}', wait_until='networkidle')
                expect(page.get_by_role('region', name='标注编辑工作区')).to_be_visible()
                result['deep_link_review'] = True
                result['browser_errors'] = errors
                screenshot = cache_root(original_root).parent / 'utility-lifecycle-browser.png'
                page.screenshot(path=str(screenshot), full_page=True)
                result['screenshot'] = str(screenshot)
                browser.close()
        finally:
            store.ROOT, store.load, store.append_correction = original_root, original_load, original_append
        store.atomic_json(original_root / 'reports/utility-lifecycle-browser.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        assert all(v for v in result.values() if isinstance(v, bool)), result
        assert not result.get('browser_errors'), result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='http://127.0.0.1:5173')
    parser.add_argument('--channel', help='Use an installed browser, e.g. msedge')
    args = parser.parse_args()
    main(args.base.rstrip('/'), args.channel)
