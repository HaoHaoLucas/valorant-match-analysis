"""Source-only blind UI QA. Assign/submit only against an isolated temporary store."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from src.api import enrichment
from src.vod_enrichment import references, store


def run(base='http://127.0.0.1:5173', channel='msedge', live=False):
    task = references.source_tasks('272-m1', 1, root=store.ROOT)[0]
    immutable_manifest = references.holdout_manifest_path(store.ROOT).read_bytes()
    live_directory = store.round_dir('272-m1', 1) / 'references'
    live_before = {p.name: p.read_bytes() for p in live_directory.glob('*') if p.is_file()}
    with tempfile.TemporaryDirectory(prefix='vlr-blind-sources-') as temporary:
        root = Path(temporary)
        frozen_task = {'id': task['reference_id'], **{k: v for k, v in task.items() if k != 'reference_id'}}
        manifest = {'map_id': '272-m1', 'round_tasks': [frozen_task], 'detail_reference_slots': [
            {'id': f'qa-fixed-smoke-{i}', 'category': 'smoke', 'status': 'unassigned', 'round_task_id': None, 'reference': None}
            for i in (1, 2)]}
        store.atomic_json(root / 'validation/holdout-manifest.json', manifest)
        app = FastAPI(); app.include_router(enrichment.router); client = TestClient(app)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel=channel)
            page = browser.new_page(viewport={'width': 1440, 'height': 1000})
            errors, requests = [], []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.on('request', lambda request: requests.append((request.method, urlsplit(request.url).path, request.url)))
            def intercept(route):
                parsed = urlsplit(route.request.url)
                path = parsed.path + ('?' + parsed.query if parsed.query else '')
                with patch.object(store, 'ROOT', root), patch.object(store, 'load', lambda *_: ({'utility_instances': [{'id': 'qa-prediction'}]}, [])):
                    response = client.request(route.request.method, path, content=route.request.post_data,
                        headers={'content-type': 'application/json'})
                route.fulfill(status=response.status_code, content_type='application/json', body=response.content)
            if not live:
                page.route('**/api/maps/272-m1/rounds/1/enrichment/references*', intercept)
                page.route('**/api/maps/272-m1/rounds/1/enrichment/corrections', intercept)
            url=f'{base}/?view=replay&map=272-m1&round=1&enrichment_reference=1'
            page.goto(url, wait_until='domcontentloaded', timeout=60000)
            blind=page.get_by_role('region', name='独立参考隐藏预测标注', exact=True)
            expect(blind).to_be_visible(timeout=60000)
            expect(blind.get_by_label('固定源视频任务', exact=True)).to_be_visible(timeout=30000)
            source_video=blind.locator('video')
            page.wait_for_function('()=>{const v=document.querySelector(".ve-blind video");return v && v.readyState>=2 && !v.seeking}',timeout=60000)
            assert source_video.evaluate('video=>video.videoWidth') == 1920
            assert not [r for r in requests if r[1].endswith('/enrichment')], 'Blind initial load requested predictions'
            assert not page.get_by_role('region', name='技能与大招补充数据', exact=True).count()
            options=blind.get_by_label('待分配样本槽').locator('option').count()-1
            assert options == (40 if live else 2)
            if not live:
                for index in (1,2):
                    blind.get_by_label('待分配样本槽').select_option(f'qa-fixed-smoke-{index}')
                    blind.get_by_role('button', name='分配到当前回合', exact=True).click()
                    expect(blind.get_by_label('独立参考依据')).to_be_visible()
                    expect(blind.get_by_role('button', name='提交后查看自动结果')).to_be_disabled()
                    blind.get_by_label('独立参考依据').fill('Synthetic isolated unknown annotation; never an accuracy reference')
                    blind.get_by_role('button', name='提交独立参考', exact=True).click()
                    expect(blind.locator('.ve-message')).to_contain_text('独立参考已保存')
                    if index==1:
                        expect(blind.get_by_role('button', name='提交后查看自动结果')).to_be_disabled()
                expect(blind.get_by_role('button', name='提交后查看自动结果')).to_be_enabled()
                blind.get_by_role('button', name='提交后查看自动结果').click()
                expect(blind.locator('.ve-reference-comparison')).to_contain_text('qa-prediction')
                assert len(references.assignment_state(root)['rows'])==2
                assert all(packet['annotation']['outcome']=='unknown' for packet in references.packets('272-m1',1,root))
                assert json.loads((root/'validation/holdout-manifest.json').read_text(encoding='utf-8'))==manifest
            else:
                assert not [r for r in requests if r[0]!='GET'], requests
                page.reload(wait_until='domcontentloaded')
                expect(blind.get_by_label('固定源视频任务', exact=True)).to_be_visible(timeout=60000)
            for theme in ('light','dark'):
                page.get_by_role('combobox',name='颜色主题',exact=True).select_option(theme)
                page.set_viewport_size({'width':390,'height':900})
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            assert not errors,errors
            browser.close()
    assert references.holdout_manifest_path(store.ROOT).read_bytes()==immutable_manifest
    assert {p.name:p.read_bytes() for p in live_directory.glob('*') if p.is_file()}==live_before
    return {'mode':'live read-only source tasks' if live else 'isolated synthetic assignment and unknown submission',
            'map_id':'272-m1','round_num':1,'fixed_slot_options':options,'native_video':True,'prediction_request_blocked':True,
            'source_assignment_submission_gate':not live,'real_references_unchanged':True,'theme_narrow':True,'errors':errors}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',default='http://127.0.0.1:5173');parser.add_argument('--channel',default='msedge');parser.add_argument('--live',action='store_true')
    args=parser.parse_args();print(json.dumps(run(args.base,args.channel,args.live),ensure_ascii=False))
