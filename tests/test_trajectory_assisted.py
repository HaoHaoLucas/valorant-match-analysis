import json

from src.vod_enrichment import store
from src.vod_enrichment import trajectory_assisted as assisted
from types import SimpleNamespace


def test_raw_hud_includes_base_and_refined_samples(tmp_path):
    folder = tmp_path / 'rounds' / 'm-r002'
    folder.mkdir(parents=True)
    (folder/'base.jsonl').write_text('{"video_ms":1000}\n{"video_ms":1200}\n')
    (folder/'refined.jsonl').write_text('{"video_ms":1100}\n{"video_ms":1200,"fine":true}\n')
    ctx = SimpleNamespace(raw_hud={}, analysis={'manifest':{'scan_root':str(tmp_path)}})
    rows = assisted._Context.raw_hud_rows(ctx, 'm', 2)
    assert [r['video_ms'] for r in rows] == [1000,1100,1200]
    assert rows[-1]['fine']


def test_raw_life_requires_nearby_observation_and_no_transition():
    def sample(t, dead=False):
        return {'video_ms':t,'layout':'active','slots':[{'screen_slot':0,
            'name':{'value':'p'},'health':{'value':None if dead else 100},
            'card_status':'unreadable_or_inactive' if dead else 'active_bar_candidate',
            'death_card':dead}]}
    rows = [sample(t) for t in (800,1000,1200)]
    ctx = SimpleNamespace(inputs={'m':{'roster':[{'name':'p','agent':'omen'}]}},
                          raw_hud_rows=lambda *args:rows)
    assert assisted._raw_video_fallback(ctx,'m',2,1000,1)['value']=='alive'
    assert assisted._raw_video_fallback(ctx,'m',2,1600,1) is None
    rows.append(sample(1300,True))
    assert assisted._raw_video_fallback(ctx,'m',2,1000,1) is None


def test_nearest_frame_and_alignment_window():
    timeline = [{'video_ms': 1000, 'phase': 'live'}, {'video_ms': 1200, 'phase': 'live'}]
    frame, delta = assisted._nearest_frame(timeline, 1120)
    assert frame['video_ms'] == 1200
    assert delta == 80
    round_data = {'alignment': {'status': 'candidate', 'segments': [
        {'video_start_ms': 1000, 'video_end_ms': 2000, 'action_start_ms': 0,
         'action_end_ms': 100, 'error_ms': 10, 'kind': 'live'}]}}
    window, reason = assisted._action_window(round_data, 1500)
    assert reason is None
    assert window['action_ms'] == 50
    assert window['start_ms'] == 40 and window['end_ms'] == 60
    assert assisted._action_window(round_data, 2500) == (None, 'not_in_live_alignment')


def test_merge_annotations_writes_rib_identity_and_keeps_overlapping_players():
    item = {'id': 'm-frame-010', 'width': 64, 'height': 64}
    rib = {'players': [
        {'player_id': '1', 'name': 'A', 'agent': 'omen', 'team': 'A', 'team_name': 'T',
         'local_slot': 1, 'position_px': [12, 12], 'position_plot': [50, 50],
         'preview_path': 'assisted-hints/previews/m-frame-010/1.png', 'preview_sha256': 'x',
         'snapshot_delta_ms': 50, 'time_error_ms': 1500},
        {'player_id': '2', 'name': 'B', 'agent': 'omen', 'team': 'A', 'team_name': 'T',
         'local_slot': 2, 'position_px': [13, 13], 'position_plot': [51, 51],
         'preview_path': 'assisted-hints/previews/m-frame-010/2.png', 'preview_sha256': 'y',
         'snapshot_delta_ms': 50, 'time_error_ms': 1500},
    ]}
    rows = assisted._merge_annotations(item, rib)
    rib_rows = [row for row in rows if row.get('identity_source') == 'rib']
    assert len(rib_rows) == 2
    assert [row['player_slot'] for row in rib_rows] == [1, 2]
    assert rib_rows[0]['candidate_source'] == 'rib'
    assert rib_rows[1]['candidate_source'] == 'rib'
    assert rib_rows[0]['box_size_px'] == assisted.RIB_BOX_SIZE_PX == 18
    assert rib_rows[0]['box'][2] - rib_rows[0]['box'][0] == 18
    assert rib_rows[0]['preview_path'].endswith('/1.png')
    assert not any(row.get('player_slot') for row in rows if row.get('identity_source') != 'rib')


def test_apply_injects_only_assisted_pages_and_preserves_frozen_data(tmp_path):
    batch = tmp_path / 'batch'
    pages = []
    for name, group in (('a', 'assisted'), ('b', 'assisted'), ('c', 'blind')):
        folder = batch / 'review-packets' / name
        folder.mkdir(parents=True)
        (folder / 'review.html').write_text('<!doctype html><html><body>x</body></html>', encoding='utf-8')
        store.atomic_json(folder / 'packet.json', {'kind': 'frame', 'review_group': group})
        pages.append({'path': f'review-packets/{name}/review.html', 'kind': 'frame',
                      'review_group': group, 'items': 1})
    batch.mkdir(exist_ok=True)
    store.atomic_json(batch / 'pages.json', pages)
    for name, value in (('run-manifest.json', {'version': 'x'}),
                        ('source-plan.json', {'version': 'x'}),
                        ('selection.json', {'rows': []}),
                        ('reviews.json', {'rows': {}})):
        store.atomic_json(batch / name, value)
    (batch / 'assisted-hints').mkdir()
    (batch / 'assisted-hints' / 'index.json').write_text('{}', encoding='utf-8')
    (batch / 'assisted-hints' / 'hints.js').write_text('window.TRAJECTORY_ASSISTED_HINTS={items:{}};', encoding='utf-8')
    result = assisted.apply(batch)
    assert result['changed'] == ['review-packets/a/review.html', 'review-packets/b/review.html']
    assert 'data-trajectory-assisted' in (batch / 'review-packets/a/review.html').read_text(encoding='utf-8')
    assert 'data-trajectory-assisted' in (batch / 'review-packets/b/review.html').read_text(encoding='utf-8')
    assert 'data-trajectory-assisted' not in (batch / 'review-packets/c/review.html').read_text(encoding='utf-8')
    assert result['packet_ids_changed'] is False
    assert result['human_reviews_changed'] is False
