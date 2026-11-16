import copy

from src.vod_enrichment import omen_locations as m, omen_detector
from tests.test_omen_instances import packet, point


def run(packet, points, tracks=(), palette=None, model=None):
    data, cfg, timing = packet
    data['players']=[{'player_id':'one','team':'A'},{'player_id':'two','team':'B'}]
    data['smoke_position_candidates']=points
    return m.derive(data,cfg,{'status':'available','tracks':list(tracks)},timing if model is None else model,palette)


def test_position_without_identity_or_timing_survives(packet):
    r=run(packet,[point('body',status='ambiguous')],model={})['rows'][0]
    assert r['center_plot_percent']==[100,0]
    assert r['candidate_cast_ids']==['cast1']
    assert r['player_id'] is None and r['cast_id'] is None and r['estimate'] is None
    assert r['omen_status']=='possible'


def test_same_player_multiple_casts_resolve_player_not_cast(packet):
    data,_,_=packet
    data['casts'].append({**data['casts'][0],'id':'cast2','action_ms':2000})
    r=run(packet,[point('p',casts=('cast1','cast2'))])['rows'][0]
    assert r['player_id']=='one' and r['team']=='A'
    assert r['ownership_status']=='player' and r['cast_id'] is None
    assert r['estimate'] is None


def test_competing_players_remain_candidates(packet):
    data,_,_=packet
    data['casts'].append({**data['casts'][0],'id':'cast2','player_id':'two'})
    r=run(packet,[point('p',casts=('cast1','cast2'))])['rows'][0]
    assert r['player_id'] is None and r['team'] is None
    assert r['candidate_cast_ids']==['cast1','cast2']


def test_competing_positions_do_not_duplicate_cast(packet):
    rows=run(packet,[point('a'),point('b',xy=(50,50))])['rows']
    assert len(rows)==2 and all(r['player_id']=='one' for r in rows)
    assert all(r['cast_id'] is None and r['estimate'] is None for r in rows)


def test_round_matching_keeps_only_forced_one_to_one_assignments():
    assert m.forced_assignments({'a':['c1','c2'],'b':['c2']})=={'a':'c1','b':'c2'}
    assert m.forced_assignments({'a':['c1','c2'],'b':['c1','c2']})=={}
    assert m.forced_assignments({'a':['c1'],'b':['c1']})=={}


def test_same_point_separate_release_is_not_merged(packet):
    data,_,_=packet
    data['casts'].append({**data['casts'][0],'id':'cast2','action_ms':15000})
    rows=run(packet,[point('a'),point('b',start=17000,end=18000,casts=('cast2',))])['rows']
    assert len(rows)==2 and {r['cast_id'] for r in rows}=={'cast1','cast2'}


def test_overlapping_fragments_merge_and_keep_old_links(packet):
    rows=run(packet,[point('a'),point('b',start=3900,end=4500)])['rows']
    assert len(rows)==1 and rows[0]['legacy_ids']==['b']


def test_other_ability_identity_not_promoted_to_omen(packet):
    data,_,_=packet
    data['casts'].append({**data['casts'][0],'id':'cove','ability_id':'cove','player_id':'two'})
    r=run(packet,[point('p',casts=('cast1','cove'))])['rows'][0]
    assert r['player_id'] is None and r['omen_status']=='possible'


def test_manual_position_and_reviewed_owner_win_conflict(packet):
    data,_,_=packet
    data['casts'].append({**data['casts'][0],'id':'cast2','player_id':'two'})
    rows=run(packet,[point('a',manual=True,status='reviewed'),point('b',xy=(99,0),casts=('cast2',))])['rows']
    assert len(rows)==1
    assert rows[0]['center_plot_percent']==[100,0] and rows[0]['player_id']=='one'
    assert rows[0]['conflicts']==['automatic_disagrees_with_review']
    assert rows[0]['cast_id']=='cast1'


def test_reviewed_cast_takes_priority_over_automatic_competing_position(packet):
    rows=run(packet,[point('reviewed',manual=True,status='reviewed'),point('other',xy=(50,50))])['rows']
    assert next(r for r in rows if r['id']=='reviewed')['cast_id']=='cast1'
    assert next(r for r in rows if r['id']=='other')['cast_id'] is None


def test_colour_cache_invalidates_without_decoding(packet,tmp_path,monkeypatch):
    from src.vod_enrichment import omen_colours as colours, store
    data,cfg,_=packet
    data['players']=[]
    cfg['video']={'asset_id':'asset'}
    media=tmp_path/'source.mp4';media.write_bytes(b'first')
    monkeypatch.setattr(store,'asset_path',lambda *a:media)
    monkeypatch.setattr(colours,'frames',lambda *a:(_ for _ in ()).throw(AssertionError('API decoded video')))
    saved={'status':'calibrated','team_to_colour':{'A':'teal'},'fingerprint':colours.signature(data,cfg,tmp_path)}
    store.atomic_json(store.round_dir(data['map_id'],data['round_num'],tmp_path)/'omen-colours.json',saved)
    assert colours.current(data,cfg,tmp_path)==saved
    changed=copy.deepcopy(data);changed['alignment']=[{'changed':True}]
    assert colours.current(changed,cfg,tmp_path)['status']=='stale'
    media.write_bytes(b'changed material')
    assert colours.current(data,cfg,tmp_path)['status']=='stale'


def test_missing_or_perturbed_time_parameters_do_not_change_positions(packet):
    p=[point('a')]
    original=run(packet,p)
    empty=run(packet,p,model={})
    other=run(packet,p,model={'speed_px_s':{'min':40,'median':50,'max':60},'expansion_ms':900,'duration_ms':23000})
    assert original['rows'][0]['estimate'] and other['rows'][0]['estimate']
    assert empty['rows'][0]['estimate'] is None
    for result in (original,empty,other):
        for row in result['rows']:row.pop('estimate')
    assert original==empty==other


def test_shared_detector_validates_config_and_fingerprint():
    assert omen_detector.configuration()['min_hollow_contrast']==45
    assert omen_detector.fingerprint()!=omen_detector.fingerprint({'name':'original'})


def test_input_records_are_not_mutated(packet):
    p=[point('a',manual=True,status='reviewed')];before=copy.deepcopy(p)
    run(packet,p)
    assert p==before
