import copy
from src.vod_enrichment.trajectory_adaptive_tracking import continuous_target_scope,seed_pair,remote_null_coverage


def frame(segment=None,position=None):
    return dict(round_uid='r',view_valid=True,validity=dict(layout_valid=True,registration_valid=True,cut=False),
        players=[dict(player_uid='u',life_state='unknown',life_segment_id=segment,position=position)])


def test_null_targets_and_initial_identity_metadata_are_not_barriers():
    assert continuous_target_scope([frame(),frame('initial'),frame(),frame('initial')],'u')


def test_actual_death_cut_layout_registration_and_revival_remain_barriers():
    assert not continuous_target_scope([frame('initial'),frame('revived')],'u')
    for field in ('layout_valid','registration_valid'):
        bad=frame();bad['validity'][field]=False
        assert not continuous_target_scope([frame(),bad,frame()],'u')
    for field in ('view_valid','cut','dead'):
        bad=frame()
        if field=='view_valid':bad[field]=False
        elif field=='cut':bad['validity'][field]=True
        else:bad['players'][0]['life_state']='dead'
        assert not continuous_target_scope([frame(),bad,frame()],'u')


def test_seed_pair_requires_distinct_raw_images_time_and_same_life_scope():
    a=dict(evidence_id='raw1',video_ms=0,crop_sha256='pixels1',position=[10,10],epoch=('r',0))
    b=dict(evidence_id='raw2',video_ms=300,crop_sha256='pixels2',position=[11,11],epoch=('r',0))
    assert seed_pair([a,b])==[a,b]
    for changed in (dict(b,video_ms=100),dict(b,crop_sha256='pixels1'),dict(b,epoch=('r',1)),dict(b,position=[99,99])):
        assert seed_pair([a,changed])==[]


def test_distant_raw_roots_support_feasibility_but_never_cross_scope(tmp_path):
    from src.vod_enrichment.trajectory_compact_video import write
    path=tmp_path/'baseline.json'
    f=frame();f['video_ms']=0
    write(path,dict(frames=[f]))
    roots=[dict(evidence_id='a',video_ms=5000,crop_sha256='x',position=[10,10],center_px=[10,10],epoch=('r','u',0)),
        dict(evidence_id='b',video_ms=5500,crop_sha256='y',position=[11,10],center_px=[11,10],epoch=('r','u',0))]
    manifest=dict(windows=[dict(round_uid='r',baseline=str(path))])
    result=remote_null_coverage(manifest,{('r','u'):roots},{'r':lambda *args:('r','u',0)})
    assert result['totals']['same_scope_remote_two_root_cells']==1
    assert result['supported_null_cells'][0]['distance_to_nearest_root_ms']==5000
    assert result['inference_performed'] is False
    for epoch in (None,('r','u',1)):
        result=remote_null_coverage(manifest,{('r','u'):roots},{'r':lambda *args:epoch})
        assert result['totals']['same_scope_remote_two_root_cells']==0
