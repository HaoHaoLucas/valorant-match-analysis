from src.vod_enrichment import trajectory_route_sole_survivor as survivor


def scenario():
    frames=[]
    roster=[dict(player_uid=str(i),team_uid='A' if i < 5 else 'B') for i in range(10)]
    observations=[]
    detection_frames=[]
    for t in range(0,2001,100):
        remaining=dict(player_uid='0',life_state='unknown',position=[20.,20.],
                       identity_status='ambiguous',position_source='prior_only',method='one_sided_visual_prior')
        if t==0:
            remaining.update(position_source='tracked',identity_status='assigned',method='reacquired_portrait',
                             support=[dict(video_ms=0,exemplar=1)])
        dead=[dict(player_uid=str(i),life_state='dead',life_source='named_opponent_killfeed') for i in range(1,10)]
        frames.append(dict(video_ms=t,round_uid='r',view_valid=True,players=[remaining,*dead]))
        if t%200==0:
            identity=str(t)
            observations.append(dict(video_ms=t,view_valid=True,detections=[dict(detection_id=identity,detector_score=.9)]))
            detection_frames.append(dict(video_ms=t,detections=[dict(id=identity,position=[20+t*.004,20.],
                                                                      color='teal' if t%600==0 else None)]))
    return dict(frames=frames,roster=roster),dict(observations=observations),dict(frames=detection_frames,team_colors={'teal':'A','red':'B'})


def test_follows_measured_single_portrait_without_changing_life():
    r,b,c=scenario()
    # A far-away blob cannot be the continuous target.
    c['frames'][4]['detections'].append(dict(id='far',position=[90.,90.],color='red'))
    assert survivor.apply(r,b,c,None)
    for f in r['frames'][1:]:
        p=f['players'][0];t=f['video_ms']
        assert abs(p['position'][0]-(20+t*.004))<.001 and p['life_state']=='unknown'
        assert p['position_source']==('tracked' if t%200==0 else 'interpolated')
        assert p['support'][0]['detection_id']==str(t//200*200)


def test_requires_named_deaths_color_support_and_a_trusted_seed():
    for mode in ('unconfirmed','color','seed','alternate','hidden','human'):
        r,b,c=scenario()
        if mode=='unconfirmed':
            for f in r['frames']:f['players'][-1]['life_source']='unavailable'
        if mode=='color':
            for f in c['frames']:f['detections'][0]['color']=None
        if mode=='seed':r['frames'][0]['players'][0]['support']=[]
        if mode=='alternate':c['frames'][2]['detections'].append(dict(id='rival',position=[21.8,20.],color='teal'))
        if mode=='hidden':r['frames'][3]['view_valid']=False
        if mode=='human':
            r['frames'][10]['players'][0].update(provenance=dict(human_confirmed=True),position=[86,43])
        assert not survivor.apply(r,b,c,None)
        assert r['frames'][-1]['players'][0]['position']==[20.,20.]
