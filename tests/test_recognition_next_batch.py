from src.vod_enrichment.recognition_next_batch import select


def test_discovery_excludes_protected_and_previously_reviewed_blocks():
    rounds=[];mapped=[]
    for rn in range(1,25):
        rounds.append(dict(roundNum=rn,freezetimeEndT=0,durationMs=30000,
            playerStates={'a':[dict(t=5000,alive=True,health=1),dict(t=7000,alive=True,health=100)]},
            events=[dict(type='snapshot',actorId='a',t=12000,pos={'x':0,'y':0}),
                    dict(type='kill',actorId='b',targetId='a',t=20000)]))
        mapped.append(dict(round_num=rn,segments=[dict(kind='live',action_start_ms=0,
            action_end_ms=30000,video_start_ms=rn*30000,video_end_ms=(rn+1)*30000)]))
    units=select(dict(rounds=mapped),dict(rounds=rounds,agents={'a':'sova'}),'270-m2',
                 used_blocks={('270-m2',1)})
    assert len(units)<=30
    assert all(u['round_num'] not in (1,13) for u in units)
    low=[u for u in units if u['sampling_kind']=='low_health_alive']
    assert low and all(u['action_ms']==5600 for u in low)
