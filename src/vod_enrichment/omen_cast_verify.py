"""Verify both exports against the route, with native decoding prohibited."""
import json
from unittest.mock import patch

from src.api.enrichment import _payload
from . import store, omen_instances as legacy


def verify():
    export=legacy.read_current(store.ROOT/'reports/omen-smokes-candidate.json')
    old=legacy.read_current(store.ROOT/'reports/omen-smokes.json')
    defaults={(r['map_id'],r['round_num']):r for r in old['rounds']}
    with patch('src.vod_enrichment.omen_cast_tracks.frames',side_effect=AssertionError('API attempted native decoding')):
        for rnd in export['rounds']:
            key=(rnd['map_id'],rnd['round_num'])
            payload=_payload(*key)
            expected={k:v for k,v in rnd.items() if k not in ('map_id','round_num')}
            assert payload['omen_smokes_candidate']==expected,key
            assert payload['omen_smokes']=={k:v for k,v in defaults[key].items() if k not in ('map_id','round_num')},key
            used=[]
            for row in expected['rows']:
                used+=row.get('track_ids',[])
                if row['estimate']:
                    assert abs(row['estimate']['end_ms']-row['estimate']['start_ms']-15000)<.00001
                    assert row['estimate']['status']=='estimated'
                if row['basis']=='legacy_fallback': assert row['confidence']=='low'
            assert len(used)==len(set(used)),key
    result={'api_export_equal_rounds':len(export['rounds']),'both_default_and_candidate':True,
        'native_decode_in_api':False,'track_ids_unique_per_round':True,'legacy_fallback_always_low':True,
        'natural_duration_15000ms':True,
        'default_promoted':legacy.read_current(store.ROOT/'reports/omen-cast-rollout.json').get('enabled',False)}
    store.atomic_json(store.ROOT/'validation/omen-cast-tracks/api-checks.json',result)
    return result


def verify_parameters():
    """Perturb all timing parameters on the real automatic development set."""
    import copy
    from . import omen_cast_instances as native
    from .omen_instance_evaluate import automatic
    baseline=legacy.read_current(store.ROOT/'validation/omen-cast-repair/combined.json')
    checked=0
    for rnd in baseline['rounds']:
        mid,n=rnd['map_id'],rnd['round_num']
        model=copy.deepcopy(legacy.parameters(mid))
        if model.get('speed_px_s'):model['speed_px_s']={k:v*1.7 for k,v in model['speed_px_s'].items()}
        if model.get('expansion_ms') is not None:model['expansion_ms']+=900
        model['duration_ms']=12345
        result=native.derive(automatic(mid,n),legacy.read_current(store.ROOT/'configs'/f'{mid}.json'),model,
            legacy.read_current(store.round_dir(mid,n)/'omen-cast-tracks.json'))
        actual={r['cast_id']:r for r in result['rows']}
        for row in rnd['rows']:
            if not row.get('track_ids'):continue
            other=actual[row['cast_id']]
            for key in ('track_ids','center_plot_percent','basis','confidence','association_alternatives'):
                assert row[key]==other[key],(row['cast_id'],key)
            if other['estimate']:
                assert abs(other['estimate']['end_ms']-other['estimate']['start_ms']-12345)<.00001
                assert other['estimate']!=row['estimate']
            checked+=1
    result={'automatic_native_casts_checked':checked,'rounds':len(baseline['rounds']),
        'association_position_confidence_unchanged':True,'legacy_fallback_excluded':True,
        'changed_parameters':['speed','expansion_delay','duration']}
    store.atomic_json(store.ROOT/'validation/omen-cast-repair/parameter-checks.json',result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--parameters',action='store_true');args=p.parse_args()
    print(json.dumps(verify_parameters() if args.parameters else verify()))
