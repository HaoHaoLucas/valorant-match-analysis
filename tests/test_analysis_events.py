import pandas as pd
import pytest
from fixtures import make_round
from team_analysis.events import extract_events, build_events
from team_analysis.stances import _side_members
from team_analysis.event_regions import region_map, contains, assign_xy
from team_analysis.occupancy import geometry_payload

def scenario():
    rnd,replay=make_round()
    freeze=rnd['freezetimeEndT']
    rnd['durationMs']=freeze+300000
    rnd['events']=[]
    rnd['playerStates']={str(i):[{'t':freeze,'alive':True}] for i in range(10)}
    return rnd,replay,freeze

def kill(f,t=10,actor='0',target='5',**extra):
    return {'type':'kill','t':f+t*1000,'actorId':actor,'targetId':target,'pos':{'x':10,'y':20},'targetPos':{'x':30,'y':40},**extra}

def plant(f,t=30):
    return {'type':'plant','t':f+t*1000,'actorId':'0','pos':{'x':866,'y':-4657}}

def test_two_coordinates_and_missing_target_never_falls_back():
    r,rp,f=scenario();r['events']=[kill(f),kill(f,11,target='6',targetPos=None)]
    es=extract_events(r,rp)['events']
    assert es[0]['actor_xy']==(10,20) and es[0]['target_xy']==(30,40)
    assert es[1]['target_xy'] is None

def test_revive_same_tick_death_and_duplicates():
    r,rp,f=scenario();r['events']=[kill(f),kill(f),kill(f,12),kill(f,20)]
    r['playerStates']['5'] += [{'t':f+10000,'alive':False},{'t':f+15000,'alive':True}]
    assert [e['t'] for e in extract_events(r,rp)['events']]==[10,20]

def test_friendly_self_unknown_excluded_but_posthumous_enemy_kill_counts():
    r,rp,f=scenario()
    r['events']=[kill(f,1,actor='0',target='0'),kill(f,2,target='5'),kill(f,3,actor='1',target='2'),kill(f,4,actor='unknown',target='6')]
    es=extract_events(r,rp)['events']
    assert len(es)==1 and es[0]['target_id']=='5'

def test_sparse_death_state_before_marker_does_not_erase_kill():
    r,rp,f=scenario();r['events']=[kill(f,10)]
    r['playerStates']['5'].append({'t':f+9990,'alive':False})
    assert len(extract_events(r,rp)['events'])==1

def test_freeze_long_round_and_end_boundaries():
    r,rp,f=scenario();r['events']=[kill(f,-1),kill(f,0,target='6'),kill(f,230,target='7'),kill(f,301,target='8')]
    assert [e['t'] for e in extract_events(r,rp)['events']]==[0,230]

def test_victory_plant_and_post_terminal_events_excluded():
    r,rp,f=scenario();r['events']=[kill(f,10,target=str(i)) for i in range(5,10)]+[plant(f,11)]
    assert [e['kind'] for e in extract_events(r,rp)['events']]==['kill']*5
    r,rp,f=scenario();r['winType']='bombDefused';r['events']=[plant(f),{'type':'defuse','t':f+40000,'actorId':'6'},kill(f,41)]
    assert [e['kind'] for e in extract_events(r,rp)['events']]==['plant']

def test_plant_event_is_not_erased_by_inconsistent_sparse_alive_state():
    r,rp,f=scenario();r['events']=[plant(f,30)]
    r['playerStates']['0'].append({'t':f+15000,'alive':False})
    assert [e['kind'] for e in extract_events(r,rp)['events']]==['plant']

def test_postplant_attacker_wipe_does_not_lose_defuse_round_time():
    r,rp,f=scenario();r['winType']='bombDefused'
    r['events']=[plant(f,5)]+[kill(f,10,actor='5',target=str(i)) for i in range(5)]+[{'type':'defuse','t':f+20000,'actorId':'5'}]
    assert extract_events(r,rp)['end_s']==20

def test_payload_source_identity_and_defense_remain_explicit():
    r,rp,f=scenario();r['events']=[kill(f),plant(f)]
    prepared={'members':{s:_side_members(rp,s) for s in ('A','B')},'rounds':{1:extract_events(r,rp)}}
    sample=pd.DataFrame([{'map_id':'1-m1','round_num':1,'focal_side':'A','is_atk':False,'map_name':'sunset'}])
    out=build_events(sample,'sunset',loader=lambda _:prepared)
    assert len(out['events'])==2
    assert len({e['id'] for e in out['events']})==2
    assert all(e['round_key']=='1-m1:1' and e['side']=='def' for e in out['events'])
    assert out['events'][1]['site']=='B'

@pytest.mark.parametrize('name',['ascent','bind','breeze','fracture','haven','lotus','pearl','split','summit','sunset'])
def test_region_site_landmarks_and_unknown(name):
    geometry=geometry_payload(name);definition=region_map(name)
    assert len(definition['regions'])>=16
    for site in geometry['site_letters']:
        assert assign_xy((site['x'],site['y']),geometry,sites=True)==site['letter']
        assert assign_xy((site['x'],site['y']),geometry)==f"{site['letter'].lower()}-site"
    assert assign_xy(None,geometry)=='unknown'
    assert assign_xy((1e12,1e12),geometry)=='unknown'
    ids=[r['id'] for r in definition['regions']]
    names=[r['name'] for r in definition['regions']]
    assert len(ids)==len(set(ids))
    assert len(names)==len(set(names))
    valid_groups={'A','B','C','Mid','Attacker Side','Defender Side'}
    for r in definition['regions']:
        assert r['group'] in valid_groups
        assert r['original_name'].strip()

def _cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

def _on_segment(p,a,b,eps=1e-8):
    return abs(_cross(a,b,p))<eps and min(a[0],b[0])-eps<=p[0]<=max(a[0],b[0])+eps and min(a[1],b[1])-eps<=p[1]<=max(a[1],b[1])+eps

def _proper_cross(a,b,c,d,eps=1e-8):
    return _cross(a,b,c)*_cross(a,b,d)<-eps and _cross(c,d,a)*_cross(c,d,b)<-eps

def _strictly_inside(pt,poly):
    return contains(pt,poly) and not any(_on_segment(pt,poly[i],poly[(i+1)%len(poly)]) for i in range(len(poly)))

def _interior_overlap(p1,p2,eps=1e-8):
    xs1,ys1=[p[0] for p in p1],[p[1] for p in p1]
    xs2,ys2=[p[0] for p in p2],[p[1] for p in p2]
    if max(xs1)<=min(xs2)+eps or max(xs2)<=min(xs1)+eps or max(ys1)<=min(ys2)+eps or max(ys2)<=min(ys1)+eps:
        return False
    for i in range(len(p1)):
        a,b=p1[i],p1[(i+1)%len(p1)]
        for j in range(len(p2)):
            if _proper_cross(a,b,p2[j],p2[(j+1)%len(p2)]):
                return True
    for pa,pb in ((p1,p2),(p2,p1)):
        for i in range(len(pa)):
            v,nxt=pa[i],pa[(i+1)%len(pa)]
            if _strictly_inside(v,pb) or _strictly_inside(((v[0]+nxt[0])/2,(v[1]+nxt[1])/2),pb):
                return True
    return False

@pytest.mark.parametrize('name',['ascent','bind','breeze','fracture','haven','lotus','pearl','split','summit','sunset'])
def test_region_polygons_valid_and_disjoint(name):
    definition=region_map(name)
    for bucket in ('regions','sites'):
        items=definition[bucket]
        for item in items:
            poly=item['polygon']
            assert len(poly)>=3
            assert all(0<=x<=100 and 0<=y<=100 for x,y in poly)
            area=abs(sum(poly[i][0]*poly[(i+1)%len(poly)][1]-poly[(i+1)%len(poly)][0]*poly[i][1] for i in range(len(poly))))/2
            assert area>=1.0,f"{name}:{item['id']} area too small"
            for i in range(len(poly)):
                a,b=poly[i],poly[(i+1)%len(poly)]
                for j in range(i+1,len(poly)):
                    if j==i+1 or (i==0 and j==len(poly)-1):
                        continue
                    c,d=poly[j],poly[(j+1)%len(poly)]
                    assert not (_proper_cross(a,b,c,d) or _on_segment(a,c,d) or _on_segment(b,c,d) or _on_segment(c,a,b) or _on_segment(d,a,b)),f"{name}:{item['id']} self-intersects"
        for i in range(len(items)):
            for j in range(i+1,len(items)):
                assert not _interior_overlap(items[i]['polygon'],items[j]['polygon']),f"{name}:{bucket} overlap {items[i]['id']} <-> {items[j]['id']}"

@pytest.mark.parametrize('name,plot_xy,expected',[
    ('ascent',(10.5,27.0),'b-boathouse'),
    ('ascent',(90.0,48.0),'a-wine'),
    ('ascent',(44.0,30.0),'mid-market'),
    ('ascent',(55.0,10.0),'defender-side-spawn'),
    ('split',(68.0,48.0),'a-ramps'),
    ('split',(31.0,42.0),'b-tower'),
    ('fracture',(27.0,29.0),'a-dish'),
    ('fracture',(77.0,38.0),'b-arcade'),
    ('bind',(60.5,33.5),'a-lamps'),
    ('bind',(33.0,42.0),'b-window'),
    ('breeze',(68.0,23.0),'a-hall'),
    ('breeze',(49.0,22.0),'mid-nest'),
    ('lotus',(82.0,62.0),'a-rubble'),
    ('lotus',(26.0,44.0),'c-waterfall'),
    ('sunset',(22.0,28.5),'b-boba'),
    ('sunset',(60.0,55.0),'mid-tiles'),
    ('pearl',(57.0,11.0),'defender-side-spawn'),
    ('pearl',(69.0,16.0),'a-flowers'),
    ('pearl',(86.0,52.0),'a-main'),
    ('summit',(78.0,39.0),'b-trophy'),
    ('summit',(50.0,58.0),'mid-fountain'),
    ('haven',(35.0,50.0),'c-garage'),
    ('haven',(83.0,28.0),'a-tower'),
])
def test_region_callout_anchors(name,plot_xy,expected):
    definition=region_map(name)
    matches=[r['id'] for r in definition['regions'] if contains(plot_xy,r['polygon'])]
    assert matches==[expected]

def test_polygon_boundary_is_inclusive_and_overlap_is_not_guessed(monkeypatch):
    assert contains((0,1),[(0,0),(2,0),(2,2),(0,2)])
    monkeypatch.setattr('team_analysis.event_regions.region_map',lambda _: {'ambiguous':[],'regions':[{'id':k,'polygon':[(0,0),(100,0),(100,100),(0,100)]} for k in ['a','b']]})
    assert assign_xy((866,-4657),geometry_payload('sunset'))=='unknown'
