import json
import re

import pytest

from src.vod_enrichment.trajectory_reconstruction_review import _inverse, review
from test_trajectory_reconstruction_schema import bundle


def test_review_roundtrips_hostile_labels_and_renders_source_toggles(tmp_path):
    b = bundle()
    hostile = '</script><img src=x onerror=alert(1)>\u2028&'
    b['roster'][0]['name'] = hostile
    b.setdefault('provenance', {})['note'] = hostile
    target = review(b, tmp_path / 'review.html', video_src='video.mp4', map_image_src='map.png',
                    registration={'homography': [[.1, 0, -10], [0, .2, -20], [0, 0, 1]]})
    page = target.read_text(encoding='utf-8')
    assert hostile not in page
    assert '<img src=x' not in page
    payload = json.loads(re.search(r'type="application/json">(.*?)</script>', page, re.S)[1])
    assert payload['bundle']['roster'][0]['name'] == hostile
    for actual, expected in zip(payload['plot_to_video'], [[10, 0, 100], [0, 5, 100], [0, 0, 1]]):
        assert actual == pytest.approx(expected)
    assert 'metadata.mediaTime*1000' in page
    assert 'group_shared' in page and 'prior_only' in page
    assert 'value="observed"' in page and 'value="reconstruction"' in page
    assert 'innerHTML' not in page
    assert 'current.view_valid&&D.plot_to_video' in page


@pytest.mark.parametrize('url', ['javascript:alert(1)', 'data:text/html,hi', '//evil.example/x', '\\\\evil.example\\x', 'http://ok/\nfile'])
def test_review_rejects_active_or_ambiguous_media_urls(tmp_path, url):
    with pytest.raises(ValueError, match='URL'):
        review(bundle(), tmp_path / 'review.html', video_src=url)
    assert not (tmp_path / 'review.html').exists()


def test_no_registration_or_media_still_gives_a_local_map_view(tmp_path):
    path = review(bundle(), tmp_path / 'nested' / 'review.html')
    assert path.is_absolute() and path.exists()
    assert '缺少配准' in path.read_text(encoding='utf-8')


def test_singular_registration_is_rejected_before_writing(tmp_path):
    with pytest.raises(ValueError, match='Singular'):
        review(bundle(), tmp_path / 'review.html', registration={'homography': [[0]*3]*3})
    assert not (tmp_path / 'review.html').exists()


def test_homography_inverse_is_full_projective_not_roi_scaled():
    inverse = _inverse([[2, 0, 20], [0, 4, 40], [0, 0, 1]])
    assert inverse == [[.5, 0, -10], [0, .25, -10], [0, 0, 1]]


def test_null_slots_have_visible_counts_and_no_phantom_markers_or_trail(tmp_path):
    import copy
    import shutil
    import subprocess
    if not shutil.which('node'):
        pytest.skip('Node needed for actual null-slot rendering')
    b=bundle()
    for p in b['frames'][0]['players']:
        p.update(position=None,position_source=None,conditional_alive=False)
    b['frames'][0]['players'][0].update(position=[10,10],position_source='prior_only',conditional_alive=True)
    b['frames'][0]['players'][1].update(life_state='dead',conditional_alive=False)
    b['frames'][0]['players'][2].update(life_state='alive',conditional_alive=False)
    for i in (1,2):
        f=copy.deepcopy(b['frames'][0]);f.update(frame_id=f'frame{i}',video_ms=123+i*20)
        f['players'][0].update(position=None if i==1 else [90,90],position_source=None if i==1 else 'prior_only',conditional_alive=i!=1)
        b['frames'].append(f)
    before=copy.deepcopy(b)
    page=review(b,tmp_path/'null.html').read_text(encoding='utf8')
    payload=json.loads(re.search(r'type="application/json">(.*?)</script>',page,re.S)[1])
    script=re.search(r'<script>\s*(.*?)</script>',page,re.S)[1]
    harness=r'''
const vm=require('vm'),fs=require('fs'),data=JSON.parse(fs.readFileSync(0,'utf8'));
const points=[],paths=[],ctx=new Proxy({measureText:()=>({width:0}),
rect:(x,y)=>points.push([x,y]),moveTo:(x,y)=>paths.push([x,y]),lineTo:(x,y)=>paths.push([x,y])},
{get:(o,k)=>k in o?o[k]:(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
const els={};function el(id){return els[id]||(els[id]={value:id==='player'?'0':'reconstruction',
checked:id==='trails',textContent:id==='reconstruction-data'?JSON.stringify(data.payload):'',
width:660,height:660,dataset:{},append:()=>{},getContext:()=>ctx});}
const sandbox={document:{getElementById:el,createElement:()=>({style:{}})},Image:class{constructor(){this.complete=false;}},console};
vm.createContext(sandbox);vm.runInContext(data.script,sandbox);points.length=0;paths.length=0;
el('next').onclick();const missing={frame:el('frame').textContent,player:el('playerStatus').textContent,points:points.slice(),paths:paths.slice()};
el('player').value='2';el('player').onchange();const alive=el('playerStatus').textContent;
el('player').value='1';el('player').onchange();const dead=el('playerStatus').textContent;
el('next').onclick();process.stdout.write(JSON.stringify({missing,alive,dead,points,paths,frame:el('frame').textContent}));
'''
    result=subprocess.run(['node','-e',harness],input=json.dumps(dict(payload=payload,script=script)),capture_output=True,text=True,check=True)
    actual=json.loads(result.stdout)
    assert actual['missing']['player']=='位置未恢复'
    assert '已定位 0 人 / 已死亡 1 人 / 位置未恢复 9 人' in actual['missing']['frame']
    assert actual['missing']['points']==actual['missing']['paths']==[]
    assert actual['alive']=='位置未恢复' and actual['dead']=='已死亡'
    assert len(actual['points'])==1 and actual['paths']==[]
    assert '已定位 1 人 / 已死亡 1 人 / 位置未恢复 8 人' in actual['frame']
    assert b==before



def test_v3_review_shares_group_region_and_exposes_candidate_memberships_and_revisions(tmp_path):
    from test_trajectory_reconstruction_schema import v3_bundle
    b = v3_bundle()
    b['revisions'] = [{'revision_id': 'rev1', 'player_uid': '0', 'frame_id': 'frame',
                       'before_source': 'tracked', 'after_source': 'group_shared',
                       'reason': 'occlusion merge', 'evidence_ids': ['source-123']}]
    page = review(b, tmp_path / 'v3.html').read_text(encoding='utf-8')
    payload = json.loads(re.search(r'type="application/json">(.*?)</script>', page, re.S)[1])
    assert payload['bundle']['groups'][0]['candidate_member_uids'] == ['1', '2']
    assert payload['bundle']['revisions'][0]['before_source'] == 'tracked'
    assert 'renderedGroups.has(group.group_id)' in page
    assert 'membership_hypotheses' in page and 'group_evidence_ids' in page
    assert "extrapolated:[9,3,2,3]" in page
    assert 'DASH[q.position_source]' in page
    assert 'revisions,evidence:observations' in page


def test_moving_group_uses_current_native_point_and_region_in_viewer(tmp_path):
    import copy
    import shutil
    import subprocess
    from test_trajectory_reconstruction_schema import v3_bundle

    if not shutil.which('node'):
        pytest.skip('Node needed to execute self-contained viewer regression')
    b = v3_bundle()
    b['groups'][0]['end_video_ms'] = 523
    p = b['frames'][0]['players'][0]
    p.update(position=[30, 30], uncertainty={'radius_percent': 5})
    second = copy.deepcopy(b['frames'][0])
    second.update(frame_id='second', video_ms=523)
    second['players'][0].update(position=[70, 70], uncertainty={'radius_percent': 8})
    b['frames'].append(second)
    page = review(b, tmp_path / 'moving.html').read_text(encoding='utf-8')
    payload = json.loads(re.search(r'type="application/json">(.*?)</script>', page, re.S)[1])
    script = re.search(r'<script>\s*(.*?)</script>', page, re.S)[1]
    harness = r'''
const vm=require('vm'),fs=require('fs'),data=JSON.parse(fs.readFileSync(0,'utf8'));
const arcs=[],moves=[],ctx=new Proxy({measureText:()=>({width:0}),
arc:(x,y,r)=>{if(r===5)arcs.push([x,y]);},moveTo:(x,y)=>moves.push([x,y])},
{get:(o,k)=>k in o?o[k]:(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
const els={};function el(id){return els[id]||(els[id]={value:id==='player'?'0':'reconstruction',
checked:id==='uncertainty',textContent:id==='reconstruction-data'?JSON.stringify(data.payload):'',
width:660,height:660,dataset:{},append:()=>{},getContext:()=>ctx});}
const sandbox={document:{getElementById:el,createElement:()=>({style:{}})},
Image:class{constructor(){this.complete=false;}},console};vm.createContext(sandbox);
vm.runInContext(data.script,sandbox);
el('next').onclick();const rendering={arcs:arcs.slice(),moves:moves.slice()};
vm.runInContext('seekTarget={index:selected,video_ms:current.video_ms};lastPresentedMs=current.video_ms-20;presented(lastPresentedMs);',sandbox);
el('uncertainty').onchange();rendering.frameMatch=el('status').dataset.frameMatch;
rendering.mismatchWarning=el('status').textContent.includes('目标视频帧未匹配');
process.stdout.write(JSON.stringify(rendering));
'''
    result = subprocess.run(['node', '-e', harness], input=json.dumps({'payload': payload, 'script': script}),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)
    # Current group markers move from 30% to 70%, rather than staying at the
    # episode's static 50% summary. Radius supports start at 35% then 78%.
    assert actual['arcs'] == [[198, 198], [462, 462]]
    assert actual['moves'][0] == [231, 198]
    assert [514.8, 462] in actual['moves']
    assert actual['frameMatch'] == 'mismatched' and actual['mismatchWarning']


def test_native_seek_midpoints_use_variable_pts_intervals_and_media_duration():
    import shutil
    import subprocess
    from src.vod_enrichment.trajectory_reconstruction_review import _PAGE

    if not shutil.which('node'):
        pytest.skip('Node needed for native interval regression')
    function = re.search(r'function seekTimeMs\(index\)\{[^\n]+\}', _PAGE)[0]
    script = '''const F=[{round_uid:'r',video_ms:100},{round_uid:'r',video_ms:133},
{round_uid:'r',video_ms:200}],V={duration:Infinity};
''' + function + '''
const midpoints=F.map((_,i)=>seekTimeMs(i));V.duration=.23;
process.stdout.write(JSON.stringify({midpoints,lastBounded:seekTimeMs(2)}));'''
    result = subprocess.run(['node', '-e', script], capture_output=True, text=True, check=True)
    actual = json.loads(result.stdout)
    assert actual['midpoints'] == [116.5, 166.5, 233.5]
    assert actual['lastBounded'] == pytest.approx(229.999)


def test_viewer_partial_split_and_remerge_use_current_member_sets():
    import shutil
    import subprocess
    from src.vod_enrichment.trajectory_reconstruction_review import _PAGE

    if not shutil.which('node'):
        pytest.skip('Node needed for current group membership regression')
    function = re.search(r'function activeGroups\(\)\{[^\n]+\}', _PAGE)[0]
    script = '''const B={groups:[{group_id:'g',round_uid:'r',start_video_ms:100,end_video_ms:300,
member_uids:['0','1','2'],candidate_member_uids:[],provenance:{membership_timeline:[
{video_ms:100,member_uids:['0','1','2'],candidate_member_uids:[],membership_hypotheses:[['0','1','2']]},
{video_ms:200,member_uids:['0','1'],candidate_member_uids:[],membership_hypotheses:[['0','1']]},
{video_ms:300,member_uids:['0','1','2'],candidate_member_uids:[],membership_hypotheses:[['0','1','2']]}]}}]};
let current={round_uid:'r',video_ms:100};
''' + function + '''
const results=[100,200,300].map(t=>{current.video_ms=t;return activeGroups()[0].member_uids;});
process.stdout.write(JSON.stringify(results));'''
    result = subprocess.run(['node', '-e', script], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [['0', '1', '2'], ['0', '1'], ['0', '1', '2']]


@pytest.mark.parametrize('candidate_only', [False, True])
@pytest.mark.parametrize('anchored', [False, True])
def test_canvas_short_names_and_shared_counts_keep_full_evidence_and_one_marker(tmp_path, candidate_only, anchored):
    import copy
    import shutil
    import subprocess
    from test_trajectory_reconstruction_schema import v3_bundle

    if not shutil.which('node'):
        pytest.skip('Node needed for actual canvas text regression')
    b = v3_bundle()
    uid = {str(i): f'video-asset-round-player-{i:02d}' for i in range(10)}
    for i, roster in enumerate(b['roster']):
        roster.update(player_uid=uid[str(i)], name=['Alice', 'Bob', 'Cleo', 'Dante'][i] if i < 4 else f'Name{i}')
    group = b['groups'][0]
    group['group_id'] = 'internal-overlap-round-1234567890'
    for field in ('member_uids', 'candidate_member_uids'):
        group[field] = [uid[u] for u in group[field]]
    group['membership_hypotheses'] = [[uid[u] for u in h] for h in group['membership_hypotheses']]
    if candidate_only:
        group.update(member_uids=[], candidate_member_uids=[uid[str(i)] for i in range(3)])
    for i, player in enumerate(b['frames'][0]['players']):
        player.update(player_uid=uid[str(i)], life_state='alive', conditional_alive=False,
                      identity_status='assigned', position=[50+i*2, 60])
        if i < 2:
            player.update(position=[50, 50], position_source='group_shared', group_id=group['group_id'],
                          group_evidence_ids=['source-123'], identity_status='ambiguous')
    b['frames'][0]['players'][2]['identity_status'] = 'ambiguous'
    if anchored:
        for p in b['frames'][0]['players'][:2]:
            p.setdefault('provenance', {})['occlusion_anchor'] = {'applied': True}
        b['frames'][0]['players'][1]['position'] = [53, 50]
    before = copy.deepcopy(b)
    page = review(b, tmp_path/'short-labels.html').read_text(encoding='utf-8')
    assert b == before
    payload = json.loads(re.search(r'type="application/json">(.*?)</script>', page, re.S)[1])
    script = re.search(r'<script>\s*(.*?)</script>', page, re.S)[1]
    harness = r'''
const vm=require('vm'),fs=require('fs'),data=JSON.parse(fs.readFileSync(0,'utf8'));
const texts=[],arcs=[],ctx=new Proxy({measureText:()=>({width:0}),
fillText:(text)=>texts.push(text),arc:(x,y,r)=>{if(r===5)arcs.push([x,y]);}},
{get:(o,k)=>k in o?o[k]:(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
const els={};function el(id){return els[id]||(els[id]={value:id==='player'?data.payload.bundle.roster[0].player_uid:'reconstruction',
checked:id==='uncertainty',textContent:id==='reconstruction-data'?JSON.stringify(data.payload):'',
width:660,height:660,dataset:{},append:()=>{},getContext:()=>ctx});}
const sandbox={document:{getElementById:el,createElement:()=>({style:{}})},Image:class{constructor(){this.complete=false;}},console};
vm.createContext(sandbox);vm.runInContext(data.script,sandbox);
process.stdout.write(JSON.stringify({texts,arcs,detail:JSON.parse(el('detail').textContent)}));
'''
    result = subprocess.run(['node', '-e', harness], input=json.dumps(dict(payload=payload, script=script)),
                            capture_output=True, text=True, check=True)
    rendered = json.loads(result.stdout)
    expected = '重叠候选 ?3 人' if candidate_only else '重叠 1 人 + ?2'
    if anchored:
        assert 'Alice?' in rendered['texts'] and 'Bob?' in rendered['texts']
        assert rendered['arcs'] == [[330, 330], [349.8, 330]]
    else:
        assert expected in rendered['texts']
        assert rendered['arcs'] == [[330, 330]]
    assert 'Cleo?' in rendered['texts'] and 'Dante' in rendered['texts']
    assert all('internal-overlap' not in text and 'video-asset-round-player' not in text for text in rendered['texts'])
    assert rendered['detail']['player']['player_uid'] == uid['0']
    assert rendered['detail']['groups'][0]['group_id'] == group['group_id']
    assert rendered['detail']['groups'][0]['membership_hypotheses'] == group['membership_hypotheses']
    assert payload['bundle']['frames'][0]['players'][0]['position'] == before['frames'][0]['players'][0]['position']
