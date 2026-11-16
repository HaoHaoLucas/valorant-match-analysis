"""Vision unit checks; real-frame smoke tests are calibration-only, never held-out accuracy."""
import json
import math
from pathlib import Path
import pytest

cv2=pytest.importorskip('cv2')
np=pytest.importorskip('numpy')
from src.vod_enrichment.rings import read_ring
from src.vod_enrichment.vision import parse_points,project
from src.vod_enrichment.pipeline import ultimate_records


def drawn_ring(lit,empty=False):
    frame=np.full((100,100,3),70,np.uint8)
    if not empty:
        for i in range(8):
            color=(250,250,250) if i in lit else (10,10,10)
            cv2.ellipse(frame,(50,50),(20,20),0,-90+i*45+12,-90+(i+1)*45-12,color,3)
    cv2.circle(frame,(50,50),5,(255,255,255),-1)
    return frame


def test_ring_counts_and_missing_meter_are_distinct():
    config={'cx':50,'cy':50,'radius':20,'required':8,'phase':math.pi/8}
    for n in (0,1,4,7):assert read_ring(drawn_ring(range(n)),config)['points']==n
    assert read_ring(drawn_ring([],empty=True),config) is None
    assert read_ring(drawn_ring([0,2,3]),config) is None
    assert read_ring(np.zeros((100,100,3),np.uint8),config) is None


def test_text_and_coordinate_candidates_do_not_guess():
    assert parse_points(' 7 / 9 ')==(7,9)
    assert parse_points('O / 9') is None
    assert parse_points('9 / 7') is None
    assert project([[10,20]],[[1,0,0],[0,1,0],[0,0,1]])==[[10,20]]
    assert project([[-1,20]],[[1,0,0],[0,1,0],[0,0,1]]) is None


def test_timeline_never_merges_over_hidden_video():
    state={'points':3,'required':8,'ready':False,'active':None,'score':.8}
    samples=[{'video_ms':1000+t,'action_ms':t,'ultimate':[s]} for t,s in [(0,state),(200,state),(400,None),(1000,state)]]
    rows=ultimate_records(samples,[{'player_id':'1','cx':50,'cy':50,'required':8}],'asset',16.7,1000)
    assert [(r['start_ms'],r['end_ms'],r['points']) for r in rows]==[(0,400,3),(400,600,None),(1000,1200,3)]


def test_calibration_frame_regression_and_real_pts():
    from src.vod_enrichment.store import ROOT,asset_path
    from src.vod_enrichment.media import frames
    image=ROOT/'research/calibration-120s.png';config_path=ROOT/'configs/270-m1.json'
    if not image.exists() or not config_path.exists():pytest.skip('Local pilot media not installed')
    config=json.loads(config_path.read_text())
    actual=[read_ring(cv2.imread(str(image)),s) for s in config['slots']]
    expected=[1,1,1,2,4,3,2,1,2,1]
    assert [s['points'] if s else None for s in actual]==expected
    decoded=list(frames(asset_path(config['video']['asset_id']),120000,121000,5))
    assert len(decoded)==5
    assert all(199<=b[0]-a[0]<=218 for a,b in zip(decoded,decoded[1:]))
    assert any(abs(t-round(t))>.01 for t,_ in decoded)
