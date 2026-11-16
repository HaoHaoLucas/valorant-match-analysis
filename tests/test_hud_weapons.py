from pathlib import Path
import cv2
import numpy as np
from src.vod_enrichment.hud_weapons import WeaponReader,WEAPON_IDS,normalized,CONFIG,segment_weapon
from src.vod_enrichment.recognition_review import read
from src.vod_enrichment.hud_information import HudInformation


LAYOUT=Path(__file__).resolve().parents[1]/'src/vod_enrichment/hud_americas2026.json'


def fixture_reader(weapon='classic'):
    mask=np.zeros((17,90),np.uint8);mask[3:7,20:60]=1;mask[7:14,48:56]=1
    r=WeaponReader.__new__(WeaponReader)
    r.config=read(CONFIG);r.pin={'version':'fixture'};r.layout_sha256='5eb7f8f6855314dae5c6cc7530b6b3ac4b7105146aa8fcdbcb6a4c86e96948eb'
    r.templates={weapon:normalized(mask)};r.class_info={x['id']:x for x in r.config['classes']}
    y,x=np.where(mask);r.alpha_templates={weapon:(mask[y.min():y.max()+1,x.min():x.max()+1]*255)}
    image=np.repeat((mask*255)[:,:,None],3,axis=2)
    return r,image


def test_fixed_classes_exclude_chamber_skills_and_keep_bandit_separate():
    assert len(WEAPON_IDS)==21
    assert {'classic','bandit','outlaw','warden','melee'}<=WEAPON_IDS
    assert not {'headhunter','tour_de_force','spike','unknown'}&WEAPON_IDS


def test_native_both_sides_map_to_same_gun_without_mirroring_evidence():
    r,image=fixture_reader();before=image.copy()
    for side,source in [('right',image),('left',cv2.flip(image,1))]:
        result=r.read(source,side=side,phase='active',card_visible=True)
        assert result['value']=='classic' and result['score']==1
    assert np.array_equal(image,before)


def test_blank_death_layout_and_version_never_invent_a_weapon():
    r,image=fixture_reader('warden')
    for date in (None,'2026-09-05'):
        result=r.read(image,side='right',phase='active',card_visible=True,match_date=date)
        assert result['value'] is None and result['display_state']=='version_incompatible'
    assert r.read(image,side='right',phase='active',card_visible=True,match_date='2026-10-01')['value']=='warden'
    assert r.read(image,side='right',phase='active',card_visible=False)['value'] is None
    assert r.read(image,side='right',phase='unverified',card_visible=True)['value'] is None
    result=r.read(np.zeros_like(image),side='right',phase='active',card_visible=True)
    assert result['value'] is None and result['display_state']=='not_displayed'


def test_adapter_keeps_weapon_when_life_unknown_but_excludes_skill_names(tmp_path):
    adapter=HudInformation(LAYOUT,[],tmp_path/'evidence',asset_id='fixture')
    frame=np.zeros((1080,1920,3),np.uint8)
    row=adapter.observe(frame,dict(video_ms=0,layout='active',slots=[dict(weapon=dict(value='bandit'))]))
    fields=row['slots'][0]['fields'];assert fields['life']['value'] is None
    assert fields['weapon']['value']=='bandit' and fields['weapon']['crop']['native']
    row=adapter.observe(frame,dict(video_ms=200,layout='active',slots=[dict(weapon=dict(value='tour_de_force'))]))
    assert row['slots'][0]['fields']['weapon']['value'] is None


def test_expanded_native_weapon_roi_retains_magazine_on_both_sides(tmp_path):
    from src.vod_enrichment.hud_information import native_regions
    config=read(LAYOUT);frame=np.zeros((1080,1920,3),np.uint8)
    for index in (0,5):
        regions=native_regions(config,'active',index,frame.shape)
        x,y,w,h=regions['weapon'];nx,ny,nw,nh=regions['weapon_icon']
        assert (nx,nw)==(x,w) and ny<y and ny+nh>y+h
        frame[y+2:y+24,x+30:x+35]=255
        assert np.count_nonzero(frame[ny:ny+nh,nx:nx+nw])>np.count_nonzero(frame[y:y+h,x:x+w])
    adapter=HudInformation(LAYOUT,[],tmp_path/'evidence',asset_id='fixture')
    result=adapter.observe(frame,dict(video_ms=0,layout='active',slots=[dict(weapon=dict(value='classic',config={'roi':'weapon_icon'}))]))
    slot=result['slots'][0]
    assert slot['fields']['weapon']['crop']['box_px'][3]==32
    assert slot['crops']['weapon']['box_px'][3]==17


def test_detached_stock_is_kept_without_currency_text_or_artificial_bridges():
    mask=np.zeros((32,90),np.uint8)
    mask[5:10,25:60]=1;mask[10:23,45:52]=1  # body
    mask[7:15,15:22]=1  # detached stock, three-pixel gap
    mask[20:30,62:67]=1  # nearby currency below body
    mask[7:15,5:12]=1  # would join stock through a transitive chain
    mask[5,23]=1  # compression speck
    original=mask.copy();actual,info=segment_weapon(mask)
    assert actual[7:15,15:22].all()
    assert not actual[20:30,62:67].any()
    assert not actual[7:15,5:12].any()
    assert not actual[:,22:25].any()  # no bridge/speck pixels inserted
    assert len(info['kept_labels'])==2
    assert np.all(actual<=mask) and np.array_equal(mask,original)


def test_fragment_selection_is_mirror_symmetric_and_blank_stays_unknown():
    mask=np.zeros((32,90),np.uint8)
    mask[5:11,25:65]=1;mask[7:18,15:22]=1
    a,_=segment_weapon(mask);b,_=segment_weapon(cv2.flip(mask,1))
    assert np.array_equal(a,cv2.flip(b,1))
    assert segment_weapon(np.zeros_like(mask))[0] is None


def test_pair_gray_verifier_requires_shape_and_gray_agreement(monkeypatch):
    import src.vod_enrichment.hud_weapons as module
    r,image=fixture_reader();other=r.alpha_templates['classic'].copy();other[5,5]=255
    r.alpha_templates['bandit']=other
    r.alpha_templates['sheriff']=np.full((12,12),255,np.uint8)
    scores={id(r.alpha_templates['classic']):.95,id(other):.8,id(r.alpha_templates['sheriff']):.7}
    monkeypatch.setattr(module,'local_gray_score',lambda query,alpha:dict(score=scores[id(alpha)],phase_px=[0,0],regions=[1,1,1]))
    result=r.read(image,side='right',phase='active',card_visible=True)
    assert result['value']=='classic' and result['pair_verifier']['accepted']
    # A strong distractor vetoes the pair, rather than forcing Classic/Bandit.
    scores[id(r.alpha_templates['sheriff'])]=.99
    assert r.read(image,side='right',phase='active',card_visible=True)['value'] is None
    scores[id(r.alpha_templates['sheriff'])]=.7;scores[id(other)]=.94
    assert r.read(image,side='right',phase='active',card_visible=True)['value'] is None


def test_local_gray_match_uses_subpixel_variants_and_rejects_blank():
    from src.vod_enrichment.hud_weapons import local_gray_score
    r,image=fixture_reader();alpha=r.alpha_templates['classic']
    rendered=cv2.warpAffine(alpha.astype(np.float32),np.float32([[1,0,.25],[0,1,-.5]]),(alpha.shape[1],alpha.shape[0]))
    before=rendered.copy();result=local_gray_score(rendered,alpha)
    assert result['score']>.99 and result['phase_px']==[.25,-.5]
    assert np.array_equal(rendered,before)
    assert local_gray_score(np.zeros_like(rendered),alpha) is None
