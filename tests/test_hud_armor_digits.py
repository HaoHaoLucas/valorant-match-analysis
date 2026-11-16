from copy import deepcopy
import cv2
import numpy as np
import pytest
from src.vod_enrichment.hud_armor_digits import ArmorGlyphReader,LAYOUT_SHA256


@pytest.fixture
def glyphs(tmp_path):
    directory=tmp_path/'src/valoscribe/templates/health_digits';directory.mkdir(parents=True)
    native={}
    for digit in range(10):
        im=np.zeros((18,16),np.uint8)
        cv2.putText(im,str(digit),(1,13),cv2.FONT_HERSHEY_SIMPLEX,.45,255,1,cv2.LINE_8)
        y,x=np.where(im>0);im=im[y.min():y.max()+1,x.min():x.max()+1]
        im=cv2.resize(im,(6,10),interpolation=cv2.INTER_NEAREST)
        native[str(digit)]=im
        cv2.imwrite(str(directory/f'{digit}.png'),cv2.resize(im,(18,30),interpolation=cv2.INTER_NEAREST))
    return ArmorGlyphReader(tmp_path,LAYOUT_SHA256),native


def card(text,native):
    im=np.zeros((32,40,3),np.uint8)
    for i,digit in enumerate(text):
        im[10:20,13+i*8:19+i*8]=native[digit][:,:,None]
    return im


def test_both_native_sides_recover_tens_without_mutating_base(glyphs):
    reader,native=glyphs;base=dict(value=7,score=.9)
    image=card('17',native);before=image.copy()
    for _side in ('left','right'):
        result=reader.refine(base,image,phase='active',card_visible=True)
        assert result['value']==17
        assert result['original_numeric_reading']==base
        assert not result['glyph_candidate']['accepted']
        assert len(result['glyph_candidate']['observations'])==2
    assert base==dict(value=7,score=.9) and np.array_equal(image,before)


def test_blank_death_buy_unsupported_layout_and_out_of_range_do_not_invent_zero(glyphs):
    reader,native=glyphs;base=dict(value=None,reason='unreadable')
    assert reader.refine(base,np.zeros((32,40,3),np.uint8),phase='active',card_visible=True)==base
    for phase,visible in [('preround',True),('active',False),('unverified',True)]:
        assert reader.refine(base,card('17',native),phase=phase,card_visible=visible)==base
    assert reader.refine(base,card('77',native),phase='active',card_visible=True)==base
    reader.layout_sha256='unsupported'
    assert reader.refine(base,card('17',native),phase='active',card_visible=True)==base


def test_fragmented_or_three_digit_regions_keep_original_candidate(glyphs):
    reader,native=glyphs;base=dict(value=25)
    im=np.zeros((32,40,3),np.uint8)
    for i in range(3):im[10:20,8+i*8:14+i*8]=native['1'][:,:,None]
    assert reader.refine(deepcopy(base),im,phase='active',card_visible=True)==base
