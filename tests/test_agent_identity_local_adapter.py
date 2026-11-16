import pytest
from PIL import Image

from src.vod_enrichment.agent_identity_local_adapter import human_square, targets
from src.vod_enrichment.agent_identity_square import digest


def test_human_circle_uses_verified_frame_pixels(tmp_path):
    frame = Image.new('RGB', (30, 30))
    frame.putdata([(x*8, y*8, 50) for y in range(30) for x in range(30)])
    path = tmp_path/'frame.png'
    frame.save(path)
    original = dict(center_confirmed=True, center_px=[15, 15], diameter_px=10,
                    source_image_path=str(path), source_image_sha256=digest(path),
                    crop_metadata=dict(version='agent-crop-1', center=[15, 15], diameter=10,
                                       native_box=[8, 8, 22, 22]))
    square, crop = human_square(original, frame.crop((8, 8, 22, 22)))
    assert square.size == (11, 11)
    assert square.tobytes() == frame.crop((10, 10, 21, 21)).tobytes()
    assert crop['old_patch_reproduced_exactly']
    with pytest.raises(ValueError, match='coordinates'):
        human_square(original, frame.crop((7, 7, 21, 21)))
    original['source_image_sha256'] = 'bad'
    with pytest.raises(ValueError, match='hash'):
        human_square(original, frame.crop((8, 8, 22, 22)))


def test_legacy_patch_square_padding_preserves_every_pixel():
    patch = Image.new('RGB', (5, 3), (18, 47, 90))
    square, crop = human_square({'box': [100, 100, 105, 103]}, patch)
    assert square.size == (5, 5)
    assert square.crop((0, 1, 5, 4)).tobytes() == patch.tobytes()
    assert square.getpixel((0, 0)) == (127, 127, 127)
    assert crop['center_xy'] is None
    assert crop['scale_verified'] is False


def test_targets_keep_vyse_and_never_invent_nonplayer_for_unknown():
    vyse = targets(dict(agent='vyse', is_player=True, agent_readable=True))
    assert vyse['identity_eligible'] and vyse['target_masks']['agent']
    for name in ('other', 'unknown', None, 'miks'):
        row = targets(dict(agent=name, is_player=True, agent_readable=True))
        assert row['agent'] is None and row['is_player'] is True
        assert not row['target_masks']['agent']
    nonplayer = targets(dict(agent=None, is_player=False, agent_readable=False))
    assert nonplayer['target_masks']['agent']
    assert not nonplayer['target_masks']['readability']
    unreadable = targets(dict(agent=None, is_player=True, agent_readable=False))
    assert not unreadable['target_masks']['agent']
    assert unreadable['readability'] == 'unreadable'
