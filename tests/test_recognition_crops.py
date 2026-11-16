import numpy as np
from src.vod_enrichment.recognition_crops import agent_crop, hud_card
from src.vod_enrichment.team_binding import TeamBindings


def test_native_crop_soft_rgb_texture_and_ring_sectors_preserve_geometry():
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    frame[:] = [10, 20, 240]
    result = agent_crop(frame, (30, 20), 20)
    assert result['texture_rgb'].shape == (128, 128, 3)
    assert result['native_bgr'][0, 0].tolist() == [10, 20, 240]
    assert result['texture_rgb'][64, 64].tolist() == [240, 20, 10]
    assert len(result['ring']) == 8
    assert all(s['visible_pixels'] for s in result['ring'])
    assert result['metadata']['transform']['scale_xy'][0] == result['metadata']['transform']['scale_xy'][1]


def test_clipped_crop_padding_is_not_counted_as_ring_evidence():
    frame = np.full((40, 40, 3), [0, 0, 255], dtype=np.uint8)
    result = agent_crop(frame, (0, 0), 20)
    assert sum(s['visible_pixels'] for s in result['ring']) < sum(s['sample_pixels'] for s in result['ring'])
    assert result['metadata']['native_box'][:2] == [0, 0]


def test_card_name_mask_and_aspect_ratio_padding():
    frame = np.full((20, 80, 3), 255, dtype=np.uint8)
    output, meta = hud_card(frame, (0, 0, 80, 20), size=128)
    assert (output == 127).all()
    assert meta['transform']['padding'] == [0, 48, 0, 48]
    assert (frame == 255).all()


def test_team_mapping_survives_absence_revokes_conflict_immediately():
    t = TeamBindings()
    obs = dict(colour='red', team_uid='one', identity_verified=True)
    assert t.observe(0, [obs], layout='active')['red']['team_uid'] == 'one'
    assert 'red' in t.observe(200, [], layout='active')
    assert not t.observe(400, [dict(obs, team_uid='two')], layout='active')
    assert t.intervals[0]['end_ms'] == 400
    assert not t.observe(600, [], layout='preround')


def test_same_team_cannot_have_two_colours():
    t = TeamBindings()
    assert not t.observe(0, [dict(colour=c, team_uid='one', identity_verified=True)
                             for c in ('red', 'teal')], layout='active')
