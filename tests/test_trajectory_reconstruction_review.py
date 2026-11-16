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
