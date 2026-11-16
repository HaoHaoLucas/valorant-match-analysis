from pathlib import Path
from src.vod_enrichment.recognition_review import read
from src.vod_enrichment.recognition_review import check_source
import pytest


def test_new_reservations_are_disjoint_and_keep_protected_sources_out():
    data=read(Path(__file__).resolve().parents[1]/'src/vod_enrichment/recognition_source_splits.json')
    rows=data['sources']
    assert len({r['video_id'] for r in rows})==len(rows)
    assert {r['split'] for r in rows}=={'train','calibration','independent_test'}
    assert not {'270','272','274'} & {r['series_id'] for r in rows}
    for r in rows:
        if r['split']!='train':
            assert r['prediction_display_allowed'] is False
            assert r['gradient_training_allowed'] is False
        if r['split']=='independent_test':assert r['scoring_allowed'] is False


@pytest.mark.parametrize('args',[('912-m1','train',1),('912-m1','development',1),('910-m1','development',1)])
def test_reserved_sources_cannot_enter_another_split(args):
    with pytest.raises(ValueError,match='locked allocation'):check_source(*args)
