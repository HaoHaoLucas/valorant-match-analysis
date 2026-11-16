from copy import deepcopy

import pytest

from src.vod_enrichment.hud_card_pilot import validate_partition


def rows():
    return [dict(map_id='270-m1', round_num=i+1, original_split='train',
                 group=f'270-m1:r{i+1}', native_sha256=str(i),
                 role='train' if i<2 else 'validation',
                 label=('alive_visible','dead_visible')[i%2]) for i in range(4)]


def test_pilot_accepts_grouped_binary_data():
    validate_partition(rows())


@pytest.mark.parametrize('change', ['event', 'pixels', 'protected', 'development', 'third_class'])
def test_pilot_rejects_leakage_and_unsupported_labels(change):
    data=deepcopy(rows())
    if change=='event':data[2]['group']=data[0]['group']
    if change=='pixels':data[2]['native_sha256']=data[0]['native_sha256']
    if change=='protected':data[0].update(map_id='270-m1',round_num=13)
    if change=='development':data[0].update(map_id='274-m1',original_split='development')
    if change=='third_class':data[0]['label']='unreadable_or_transition'
    with pytest.raises(ValueError):validate_partition(data)


def test_pilot_requires_both_classes_in_validation():
    data=rows();data[3]['label']='alive_visible'
    with pytest.raises(ValueError):validate_partition(data)
