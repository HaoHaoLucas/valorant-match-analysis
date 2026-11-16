import pytest
from src.vod_enrichment.trajectory_stage1_guard import independent_files


def test_independent_files_blocks_rib_and_reference_then_restores(tmp_path):
    rib=tmp_path/'rib';rib.mkdir()
    replay=rib/'map.json';replay.write_text('replay')
    reference=tmp_path/'reference.json';reference.write_text('labels')
    video=tmp_path/'video.bin';video.write_bytes(b'video')
    with independent_files(roots=[rib],files=[reference]):
        assert video.read_bytes()==b'video'
        for path in (replay,reference):
            with pytest.raises(PermissionError,match='Independent inference blocked'):
                path.read_bytes()
    assert replay.read_text()=='replay'
