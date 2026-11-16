from pathlib import Path

import pytest

from src.vod_enrichment import smoke_source_recovery as recovery, store


def interrupted_fixture(root):
    av=pytest.importorskip('av')
    import numpy as np
    path=root/'media'/'test.mp4.part';path.parent.mkdir()
    with av.open(str(path),'w',format='mp4') as output:
        stream=output.add_stream('mpeg4',rate=10)
        stream.width=64;stream.height=64;stream.pix_fmt='yuv420p'
        stream.codec_context.gop_size=10
        for i in range(45):
            frame=av.VideoFrame.from_ndarray(np.full((64,64,3),i*5,np.uint8),format='rgb24')
            for packet in stream.encode(frame):output.mux(packet)
        for packet in stream.encode():output.mux(packet)
    return path


def test_recovery_preserves_frames_and_pts_and_records_partial_source(tmp_path):
    av=pytest.importorskip('av')
    source=interrupted_fixture(tmp_path);original=recovery.sha256(source)
    result=recovery.recover(source,1500,'https://youtu.be/test',tmp_path)
    assert result['original_download_complete'] is False
    assert result['validation']['last_frame_ms']>=1400
    assert recovery.sha256(source)==original
    assert store.asset_path(result['asset_id'],tmp_path)==Path(result['output'])
    with av.open(str(source)) as a,av.open(result['output']) as b:
        for original,copy in zip(a.decode(video=0),b.decode(video=0)):
            assert original.pts*original.time_base==copy.pts*copy.time_base
            assert (original.to_ndarray()==copy.to_ndarray()).all()
    assert recovery.recover(source,1500,'https://youtu.be/test',tmp_path)==result


def test_short_source_is_never_registered_as_complete_prefix(tmp_path):
    source=interrupted_fixture(tmp_path)
    with pytest.raises(ValueError,match='ended before'):
        recovery.recover(source,7000,'https://youtu.be/test',tmp_path)
    assert not (tmp_path/'assets.json').exists()
    assert list((tmp_path/'media').glob('*.unverified.mp4'))
