import hashlib
import json

import pytest
from PIL import Image

from src.vod_enrichment.trajectory_route_readability_refit import training_crops


def manifest(tmp_path, held_series="second", hold_pixel=30, duplicate=None):
    rows = []
    for series, split, value, label in (
        ("first", "train", 10, None), ("first", "train", 10, 1),
        ("first", "train", 20, 0), (held_series, "test", hold_pixel, None),
    ):
        image = Image.new("RGB", (8, 8), (value, value, value))
        path = tmp_path / f"{value}.png"
        image.save(path)
        rows.append(dict(series=series, split=split, label=label, path=path.name,
                         digest=hashlib.sha256(image.tobytes()).hexdigest()))
    if duplicate is not None:
        rows.append(dict(rows[1], label=duplicate))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(rows))
    return path


def test_uncertain_repeat_does_not_hide_reviewed_native_crop(tmp_path):
    _, labels = training_crops(manifest(tmp_path, duplicate=1))
    assert labels == [1, 0]


@pytest.mark.parametrize("options,reason", [
    ({"held_series": "first"}, "disjoint"),
    ({"hold_pixel": 10}, "disjoint"),
    ({"duplicate": 0}, "Conflicting"),
])
def test_rejects_overlap_and_conflicting_reviews(tmp_path, options, reason):
    with pytest.raises(ValueError, match=reason):
        training_crops(manifest(tmp_path, **options))
