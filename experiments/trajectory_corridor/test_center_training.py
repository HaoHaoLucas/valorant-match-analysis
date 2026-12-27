"""Small CPU checks. No match, checkpoint or network access is required."""

from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace

import numpy as np
import pytest

from .center_training import (
    MaskedDetectionLoss,
    classification_mask,
    point_loss,
    point_model,
    predict_centers,
    supervision,
    training_sample,
    yolo_batch,
)


def test_spatial_labels_are_independent_from_signal_and_ownership():
    xy = [[10, 10], [12, 10], [24, 10], [34, 10], [55, 10], [85, 10]]
    anchors = [[10, 10, 0.8], [24, 10, 0.7]]
    plan = supervision(xy, [True, True, True, True, True, False], anchors)
    # An extremely close pair is ambiguous even with a box strictly nearer one.
    assert plan.known.tolist() == [False, False, True, False, True, False]
    assert plan.missed.tolist() == [False, False, False, True, True, True]
    np.testing.assert_array_equal(plan.xy, xy)


def test_no_detections_and_tied_detections_do_not_imply_background():
    no_box = supervision([[8, 8], [14, 8]], [True, True], [])
    assert not no_box.known.any()
    assert no_box.missed.all()
    tie = supervision(no_box.xy, [True, True], [[11, 8, 0.9]])
    assert not tie.known.any()
    assert tie.missed.sum() == 1


def test_overlapping_unknown_masks_restore_peaks_without_averaging_collisions():
    xy = [[16, 16], [16.4, 16.8], [22.25, 16.5]]
    plan = supervision(xy, [False, False, True], [[22, 16, 0.7]])
    src = np.full((64, 64, 3), 17, dtype=np.uint8)
    im, labels, weights, offsets, unique = training_sample(src, plan)
    assert im.shape == (288, 288, 3)
    np.testing.assert_array_equal(im[:64, :64], src)
    assert np.all(im[64:] == 114)
    assert unique[8, 8] == 0
    np.testing.assert_array_equal(offsets[:, 8, 8], [0, 0])
    np.testing.assert_array_equal(weights[:, 8, 8], [1, 0])
    np.testing.assert_array_equal(weights[:, 8, 9], [0, 0])
    np.testing.assert_array_equal(weights[:, 8, 11], [1, 1])
    np.testing.assert_array_equal(labels[:, 8, 11], [1, 1])
    np.testing.assert_allclose(offsets[:, 8, 11], [-0.375, -0.25])
    assert unique[8, 11] == 1


def test_native_local_crop_never_trains_outer_locations_as_negatives():
    base = [[7, 7, 0.8]]
    plan = supervision([[7, 7], [15, 7], [25, 7]], [True, False, True], base)
    src = np.zeros((40, 40, 3), dtype=np.uint8)
    image, y, w, _, _ = training_sample(src, plan, base=base, anchor=0)
    assert image.shape == (40, 40, 4)
    np.testing.assert_array_equal(image[0, 0], [114, 114, 114, 0])
    np.testing.assert_array_equal(image[20, 20], [0, 0, 0, 255])
    assert (y[0] == 1).sum() == 2
    assert (y[1] == 1).sum() == 1 and y[1, 10, 14] == 1
    assert np.all(w[:, 0, 0] == 0)
    assert np.all(w[:, 10, 14] == 1)
    flipped = training_sample(src, plan, base=base, anchor=0, flip=True)
    np.testing.assert_array_equal(flipped[0], image[:, ::-1])
    assert flipped[1][1, 10, 6] == 1
    assert not src.any()


def test_invalid_training_inputs_are_rejected():
    with pytest.raises(ValueError):
        supervision([], [], [])
    with pytest.raises(ValueError):
        supervision([[10, 10]], [1], [])
    with pytest.raises(ValueError):
        supervision([[10, 10]], [True], [[1, 2, np.nan]])
    plan = supervision([[2, 2]], [False], [])
    with pytest.raises(ValueError):
        training_sample(np.zeros((32, 32, 3), np.uint8), plan)


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(n)


@pytest.mark.parametrize("local", [False, True])
def test_model_trains_both_heatmaps_and_masked_offsets(torch_cpu, local):
    torch = torch_cpu
    base = [[15, 15, 0.92]]
    data = np.full((64, 64, 3), 127, dtype=np.uint8)
    plan = supervision([[15, 15], [23, 15]], [True, False], base)
    kwargs = dict(base=base, anchor=0) if local else {}
    sample = training_sample(data, plan, **kwargs)
    pixels, *targets = [torch.from_numpy(v[None]) for v in sample]
    with torch.random.fork_rng(devices=[]):
        model = point_model(local=local)
        pred = model(pixels)
        pred.retain_grad()
        loss, parts = point_loss(pred, *targets)
        loss.backward()
    assert bool(torch.isfinite(parts).all()) and parts.shape == (3,)
    assert torch.count_nonzero(pred.grad[:, :2][targets[1] == 0]).item() == 0
    assert (
        torch.count_nonzero(pred.grad[:, 2:] * (1 - targets[-1][:, None])).item() == 0
    )
    assert torch.count_nonzero(model.output.weight.grad).item() > 0


def test_image_only_decoder_bounds_locality_and_incumbent_spacing(torch_cpu):
    torch = torch_cpu

    class Fixed(torch.nn.Module):
        def __init__(self, local):
            super().__init__()
            self.local = local

        def forward(self, x):
            n, h, w, _ = x.shape
            out = torch.zeros(n, 4, h // 2, w // 2)
            out[:, :2] = -20
            out[:, :2, 10, [10, 14, 19]] = 4
            out[:, :2, 2, 1] = 0
            return out

    image = np.zeros((36, 36, 3), np.uint8)
    local = Fixed(True).eval()
    assert predict_centers(local, [image], threshold=0.5, bases=[[]]) == [[]]
    base = [[[20, 20, 0.9]]]
    (added,) = predict_centers(local, [image], threshold=0.5, bases=base)
    assert [p[:2] for p in added] == [[29, 21]]
    full = Fixed(False).eval()
    (dense,) = predict_centers(full, [image], threshold=0.5)
    assert [p[:2] for p in dense] == [[21, 21], [29, 21]]
    assert predict_centers(full, [image], threshold=1.0) == [[]]
    with pytest.raises(ValueError):
        predict_centers(full, [image], threshold=0.5, bases=base)
    with pytest.raises(ValueError):
        predict_centers(local.train(), [image], threshold=0.5, bases=base)


def test_yolo_mask_ignores_unknown_fg_and_nearby_unassigned_anchors(torch_cpu):
    torch = torch_cpu
    anchors = torch.tensor([[16, 16], [26, 16], [38, 16], [39, 16], [0, 0]])
    boxes = torch.tensor([[[10, 10, 22, 22], [20, 10, 32, 22], [0, 0, 0, 0]]])
    valid = torch.tensor([[[True], [True], [False]]])
    fg = torch.tensor([[True, True, False, False, False]])
    assigned = torch.tensor([[0, 1, 0, 0, 0]])
    known = torch.tensor([[True, False, False]])
    result = classification_mask(anchors, boxes, valid, fg, assigned, known)
    assert result.flatten().tolist() == [True, False, False, True, True]


def test_yolo_batch_preserves_order_color_and_native_box_diameter(torch_cpu):
    pytest.importorskip("cv2")
    image = np.full((64, 64, 3), (0, 0, 255), np.uint8)
    a = supervision([[8, 8], [40, 40]], [True, False], [])
    b = supervision([[32, 32]], [True], [])
    pixels, batch = yolo_batch([image, image], [a, b])
    assert list(pixels.shape) == [2, 3, 640, 640]
    assert pixels[0, :, 0, 0].tolist() == [1, 0, 0]
    assert batch["known"].tolist() == [[True, False], [True, False]]
    assert batch["batch_idx"].tolist() == [0, 0, 1]
    assert batch["bboxes"][-1].tolist() == [0.5, 0.5, 12 / 64, 12 / 64]


def test_pinned_yolo_hook_keeps_unknown_regression_gradients(
    torch_cpu, tmp_path, monkeypatch
):
    try:
        tested = version("ultralytics") == "8.3.203"
    except PackageNotFoundError:
        tested = False
    if not tested:
        pytest.skip("Optional integration test uses ultralytics 8.3.203")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    torch = torch_cpu
    model = torch.nn.Linear(1, 1)
    model.model = [SimpleNamespace(nc=1, stride=[8, 16, 32], reg_max=16)]
    model.args = {}
    criterion = MaskedDetectionLoss(model)
    feat = [torch.zeros(1, 65, n, n, requires_grad=True) for n in [4, 2, 1]]
    batch = dict(
        known=torch.tensor([[False]]),
        batch_idx=torch.tensor([0.0]),
        cls=torch.zeros(1, 1),
        bboxes=torch.tensor([[0.5, 0.5, 0.9, 0.9]]),
    )
    loss, parts = criterion(feat, batch)
    assert parts[1].item() == 0
    loss.backward()
    assert all(level.grad[:, -1].abs().sum().item() == 0 for level in feat)
    assert sum(level.grad[:, :-1].abs().sum().item() for level in feat) > 0
