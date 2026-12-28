import numpy as np
import pytest

from .visibility_heads import classifier_crops, loss_terms, make_heads, objectives
from .visibility_tasks import augmented_offset


torch = pytest.importorskip("torch")


@pytest.mark.parametrize("side", [13, 14, 24])
def test_classifier_preserves_native_pixels_and_uses_explicit_input_scale(side):
    cv2 = pytest.importorskip("cv2")
    batch = np.arange(2 * side * side * 3, dtype=np.uint8).reshape(2, side, side, 3)
    original = batch.copy()
    batch.flags.writeable = False
    result = classifier_crops(batch, input_side=14)
    assert result.shape == (2, 14, 14, 3) and result.dtype == np.uint8
    assert not np.shares_memory(result, batch)
    for before, after in zip(batch, result, strict=True):
        mode = cv2.INTER_AREA if side > 14 else cv2.INTER_LINEAR
        assert np.array_equal(after, cv2.resize(before, (14, 14), interpolation=mode))
    result.fill(0)
    assert np.array_equal(batch, original)
    assert classifier_crops(batch[:0], input_side=14).shape == (0, 14, 14, 3)


def test_classifier_rejects_invalid_scale_and_wrong_pixel_contract():
    pytest.importorskip("cv2")
    batch = np.zeros((2, 16, 16, 3), dtype=np.uint8)
    for side in (0, -1, None, True, 14.0):
        with pytest.raises(ValueError, match="positive"):
            classifier_crops(batch, input_side=side)
    for bad in (batch[0], batch[..., 0], batch[:, :8], batch.astype(float), batch[:, :0, :0]):
        with pytest.raises(ValueError, match="square"):
            classifier_crops(bad, input_side=14)


def batch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        z = torch.randn(4, 2, 1, 2, requires_grad=True)
        main = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 3))
        aux = make_heads(4)
    targets = {
        "identity": torch.tensor([2, -1, -1, -1]),
        "team_color": torch.tensor([-1, 0, -1, -1]),
        "readability": torch.tensor([-1, 1, -1, -1]),
        "visibility": torch.tensor([-1, 3, -1, -1]),
        "offset_proxy": torch.tensor([[float("nan"), 0], [0, 0], [.7, 1.2], [0, 0]]),
    }
    masks = {k: v >= 0 for k, v in targets.items() if k != "offset_proxy"}
    masks["offset_proxy"] = torch.tensor([False, False, True, False])
    return z, main, aux, targets, masks


def test_auxiliary_rows_do_not_receive_identity_or_unknown_offset_gradients():
    z, main, aux, targets, masks = batch()
    losses = loss_terms("joint_offset", z, main, aux, targets, masks)
    assert set(losses) == set(targets)
    expected = torch.nn.functional.cross_entropy(main(z[:1]), targets["identity"][:1], label_smoothing=.025)
    assert torch.equal(expected, losses["identity"])
    grad, = torch.autograd.grad(losses["identity"], z, retain_graph=True)
    assert grad[0].abs().sum() > 0 and torch.count_nonzero(grad[1:]) == 0
    sum(losses.values()).backward()
    assert torch.isfinite(z.grad).all()
    assert (z.grad[:3].abs().flatten(1).sum(1) > 0).all()
    assert torch.count_nonzero(z.grad[3]) == 0


def test_matched_control_ignores_auxiliary_loss_and_joint_omits_offset():
    z, main, aux, targets, masks = batch()
    plain = loss_terms("plain", z[:1], main, aux, {"identity": targets["identity"][:1]},
                       {"identity": masks["identity"][:1]})
    matched = loss_terms("matched", z, main, aux, targets, masks)
    assert set(matched) == {"identity"}
    assert torch.equal(matched["identity"], plain["identity"])
    joint = loss_terms("joint", z, main, aux, targets, masks)
    assert "offset_proxy" not in joint
    for name in ("team_color", "visibility", "readability"):
        single = loss_terms(name, z, main, aux, targets, masks)
        assert list(single) == [name]
        assert torch.equal(joint[name], single[name] * objectives("joint")[name])


def test_augmented_offset_matches_scalar_geometry_and_skips_masked_invalid_rows():
    z, main, aux, targets, masks = batch()
    scale = torch.tensor([float("nan"), 1., 1.06, 1.])
    shift = torch.tensor([[0., 0.], [0., 0.], [.4, -.2], [0., 0.]])
    loss = loss_terms("offset_proxy", z, main, aux, targets, masks, grid=(scale, shift))
    expected = torch.tensor([augmented_offset((.7, 1.2), 1.06, (.4, -.2))])
    pred = aux["offset_proxy"](z[2:3].flatten(1))
    assert torch.allclose(loss["offset_proxy"], torch.nn.functional.smooth_l1_loss(pred, expected))
    scale[2] = 0
    with pytest.raises(ValueError, match="grid"):
        loss_terms("offset_proxy", z, main, aux, targets, masks, grid=(scale, shift))


def test_empty_tasks_skip_the_step_and_unknowns_are_never_cross_entropy_labels():
    z, main, aux, targets, masks = batch()
    masks["identity"].fill_(False)
    assert not loss_terms("matched", z, main, aux, targets, masks)
    masks["identity"][2] = True
    with pytest.raises(ValueError, match="class"):
        loss_terms("matched", z, main, aux, targets, masks)
    masks["identity"] = masks["identity"].long()
    with pytest.raises(ValueError, match="mask"):
        loss_terms("matched", z, main, aux, targets, masks)
    with pytest.raises(ValueError, match="arm"):
        objectives("unknown")
