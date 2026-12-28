"""Small shared portrait heads and masked objectives for controlled ablations.

Supply the same encoded native crops to each arm. In the matched control
forward the auxiliary-only examples through the encoder too, so the input
distribution of batch normalization stays identical. Identity labels and
visual votes use separate boolean masks.
"""

from .visibility_tasks import TASKS


HEAD_SIZES = {**{name: len(order) for name, order in TASKS.items()}, "offset_proxy": 2}
WEIGHTS = {"identity": 1., "team_color": .15, "readability": .25, "visibility": .15, "offset_proxy": .05}


def classifier_crops(native_bgr, *, input_side):
    """Make a detached classifier batch at an explicitly chosen training scale.

    Keep the measured native square and its digest separately. Changing the
    input side affects the backbone even with adaptive pooling. This operation
    neither moves a measured center nor converts predicted offsets back to
    native pixels.
    """
    import cv2
    import numpy as np

    if type(input_side) is not int or input_side < 1:
        raise ValueError("Expected an explicit positive classifier input side")
    batch = np.asarray(native_bgr)
    if (batch.ndim != 4 or batch.dtype != np.uint8 or batch.shape[-1] != 3
            or batch.shape[1] != batch.shape[2] or not batch.shape[1]):
        raise ValueError("Expected a batch of square uint8 BGR crops")
    side = batch.shape[1]
    if side == input_side:
        return batch.copy()
    mode = cv2.INTER_AREA if side > input_side else cv2.INTER_LINEAR
    result = np.empty((len(batch), input_side, input_side, 3), dtype=np.uint8)
    for crop, dest in zip(batch, result, strict=True):
        cv2.resize(crop, (input_side, input_side), dst=dest, interpolation=mode)
    return result


def objectives(mode):
    if mode in ("plain", "matched"):
        return {"identity": 1.}
    if mode in HEAD_SIZES:
        return {mode: 1.}
    if mode == "joint":
        return {k: v for k, v in WEIGHTS.items() if k != "offset_proxy"}
    if mode == "joint_offset":
        return WEIGHTS.copy()
    raise ValueError("Unknown experimental arm")


def make_heads(features=432):
    """Create only the auxiliary modules, leaving the identity branch intact."""
    from torch import nn

    if type(features) is not int or features < 1:
        raise ValueError("Expected a positive embedding size")
    return nn.ModuleDict({k: nn.Linear(features, n) for k, n in HEAD_SIZES.items()})


def _adjust_offsets(target, selected, grid):
    import torch

    if target.shape != (int(selected.sum()), 2) or not torch.isfinite(target).all():
        raise ValueError("Expected a finite native xy offset for each selected row")
    if grid is None:
        return target
    scale, translation = grid
    if scale.shape != selected.shape or translation.shape != (len(selected), 2):
        raise ValueError("Grid and crop batch must have equal length")
    scale, translation = scale[selected, None], translation[selected]
    if not (torch.isfinite(scale).all() and torch.isfinite(translation).all() and (scale > 0).all()):
        raise ValueError("Invalid native sampling grid")
    return (target - translation) / scale


def loss_terms(mode, embedding, identity_head, auxiliary_heads, targets, masks, *, grid=None):
    """Return weighted means over labeled crops, omitting empty tasks.

    The optional affine sampling grid is (scale, translation), with one
    positive scalar and one displacement in native pixels per image. Only
    the selected label rows enter a loss. Skip the optimizer update when
    all terms are empty.
    """
    import torch
    from torch.nn import functional

    terms = {}
    for name, weight in objectives(mode).items():
        use, target = masks[name], targets[name]
        if use.dtype != torch.bool or use.shape != (len(embedding),) or target.shape[:1] != use.shape:
            raise ValueError("Expected a boolean mask and target per crop")
        if not use.any():
            continue
        target, features = target[use], embedding[use]
        if name == "identity":
            output = identity_head(features)
        else:
            output = auxiliary_heads[name](features.flatten(1))
        if name == "offset_proxy":
            loss = functional.smooth_l1_loss(output, _adjust_offsets(target, use, grid))
        else:
            if (target.dtype != torch.long or target.ndim != 1 or (target < 0).any()
                    or (target >= output.shape[1]).any()):
                raise ValueError("Missing or invalid selected class")
            loss = functional.cross_entropy(output, target, label_smoothing=.025 if name == "identity" else 0.)
        terms[name] = weight * loss
    return terms
