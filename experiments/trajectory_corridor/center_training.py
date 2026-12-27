"""Optional center experiments on native minimap pixels.

Only the training functions consume spatial targets. A geometric correspondence
never supplies a portrait identity or a claim of visual ownership.
"""

from dataclasses import dataclass
from math import dist, isfinite

import numpy as np
from scipy.spatial.distance import cdist

from .center_nms import score_centers

SIZE = 288
PATCH = 40
RADIUS = 14.0
SPACING = 2.5
DIAMETER = 12.0


@dataclass(frozen=True)
class Targets:
    """Snapshot locations, weak classification mask and local geometric targets."""

    xy: np.ndarray
    known: np.ndarray
    missed: np.ndarray


def _image(image):
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or not 0 < min(image.shape[:2]) <= max(image.shape[:2]) <= SIZE
    ):
        raise ValueError("Expected a nonempty native uint8 BGR map of up to 288x288")
    return image.shape[:2]


def _base(points):
    anchors = np.asarray(points, dtype=np.float32)
    if anchors.shape == (0,):
        anchors = anchors.reshape(0, 3)
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 3
        or not np.isfinite(anchors).all()
        or (anchors[:, 2] < 0).any()
        or (anchors[:, 2] > 1).any()
    ):
        raise ValueError("Expected finite frozen [x, y, score] detections")
    return anchors


def supervision(points, signal, base):
    """Prepare complete spatial targets and an independent binary loss mask.

    The caller supplies only verified snapshot locations and the weak patch
    signal. The mask controls classification, never the position loss.
    """
    xy = np.asarray(points, dtype=np.float32)
    signal = np.asarray(signal)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0 or not np.isfinite(xy).all():
        raise ValueError("Expected measured nonempty Nx2 locations")
    if signal.shape != (len(xy),) or signal.dtype != np.bool_:
        raise ValueError("Each snapshot needs a Boolean patch signal")
    detections = _base(base)[:, :2]
    scores = score_centers(xy, detections, radius=4.0)
    distances = cdist(xy, xy)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    separate = np.array([bool(v) for v in scores.strict]) & (nearest >= SPACING)
    known = signal & ((nearest >= DIAMETER) | separate)
    new = np.array([i not in scores.matched for i in range(len(xy))])
    away = cdist(xy, detections).min(axis=1, initial=np.inf) >= SPACING
    return Targets(xy.copy(), known, new & away)


def _full(image):
    h, w = _image(image)
    padded = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    padded[:h, :w] = image
    return padded


def _local(image, base, index):
    h, w = _image(image)
    center = base[index, :2]
    if not (0 <= center[0] <= w and 0 <= center[1] <= h):
        raise ValueError("Anchor outside the native map")
    left, top = (int(round(float(v))) - PATCH // 2 for v in center)
    padded = np.zeros((PATCH, PATCH, 4), dtype=np.uint8)
    padded[:, :, :3] = 114
    x1, y1, x2, y2 = (
        max(left, 0),
        max(top, 0),
        min(left + PATCH, w),
        min(top + PATCH, h),
    )
    padded[y1 - top : y2 - top, x1 - left : x2 - left, :3] = image[y1:y2, x1:x2]
    for x, y in base[:, :2]:
        u, v = round(float(x)) - left, round(float(y)) - top
        if -1 <= u <= PATCH and -1 <= v <= PATCH:
            padded[
                max(0, v - 1) : min(PATCH, v + 2), max(0, u - 1) : min(PATCH, u + 2), 3
            ] = 255
    return padded, (left, top)


def _maps(size, xy, known, positive, local):
    side = size // 2
    y = np.zeros((2, side, side), dtype=np.float32)
    weights = np.ones_like(y)
    offsets = np.zeros_like(y)
    unique = np.zeros((side, side), dtype=np.float32)
    if (xy < 0).any() or (xy >= size).any():
        raise ValueError("Target outside the training crop")
    cells = (xy * 0.5).astype(int)
    seen = set()
    for (cx, cy), point, supported, requested in zip(
        cells, xy, known, positive, strict=True
    ):
        rows = slice(max(0, cy - 5), min(side, cy + 6))
        cols = slice(max(0, cx - 5), min(side, cx + 6))
        yy, xx = np.ogrid[rows, cols]
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        shoulder = np.exp(-d2 / (2 * 1.1**2)).astype(np.float32)
        region = y[:, rows, cols]
        np.maximum(region[0], shoulder, out=region[0])
        if requested:
            np.maximum(region[1], shoulder, out=region[1])
        if not supported:
            weights[:, rows, cols][:, d2 <= 16] = 0
        if (cx, cy) in seen:
            unique[cy, cx] = 0
            offsets[:, cy, cx] = 0
        else:
            unique[cy, cx] = 1
            offsets[:, cy, cx] = point * 0.5 - np.array([cx + 0.5, cy + 0.5])
            seen.add((cx, cy))
    if local:
        yy, xx = np.ogrid[:side, :side]
        r2 = (yy + 0.5 - side / 2) ** 2 + (xx + 0.5 - side / 2) ** 2
        weights[:, r2 > (RADIUS / 2) ** 2] = 0
    # Restore positives after masking, including peaks inside another ignored region.
    for (cx, cy), requested in zip(cells, positive, strict=True):
        weights[0, cy, cx] = 1
        if requested:
            weights[1, cy, cx] = 1
    return y, weights, offsets, unique


def training_sample(image, targets, *, base=None, anchor=None, flip=False):
    """Build one full-map example or one local patch around a frozen detection."""
    h, w = _image(image)
    if (targets.xy < 6).any() or (targets.xy > np.array([w, h]) - 6).any():
        raise ValueError("Expected complete 12-pixel spatial targets")
    if anchor is None:
        if base is not None:
            raise ValueError("Full-map examples consume only pixels and targets")
        crop = _full(image)
        xy, known, requested = targets.xy.copy(), targets.known, targets.known
    else:
        detections = _base(base)
        if not 0 <= anchor < len(detections):
            raise ValueError("Invalid local detection index")
        crop, origin = _local(image, detections, anchor)
        nearby = cdist(detections[anchor : anchor + 1, :2], targets.xy)[0] <= RADIUS
        xy = targets.xy[nearby] - np.asarray(origin, dtype=np.float32)
        known, requested = targets.known[nearby], targets.missed[nearby]
    if flip:
        crop = crop[:, ::-1].copy()
        xy[:, 0] = len(crop) - xy[:, 0]
    return (crop, *_maps(len(crop), xy, known, requested, anchor is not None))


def point_model(*, local=False):
    """Create the two-head stride-2 model. Save and load state dictionaries."""
    import torch
    from torch import nn

    def block(a, b, k=3, stride=1):
        return nn.Sequential(
            nn.Conv2d(a, b, k, stride=stride, padding=k // 2, bias=False),
            nn.BatchNorm2d(b),
            nn.SiLU(),
        )

    class PointModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = local
            self.encoder = nn.Sequential(
                block(4 if local else 3, 12, 5, 2),
                block(12, 16),
                block(16, 24, 3, 2),
                block(24, 32),
                block(32, 32),
                nn.Conv2d(32, 64, 1),
                nn.PixelShuffle(2),
                block(16, 16),
                block(16, 16),
            )
            self.output = nn.Conv2d(16, 4, 1)
            with torch.no_grad():
                self.output.bias[:2].fill_(-3.5)
                self.output.bias[2:].zero_()

        def forward(self, x):
            x = x.permute(0, 3, 1, 2).float() / 127.5 - 1
            return self.output(
                self.encoder(x.contiguous(memory_format=torch.channels_last))
            )

    return PointModel()


def point_loss(out, targets, weights, offsets, unique):
    """Return the scalar objective and detached heatmap and offset terms."""
    import torch
    from torch.nn import functional as F

    logits = out[:, :2]
    prob = logits.sigmoid()
    peak = targets == 1
    fg = -F.logsigmoid(logits) * (1 - prob).square()
    bg = -F.logsigmoid(-logits) * prob.square() * (1 - targets).pow(4)
    den = peak.sum((0, 2, 3)).clamp_min(1)
    losses = (torch.where(peak, fg, bg) * weights).sum((0, 2, 3)) / den
    error = F.smooth_l1_loss(out[:, 2:], offsets, reduction="none")
    off = (error * unique[:, None]).sum() / unique.sum().clamp_min(1)
    return losses[0] + losses[1] + off, torch.stack(
        (losses[0], losses[1], off)
    ).detach()


def _peaks(tensor):
    import torch
    from torch.nn import functional as F

    loc = tensor[:, :2].sigmoid()
    score = (loc[:, 0] * loc[:, 1]).sqrt()
    pooled = F.max_pool2d(score[:, None], kernel_size=3, stride=1, padding=1)[:, 0]
    b, y, x = torch.where((score >= 0.01) & (score == pooled))
    xy = (
        torch.stack((x, y), 1).float() + 0.5 + tensor[b, 2:, y, x].clamp(-0.5, 0.5)
    ) * 2
    candidates = torch.cat((b.float()[:, None], xy, score[b, y, x][:, None]), 1)
    return candidates.cpu().numpy()


def predict_centers(model, images, *, threshold, bases=None, device="cpu"):
    """Return native [x, y, score] rows. Local output contains only added points."""
    import torch

    if not isfinite(threshold) or not 0.01 <= threshold <= 1:
        raise ValueError("Choose a calibrated threshold in [0.01, 1]")
    if model.training:
        raise ValueError("Use eval() before predicting")
    if model.local != (bases is not None):
        raise ValueError("Only the local model consumes frozen anchors")
    anchors = [_base(v) for v in bases] if model.local else [[] for _ in images]
    crops, owners = [], []
    for i, (image, base) in enumerate(zip(images, anchors, strict=True)):
        _image(image)
        if model.local:
            for j in range(len(base)):
                crop, origin = _local(image, base, j)
                crops.append(crop)
                owners.append((i, j, origin))
        else:
            crops.append(_full(image))
            owners.append((i, None, (0, 0)))
    proposals = [[] for _ in images]
    if crops:
        with torch.inference_mode():
            candidates = _peaks(model(torch.as_tensor(np.stack(crops), device=device)))
        for idx, cx, cy, score in candidates:
            if float(score) <= threshold:
                continue
            i, j, (left, top) = owners[int(idx)]
            x, y = float(cx) + left, float(cy) + top
            h, w = images[i].shape[:2]
            if not (0 <= x < w and 0 <= y < h):
                continue
            if model.local and dist((x, y), anchors[i][j, :2]) > RADIUS:
                continue
            proposals[i].append([x, y, float(score)])
    out = []
    for candidates, base in zip(proposals, anchors, strict=True):
        chosen = []
        occupied = [p[:2] for p in base]
        for q in sorted(candidates, key=lambda v: (-v[2], v[0], v[1])):
            if any(
                (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < SPACING**2 for p in occupied
            ):
                continue
            chosen.append(q)
            occupied.append(q[:2])
        out.append(chosen)
    return out


def yolo_batch(images, targets, *, device="cpu"):
    """Prepare the one-class detector's square 640-pixel training input."""
    import cv2
    import torch

    if not len(images) or len(images) != len(targets):
        raise ValueError("Expected one nonempty target set per image")
    maxlen = max(len(t.xy) for t in targets)
    batch, ids, labels, masks = [], [], [], []
    for i, (im, target) in enumerate(zip(images, targets, strict=True)):
        h, w = _image(im)
        xy = target.xy
        if h != w or not len(xy) or (xy < 6).any() or (xy > w - 6).any():
            raise ValueError("Expected complete 12-pixel targets on a square map")
        ids.extend([i] * len(xy))
        batch.append(
            cv2.resize(im, (640, 640), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        )
        labels.extend(
            np.column_stack((xy / w, np.full(xy.shape, DIAMETER / w, dtype=np.float32)))
        )
        masks.append(np.pad(target.known, (0, maxlen - len(xy))))
    x = (
        torch.as_tensor(np.stack(batch), device=device)
        .permute(0, 3, 1, 2)
        .float()
        .contiguous()
        / 255
    )
    return x, {
        "batch_idx": torch.as_tensor(ids, device=device, dtype=torch.float32),
        "cls": torch.zeros(len(ids), device=device),
        "known": torch.as_tensor(np.stack(masks), device=device, dtype=torch.bool),
        "bboxes": torch.as_tensor(np.stack(labels), device=device, dtype=torch.float32),
    }


def classification_mask(anchors, boxes, valid, foreground, assigned, known):
    """Keep regression separate. Ignore background within one diameter of an unknown."""
    import torch

    if known.shape != boxes.shape[:2] or foreground.shape != assigned.shape:
        raise ValueError("Mismatched target or assignment order")
    active = known.gather(1, assigned.long())
    unknown = (~known) & valid.squeeze(-1).bool()
    centers = (boxes[:, :, :2] + boxes[:, :, 2:]) * 0.5
    widths = boxes[:, :, 2] - boxes[:, :, 0]
    d2 = (anchors[None, :, None, :] - centers[:, None, :, :]).square().sum(-1)
    excluded = (unknown[:, None, :] & (d2 <= widths[:, None, :].square())).any(-1)
    return torch.where(foreground, active, ~excluded).unsqueeze(-1)


class MaskedDetectionLoss:
    """Version-specific one-class Ultralytics adapter for an unfused training model."""

    def __init__(self, model):
        from importlib.metadata import version

        if version("ultralytics") != "8.3.203":
            raise RuntimeError(
                "The assignment hook has only been verified with ultralytics 8.3.203"
            )
        from ultralytics.utils import DEFAULT_CFG
        from ultralytics.utils.loss import v8DetectionLoss

        head = model.model[-1]
        if head.nc != 1 or getattr(head, "end2end", False):
            raise ValueError("Expected a one-class non-end-to-end detector")
        self.loss = v8DetectionLoss(model)
        self.loss.hyp = DEFAULT_CFG
        self._known = self._weights = None
        self.loss.assigner.register_forward_hook(self._mask)
        self._bce = self.loss.bce
        self.loss.bce = self._binary

    def _mask(self, module, inputs, outputs):
        _, _, anchors, _, boxes, valid = inputs
        _, _, _, foreground, assigned = outputs
        self._weights = classification_mask(
            anchors, boxes, valid, foreground, assigned, self._known
        )

    def _binary(self, pred, target):
        if self._weights is None or self._weights.shape != pred.shape:
            raise ValueError("No classification mask for these predictions")
        return self._bce(pred, target) * self._weights.to(pred.dtype)

    def __call__(self, outputs, batch):
        self._known = batch["known"]
        self._weights = None
        try:
            loss, parts = self.loss(outputs, batch)
            return loss.sum(), parts
        finally:
            self._known = self._weights = None
