# Offline minimap center experiments

The functions in [center_training.py](center_training.py) cover geometric targets, masked
training and image-only inference. [center_nms.py](center_nms.py) handles the frozen
detector trace and one-to-one geometric evaluation. This experiment has no deployment
entry point.

## Inputs and supervision

Use a measured clock and fixed map registration to project each original RIB snapshot
onto its nearest decoded frame. Retain the snapshot event index and time, player, video
PTS, frame hash, model hash and series partition outside the network. Use no interpolated
position labels. The example recipe assumes a stable native BGR minimap, a 12-pixel
portrait diameter and complete living-player snapshots inside the clock anchors.

Check that the selected PTS and snapshot belong to the same life. In the sensitivity
experiment a same-timestamp conflict or intervening death excluded the whole frame.
Dropping one uncertain position while leaving its pixels in a background loss can
teach a false negative. The initial reference run checked life at snapshot time only.
Report these two cohorts separately.

The caller supplies the unmodified one-class detector output as native
`[x, y, confidence]` rows. The replay recipe used a 640-pixel model input, score
strictly above 0.25, class-agnostic NMS at IoU 0.50 and a 300-box cap. The weak patch
signal used native 14 × 14 squares centered on rounded projected locations. Count
red pixels where `r-g > 25` and `r-b > 20`, and teal pixels where `g-r > 25` and
`b-r > 20`. Convert to signed channels before subtraction. The signal requires at
least 14 pixels in either set and a standard deviation of at least 12 in the
per-pixel channel mean.

`supervision` uses a four-pixel match radius. For a crowded reference to qualify
for classification it must pass the patch test, be at least 2.5 pixels from every
other reference and have a proposal uniquely nearest to it. Isolated references
need just the patch test. The known mask is a weak localization proxy influenced
by the original detector. It does not certify a visible player, ownership, team
or identity. Preserve all spatial targets. In the local branch a supplemental
point means a geometric position left over after one-to-one matching and at least
2.5 pixels from all incumbents.

## Training and inference

The core expects NumPy and SciPy. Torch, OpenCV and Ultralytics are imported only
in the functions that need them. The tested environment used Python 3.12, NumPy
2.3.5, SciPy 1.16.3, PyTorch 2.10.0, torchvision 0.25.0, opencv-python-headless
5.1.0.95 and Ultralytics 8.3.203. The optional YOLO loss adapter checks the exact
Ultralytics version because it depends on its internal assignment tuple and loss
interface. No weights or data are fetched by these functions.

The following code shows a single full-map update. `frames` holds verified
`(BGR, xy, Boolean signal, original detections)` tuples from one training batch.

```python
import numpy as np
import torch
from experiments.trajectory_corridor import center_training as centers

model = centers.point_model().train()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0005)
samples = [
    centers.training_sample(image, centers.supervision(xy, signal, base))
    for image, xy, signal, base in frames
]
pixels, *targets = [torch.from_numpy(np.stack(v)) for v in zip(*samples, strict=True)]
optimizer.zero_grad(set_to_none=True)
loss, terms = centers.point_loss(model(pixels), *targets)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
optimizer.step()
```

For the local branch use `point_model(local=True)` and pass `base=base, anchor=i`
to `training_sample` for each incumbent index. Keep the same detections used by
`supervision`. Input is a 40 × 40 pixel crop plus an occupancy channel. The
reported neighborhood extends 14 pixels from the anchor. Full-map examples are
padded to 288 × 288. Both variants use stride-two heatmaps, Gaussian shoulders
and cell offsets. If locations collide in one cell, offset supervision is masked.
A single ambiguous location cannot supply negative classification gradients to
its ignored neighborhood.

Save only `model.state_dict()`. Instantiate the same variant, load the state dictionary
and call `eval()` on the target device. For full-map inference call
`predict_centers(model, images, threshold=chosen)`. For the local variant also
pass `bases=batch_of_original_detections`. The local output contains only additions.
Combine them with a copy of each original list and preserve the source observations.
A map with no incumbent detections gets no local additions. The decoder uses a
3 × 3 maximum filter, the geometric mean of the two sigmoid responses and a minimum
spacing of 2.5 pixels. A score must exceed the fixed threshold. Inputs to this call
contain neither reference positions nor roster information.

For YOLO use an isolated unfused training copy of the original single-class module.
Enable gradients on every parameter except the fixed DFL projection. Call
`train()`, then set its batch-normalization layers to evaluation mode. Construct
`MaskedDetectionLoss(model)` once after moving the module to its destination.
Use `x, batch = yolo_batch(images, targets, device=device)` with the list of
`Targets` returned by `supervision`, then evaluate
`loss, terms = criterion(model(x), batch)`. Only the classification term is masked.
Assigned unknown positions can still receive box and distribution-focal regression.
Background classification is ignored within one diameter of an unknown position.

## Locked recipe and checks

The reference recipe used seed 2261228, horizontal flips with probability 0.5,
AdamW, weight decay 0.0005, a gradient norm cap of 10, a cosine schedule ending
at 10% of the initial learning rate and final-epoch checkpoints.

| Candidate | Epochs | Batch | Initial learning rate | Sampling |
| --- | ---: | ---: | ---: | --- |
| Full map | 8 | 8 | 0.002 | Shuffle full maps |
| Local | 6 | 64 | 0.002 | Half with supplemental targets, half without, with replacement |
| YOLO | 3 | 4 | 0.00003 | Shuffle full maps |

For each local epoch use the ceiling of the patch count divided by 64 steps.
Split by series before any fitting. Select one score threshold per model on
calibration series only, maximizing the unweighted mean of series F1, then pooled
F1, then the threshold itself. The grid ran from 0.05 through 0.95 by 0.05 and
included 0.975 and 0.99. The local arm also included 1.0 to disable additions.
Freeze all choices before scoring the remaining series. Preserve the incumbent
and independently thresholded incumbent as controls.

Use four-pixel maximum-cardinality matching for spatial precision and recall.
For overlap, report two-player and larger connected groups separately using
strict nearest support and mutually spaced proposals. Report independent visible
evidence, disagreements and unresolved cases separately from these spatial metrics.

Run `python -m pytest -q experiments/trajectory_corridor/test_center_training.py`
and `python -m pytest -q experiments/trajectory_corridor/test_center_nms.py`.
The tests use synthetic arrays. Optional framework checks skip when their dependency
is absent.
