# Recording native trajectory evidence

Use the opt-in recording mode on a single round. Keep the output in a private experiment directory alongside the video and model pins.

```sh
python -m src.vod_enrichment.trajectory_upstream --timeline timeline.json --config source.json --mapping mapping.json --models models.json --output output/round --capture-native
```

The upstream Python entry also accepts `capture_native=True` with `evidence_only=True` and `color_chain=True` for the V2 broadcast pipeline. The CLI above uses the upstream pooled assignment default. The initial `raw.json` format stays unchanged.

```python
from pathlib import Path
from src.vod_enrichment.trajectory_native_evidence import (
    iter_native_batches, load_native_evidence, replay_native_evidence,
)

root = Path("output/round/native-evidence")
raw = replay_native_evidence(root)
for obs in load_native_evidence(root):
    for det in obs["detections"]:
        print(det["detection_id"], det["portrait"]["identity_probabilities"])
for batch in iter_native_batches(root):
    print(batch["input_hw"], batch["classes"], batch["pre_nms"].shape)
```

The manifest pins the archive and the original detector export with SHA-256. The iterators accept `raw_path=` to verify that a supplied original detector export belongs to this archive. A later export can add evidence and have a different digest. The archive includes the exact timeline, registration config, initial mapping, model manifest, classifier outputs, final HUD mapping and sampled timestamps. It can contain local paths and identifiers. Keep the archive out of Git.

Each valid sample stores the boxes after NMS in crop pixels (xyxy, score, class), detection IDs, native crop geometry, quality weights, portrait logits and probabilities, readability and team-color probabilities. Every batch also stores the unfiltered tensor before NMS, including low-score candidates. Its axes are sample, channels and candidate. The first four channels are center x, center y, width and height in the letterboxed model input. The remaining channels are scores in the batch class order. The recorder requires an Ultralytics detection head exposing this tensor and fails if it cannot capture one. Use `include_pre_nms=False` to skip loading the arrays. Invalid views skip inference and remain in the timeline.

Replay starts at the frozen post-NMS boxes and appearance measurements. It re-runs binding, any configured reassignment and life filtering, using the resolved HUD mapping and selected observer marker. It checks the result against the initial detector export digest. It requires neither video decoding nor model weights. Testing different NMS parameters may require classifying new crops from the original video. Later broadcast repairs that read pixels still require the media.
