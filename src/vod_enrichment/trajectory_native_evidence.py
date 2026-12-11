"""Private, lossless native detector recordings for the offline trajectory pipeline."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .agent_identity_bundle_loader import file_sha256

SCHEMA = "trajectory-native-evidence-v1"
_INPUTS = ("timeline", "config", "mapping", "models")


def _encoded(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


class NativeEvidenceWriter:
    """Write one batch at a time into the caller's unpublished staging directory."""

    def __init__(self, stage, inputs, policy, color_chain):
        self.directory = stage / "native-evidence"
        self.directory.mkdir()
        self.inputs = inputs
        self.policy = policy
        self.color_chain = color_chain
        self.batch_index = 0
        self.pending = {}
        self.post_nms = []
        self.tensor = None

    def __enter__(self):
        self.archive = ZipFile(self.directory / "measurements.zip", "x", ZIP_DEFLATED, compresslevel=1)
        return self

    def __exit__(self, *args):
        self.archive.close()

    def predictor(self):
        # Per-model predictor only. No process-wide NMS patches or second inference.
        from ultralytics.models.yolo.detect import DetectionPredictor

        writer = self

        class RecordingPredictor(DetectionPredictor):
            def postprocess(self, preds, img, orig_imgs, **kwargs):
                raw = preds[0] if isinstance(preds, (tuple, list)) else preds
                if getattr(self.model, "end2end", False) or raw.ndim != 3 or raw.shape[1] != 4 + len(self.model.names):
                    raise ValueError("Native capture requires pre-NMS xywh/class channels from a detection head")
                # NMS can rewrite xywh in place. Preserve the input before it is called.
                writer.tensor = raw.detach().clone()
                writer.input_hw = list(img.shape[-2:])
                writer.classes = [self.model.names[i] for i in range(len(self.model.names))]
                return super().postprocess(preds, img, orig_imgs, **kwargs)

        return RecordingPredictor

    def record(self, detection, portrait, color, geometry, weight):
        # Binding mutates the portrait at the top level.
        self.pending[detection["detection_id"]] = dict(
            detection=dict(detection), portrait=dict(portrait), team_color=color, geometry=geometry,
            isolation_weight=weight,
        )

    def write_batch(self, observations):
        if self.tensor is None or len(self.tensor) != len(observations):
            raise ValueError("Missing pre-NMS tensor for native detector batch")
        rows = []
        for obs, boxes in zip(observations, self.post_nms, strict=True):
            row = dict(obs, detections=[])
            for det, box in zip(obs["detections"], boxes, strict=True):
                record = self.pending.pop(det["detection_id"])
                row["detections"].append(dict(**record["detection"], portrait=record["portrait"],
                                              team_color=record["team_color"], geometry=record["geometry"],
                                              isolation_weight=record["isolation_weight"],
                                              quality_weight=det["quality_weight"], post_nms=box))
            rows.append(row)
        key = str(self.batch_index)
        with self.archive.open(key + ".npy", "w") as stream:
            np.save(stream, self.tensor.cpu().numpy(), allow_pickle=False)
        self.archive.writestr(key + ".json", _encoded(dict(input_hw=self.input_hw, classes=self.classes,
                                                          observations=rows)))
        self.batch_index += 1
        self.tensor = None
        self.post_nms.clear()

    def finish(self, bundle):
        upstream = bundle["provenance"]["upstream"]
        with ZipFile(self.directory / "measurements.zip", "a", ZIP_DEFLATED) as archive:
            for name, path in zip(_INPUTS, self.inputs, strict=True):
                data = Path(path).read_bytes()
                if hashlib.sha256(data).hexdigest() != upstream[name + "_sha256"]:
                    raise ValueError(f"Changed native {name} during capture")
                archive.writestr(name + ".json", data)
            # Invalid sampled views bypass inference but must survive round reconstruction.
            samples = [dict(obs, detections=[]) for obs in bundle["observations"]]
            archive.writestr("context.json", _encoded(dict(
                samples=samples, provenance=bundle["provenance"], hud_mapping=bundle.get("hud_mapping"),
                color_chain=self.color_chain, detector_policy=self.policy, batches=self.batch_index)))
        manifest = dict(schema=SCHEMA, raw_sha256=file_sha256(self.directory.parent / "raw.json"),
                        archive_sha256=file_sha256(self.directory / "measurements.zip"))
        (self.directory / "manifest.json").write_bytes(_encoded(manifest))


def _verified(directory, raw_path):
    root = Path(directory)
    metadata = json.loads((root / "manifest.json").read_bytes())
    archive = root / "measurements.zip"
    if metadata.get("schema") != SCHEMA or file_sha256(archive) != metadata.get("archive_sha256"):
        raise ValueError("Invalid native evidence archive or digest")
    if raw_path is not None and file_sha256(raw_path) != metadata["raw_sha256"]:
        raise ValueError("Native evidence belongs to a different raw export")
    return archive, metadata


def iter_native_batches(directory, *, raw_path=None, include_pre_nms=True):
    """Yield actual inference batches. Arrays have axes [frame, xywh + class scores, candidate]."""
    path, _ = _verified(directory, raw_path)
    with ZipFile(path) as archive:
        context = json.loads(archive.read("context.json"))
        for index in range(context["batches"]):
            batch = json.loads(archive.read(f"{index}.json"))
            batch["detector_policy"] = context["detector_policy"]
            if include_pre_nms:
                batch["pre_nms"] = np.load(io.BytesIO(archive.read(f"{index}.npy")), allow_pickle=False)
            yield batch


def load_native_evidence(directory, *, raw_path=None):
    """Iterate valid detector samples with pre-binding portrait and team distributions."""
    for batch in iter_native_batches(directory, raw_path=raw_path, include_pre_nms=False):
        yield from batch["observations"]


def _measurements(rows, native, mapping):
    from .trajectory_upstream import _binding_context

    for obs in rows:
        frame, segment = native[round(obs["video_ms"], 3)]
        context = _binding_context(obs, frame, mapping)
        for det in obs["detections"]:
            portrait = det.pop("portrait")
            color = det.pop("team_color")
            weight = det.pop("isolation_weight")
            geometry = det.pop("geometry")
            det.pop("quality_weight")
            det.pop("post_nms")
            yield (det, obs, *context, geometry, weight, segment), portrait, color


def replay_native_evidence(directory):
    """Recompute native binding from frozen classifier outputs and the resolved HUD mapping."""
    from .trajectory_upstream import _bind_measurements, _finish_round, native_timeline

    path, metadata = _verified(directory, None)
    with ZipFile(path) as archive:
        bundle, config, mapping, models = [json.loads(archive.read(name + ".json")) for name in _INPUTS]
        context = json.loads(archive.read("context.json"))
        source = config["sources"][bundle["map_uid"]]
        native = native_timeline(bundle, source, mapping)
        provenance = context["provenance"]
        method = provenance["upstream"]["method"]
        direct, evidence_only = method == "single_frame", method == "visual_evidence"
        chain = context["color_chain"]
        evidence, bindings = {}, {}
        samples = context["samples"]
        slots = iter(s for s in samples if s["view_valid"])
        for index in range(context["batches"]):
            rows = json.loads(archive.read(f"{index}.json"))["observations"]
            for obs in rows:
                slot = next(slots, None)
                if slot is None or slot["video_ms"] != obs["video_ms"]:
                    raise ValueError("Unexpected native sample order")
                slot["detections"] = obs["detections"]
            scores, names = _bind_measurements(rows, _measurements(rows, native, mapping), source,
                                               models.get("identity_policy"), direct or evidence_only, chain)
            evidence.update(scores)
            bindings.update(names)
        if next(slots, None) is not None:
            raise ValueError("Missing native measurements")
    solver = _finish_round(bundle, samples, native, source, context["hud_mapping"] if chain else mapping,
                           models, bindings, evidence, direct, evidence_only, chain)
    provenance["upstream"]["solver"] = solver
    bundle["provenance"] = provenance
    if hashlib.sha256(_encoded(bundle)).hexdigest() != metadata["raw_sha256"]:
        raise ValueError("Native replay differs from the recorded detector export")
    return bundle
