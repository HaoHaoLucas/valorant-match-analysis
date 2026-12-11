"""Freeze the four untested first-half windows, then capture pre-solve inputs."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

WINDOWS = {3: [230, 336], 4: [380, 397], 7: [785, 835], 10: [1131, 1183]}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(blind, work, only=None):
    video = blind / "media/262-full.mp4"
    config = blind / "hud-calibration/262-input.json"
    models = blind / "release/models-local.json"
    frozen = {
        "series": [201, 217, 225, 262],
        "earlier_windows": sorted(
            p.name for p in (blind / "corrected/initial").iterdir() if p.is_dir()
        ),
        "new_windows_262_m1_seconds": WINDOWS,
        "source_hashes": {p.name: sha(p) for p in (video, config, models)},
        "alignment": ">=2 unique victim pairs within 500 ms of median, first to last inlier, live triples within 1.5s, <=75ms native delta",
        "metrics": "eligible, available, within 3 plot, >10 plot from both adjacent segments",
    }
    work.mkdir(parents=True, exist_ok=True)
    pin = work / "validation-freeze.json"
    record = json.dumps(frozen, indent=2)
    if not pin.exists():
        with pin.open("x", encoding="utf-8") as f:
            f.write(record)
    elif pin.read_text(encoding="utf-8") != record:
        raise ValueError("Study inputs changed")
    from capture import capture  # archived capture.py from the earlier experiment

    for number, (start, end) in WINDOWS.items():
        if only is not None and number != only:
            continue
        key = f"262-m1-r{number:03d}"
        spec = json.loads(config.read_bytes())
        spec["sources"]["262-m1"].update(
            media_path=str(video), intervals={str(number): [start * 1000, end * 1000]}
        )
        file = work / (key + ".json")
        file.write_text(json.dumps(spec), encoding="utf-8")
        receipt = work / "input-receipts/out" / key
        receipt.mkdir(parents=True, exist_ok=True)
        argv = [
            "python",
            "-B",
            "-m",
            "src.vod_enrichment.trajectory_video_recovery",
            "--config",
            str(file),
            "--map-id",
            "262-m1",
            "--round",
            str(number),
            "--video",
            str(video),
            "--models",
            str(models),
            "--device",
            "cuda",
        ]
        (receipt / "done.json").write_text(json.dumps({"argv": argv}), encoding="utf-8")
        (receipt / "receipt.json").write_text(
            json.dumps({"models_sha256": sha(models)}), encoding="utf-8"
        )
        print(key, flush=True)
        capture(work / "input-receipts", work, key, scratch=tempfile.gettempdir())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blind", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--only", type=int, choices=WINDOWS)
    main(**vars(parser.parse_args()))
