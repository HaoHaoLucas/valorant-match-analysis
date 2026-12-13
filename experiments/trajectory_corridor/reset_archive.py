"""Freeze the narrow round-reset experiment before opening any scoring files."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import orjson

from .adaptive import _load
from .end_reset import guard
from .expanded import sha
from .matched_archive import check_timeline, frozen_candidate
from .replay_archive import _manifest, _publish_route


def run(archive, capture, predictions, freeze, output):
    """Use a private destination, including compressed copies of untouched trials."""
    if output.exists():
        raise FileExistsError(output)
    config = freeze.read_bytes()
    pins = orjson.loads(config)
    _manifest(
        orjson.dumps(
            {
                k: {a: b for a, b in v.items() if a != "candidate"}
                for k, v in pins.items()
            }
        )
    )
    if not all("candidate" in v for v in pins.values()):
        raise ValueError("Supply completed predictions")
    counts = Counter()
    reports = {}
    frozen = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "trial"
        work.mkdir()
        for key, pin in pins.items():
            if sha((archive / key / "done.json").read_bytes()) != pin["done"]:
                raise ValueError("Changed input manifest")
            base, _, _, raw = _load(archive, capture, key, pin)
            trial = frozen_candidate(predictions, key, pin, base)
            check_timeline(key, base, trial)
            result = guard(raw, trial)
            if result["reset"]:
                reports[key] = result
                counts["resets"] += 1
            actions = Counter(r["action"] for r in result["windows"])
            counts.update(actions)
            counts["rounds"] += 1
            if actions["stationary_overlap"] or actions["withdraw"]:
                counts["changed_rounds"] += 1
                trial["provenance"]["round_reset"] = result
                blob = orjson.dumps(trial)
                _publish_route(work, key, blob)
                pin = dict(pin, candidate=sha(blob))
            elif pin["candidate"] != pin["route"]:
                name = key + ".gz"
                shutil.copyfile(predictions / name, work / name)
                frozen_candidate(work, key, pin, base)
            frozen[key] = pin
        if config != freeze.read_bytes():
            raise ValueError("Upstream predictions changed during guard audit")
        body = orjson.dumps(frozen)
        (work / "predictions.json").write_bytes(body)
        receipt = dict(
            input=sha(config),
            freeze=sha(body),
            source={
                name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("reset_archive.py", "end_reset.py")
            },
            summary=counts,
            detected=reports,
        )
        (work / "audit.json").write_bytes(orjson.dumps(receipt))
        work.rename(output)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "capture", "predictions", "freeze", "output"):
        parser.add_argument(name, type=Path)
    print(run(**vars(parser.parse_args()))["summary"])
