"""Run the pinned mainline broadcast suffix against captured checkpoints."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def replay(inputs, output, keys):
    from native import core, vr  # archived suffix from the earlier experiment

    vr.cv2.setNumThreads(2)
    run, digest = core()
    output.mkdir(parents=True, exist_ok=True)
    for key in keys:
        folder = inputs / key
        meta = json.loads((folder / "context.json").read_bytes())
        raw = gzip.decompress((folder / "raw.json.gz").read_bytes())
        pin = meta.pop("initial_sha256")
        if hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError(f"Checkpoint mismatch for {key}")
        meta["bundle"] = {
            "spike_carrier_samples": {float(t): v for t, v in meta.pop("spike").items()}
        }
        if meta["scope"] is not None:
            meta["scope"] = set(meta["scope"])
        routes = run(json.loads(raw), **meta)
        packed = gzip.compress(
            json.dumps(routes, separators=(",", ":")).encode(), compresslevel=1, mtime=0
        )
        receipt = dict(
            source_sha256=digest,
            checkpoint_sha256=pin,
            routes_sha256=hashlib.sha256(packed).hexdigest(),
        )
        with (output / (key + ".routes.json.gz")).open("xb") as file:
            file.write(packed)
        (output / (key + ".json")).write_text(json.dumps(receipt), encoding="utf-8")
        print(key, receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("keys", nargs="+")
    replay(**vars(parser.parse_args()))
