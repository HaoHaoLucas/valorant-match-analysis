"""Paired first-solve ablation on captured full-observer post-detection inputs."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from src.vod_enrichment.trajectory_v2 import recover


def compare(payload):
    raw = json.loads(payload)
    if raw.get("minimap_team_uid") is not None:
        raise ValueError("Full observer samples required")
    args = dict(scoring="weighted_sum", speed_window=2000)
    arm = recover(raw, temporal_votes=True, **args)
    stats = arm["solver"]["temporal_votes"]
    result = dict(raw_sha256=hashlib.sha256(payload).hexdigest(), frames=len(raw["frames"]), **stats)
    if not stats["accepted"]:
        return result
    base = recover(raw, **args)
    counts = Counter()
    spans = {}
    for left, right in zip(base["frames"], arm["frames"], strict=True):
        for a, b in zip(left["players"], right["players"], strict=True):
            assert a["player_uid"] == b["player_uid"]
            if a.get("observation_ids"):
                assert a["observation_ids"] == b["observation_ids"]
            if a["position"] == b["position"]:
                continue
            counts["changed"] += 1
            counts["gained"] += int(a["position"] is None)
            counts["lost"] += int(b["position"] is None)
            counts["new_observations"] += int(bool(b["observation_ids"]))
            uid = b["player_uid"]
            spans.setdefault(uid, [right["video_ms"], right["video_ms"]])[1] = right["video_ms"]
    return dict(result, counts=dict(counts), changed_extents_ms=spans)


def inputs(path):
    if path.is_dir():
        for folder in sorted(path.glob("*/raw.json.gz")):
            yield folder.parent.name, gzip.decompress(folder.read_bytes())
    else:
        with tarfile.open(path) as archive:
            for member in archive:
                if member.isfile() and member.name.endswith("/raw.json.gz"):
                    yield Path(member.name).parent.name, gzip.decompress(archive.extractfile(member).read())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keys", nargs="+")
    args = parser.parse_args()
    seen = set()
    with args.output.open("x", encoding="utf-8") as stream:
        for key, payload in inputs(args.initial):
            if args.keys and key not in args.keys:
                continue
            if key in seen:
                raise ValueError(f"Duplicate input {key}")
            seen.add(key)
            print(json.dumps(dict(key=key, **compare(payload))), file=stream, flush=True)
    if not seen or args.keys and seen != set(args.keys):
        raise ValueError("Missing inputs")


if __name__ == "__main__":
    main()
