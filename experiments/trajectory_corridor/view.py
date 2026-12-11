"""Build a local side-by-side report from completed evaluations."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from src.team_analysis.minimap import rib_to_broadcast_plot


def build(results, catalog, destination):
    paths = {
        r["map_id"]: catalog.parent / r["rel_path"]
        for r in map(json.loads, catalog.read_bytes().splitlines())
        if r.get("rel_path")
    }
    maps = {
        hashlib.sha256(p.read_bytes()).hexdigest(): p
        for p in Path("web/public/minimaps").glob("*.png")
    }
    images = {}
    windows = []
    for file in sorted(results.glob("*.view")):
        key = file.stem
        info = json.loads(file.with_suffix(".json").read_bytes())
        mid, num = key.split("-r")
        payload = paths[mid].read_bytes()
        if hashlib.sha256(payload).hexdigest() != info["pin"]["replay"]:
            raise ValueError(key)
        rep = json.loads(payload)["replayData"]
        rnd = next(r for r in rep["rounds"] if r["roundNum"] == int(num))
        for v in json.loads(file.read_bytes()):
            image = maps[v["map_digest"]]
            images[image.stem] = base64.b64encode(image.read_bytes()).decode()
            pid = v["uid"].rsplit("-", 1)[1]
            snapshots = {
                e["t"]: rib_to_broadcast_plot(
                    e["pos"]["x"], e["pos"]["y"], rep["bounds"], rep["map"]
                )
                for e in rnd["events"]
                if e["type"] == "snapshot" and str(e["actorId"]) == pid
            }
            seq = v["seq"]
            changes = [
                (a, b)
                for a, b in info["changes"]
                if a["pid"] == pid and seq[0][0] <= a["pts"] <= seq[-1][0]
            ]
            refs = [[a["pts"], *snapshots[a["rib_ms"]]] for a, b in changes]
            windows.append(
                dict(
                    key=key,
                    name=v["name"],
                    map=image.stem,
                    seq=seq,
                    refs=refs,
                    before=sum(a["severe"] for a, b in changes),
                    after=sum(b["severe"] for a, b in changes),
                )
            )
    data = json.dumps(
        dict(images=images, windows=sorted(windows, key=lambda v: -v["before"])),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    destination.write_text(
        Path(__file__)
        .with_name("view.html")
        .read_text(encoding="utf-8")
        .replace("__DATA__", data),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("results", "catalog", "destination"):
        parser.add_argument(k, type=Path)
    build(**vars(parser.parse_args()))
