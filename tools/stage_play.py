"""Put the light and the sharp version of the play where the page expects them, with one manifest.

The files are cached for a year, so they live in a folder named after their contents.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    light, sharp, out = map(Path, sys.argv[1:4])
    a, b = (json.loads((p / "play.json").read_text()) for p in (light, sharp))
    if (a["moments"], a["cameras"], a["firstSecond"]) != (b["moments"], b["cameras"], b["firstSecond"]):
        sys.exit("the two versions show different footage")
    version = hashlib.sha256((light / "play.json").read_bytes() + (sharp / "play.json").read_bytes()).hexdigest()[:8]
    if out.exists():
        shutil.rmtree(out)
    for source, target in ((light / "cam", "cam"), (light / "moment", "moment"), (sharp / "moment", "hd")):
        (out / version / target).mkdir(parents=True)
        for f in source.glob("*.bin"):
            os.link(f, out / version / target / f.name)
    a["files"] = version
    a["hd"] = {"width": b["width"], "height": b["height"], "codec": b["codec"]["moment"],
               "setup": b["setup"]["moment"], "momentBytes": b["momentBytes"]}
    (out / "play.json").write_text(json.dumps(a, separators=(",", ":")))
    files = [f for f in out.rglob("*") if f.is_file()]
    print(f"{len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
