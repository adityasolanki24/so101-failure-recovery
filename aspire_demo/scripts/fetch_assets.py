"""Download only the pinned official MJCF assets. No remote code is executed."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

REPO = "lerobot/so101-tabletop-mujoco"
REVISION = "e68145d8bd793c27fa2c13e31369a616895c5acb"
ROOT = Path(__file__).resolve().parents[1] / "env" / "assets"


def main():
    existing = (
        json.loads((ROOT / "manifest.json").read_text())
        if (ROOT / "manifest.json").exists()
        else None
    )
    if existing:
        if existing["repo"] != REPO or existing["revision"] != REVISION:
            raise ValueError("Asset manifest revision mismatch")
        names = list(existing["sha256"])
    else:
        metadata = json.load(
            urllib.request.urlopen(
                f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}",
                timeout=30,
            )
        )
        names = [
            x["rfilename"]
            for x in metadata["siblings"]
            if x["rfilename"].startswith(("robotstudio_so101/", "textures/"))
            or x["rfilename"] in ("so101_tabletop.xml", "README.md")
        ]

    def fetch(name):
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(
                urllib.request.urlopen(
                    f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}",
                    timeout=60,
                ).read()
            )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if existing and digest != existing["sha256"].get(name):
            raise ValueError(
                f"Asset integrity mismatch: {name}; restore the pinned file before continuing"
            )
        return name, digest

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        hashes = dict(pool.map(fetch, names))
    (ROOT / "manifest.json").write_text(
        json.dumps(
            {
                "repo": REPO,
                "revision": REVISION,
                "license": "Apache-2.0",
                "sha256": hashes,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{len(hashes)} assets ready at {ROOT}")


if __name__ == "__main__":
    main()
