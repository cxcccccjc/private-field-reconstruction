"""Download and verify the two upstream baseline implementations."""

import json
from pathlib import Path
import hashlib
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE / "engine/outputs/manuscript_20261012/primary_artifact/project/work/upgrade/vendor"


def install():
    files = json.loads((HERE / "pinned_authors.json").read_text(encoding="utf8"))
    for item in files:
        dest = ROOT / item["repository"].split("/")[-1] / item["path"]
        assert dest.resolve().is_relative_to(ROOT.resolve())
        url = item["download_url"]
        assert url.startswith(
            "https://raw.githubusercontent.com/" + item["repository"] + "/" + item["commit"] + "/"
        )
        if dest.exists():
            payload = dest.read_bytes()
        else:
            with urlopen(url, timeout=75) as response:
                upstream = response.read()
            if hashlib.sha256(upstream).hexdigest() != item["upstream_sha256"]:
                raise RuntimeError("Upstream digest differs for " + url)
            payload = upstream.replace(b"\r\n", b"\n") + b"\n"
        if hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise RuntimeError("Source digest differs for " + url)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)
        print("Verified", item["repository"], item["path"])


if __name__ == "__main__":
    install()
