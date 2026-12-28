"""Download the edit history of one Wikipedia, and record or verify its SHA-256."""

import re
import sys
import urllib.request

from driftguard.common.config import file_sha256, load_config
from driftguard.common.download import download
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

CONFIG = REPO_ROOT / "configs" / "data" / "wikipedia.yaml"
# Wikimedia refuses clients that do not say what they are
AGENT = "driftguard (one file for an evaluation)"


def main() -> int:
    """Download and hash the file; returns the exit code."""
    config = load_config(CONFIG)
    archive = REPO_ROOT / config["raw_dir"] / config["archive"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading {config['url']} ({config['bytes'] / 1e6:,.0f} MB)", flush=True)
        opener = urllib.request.build_opener()
        opener.addheaders = [("User-Agent", AGENT)]
        download(config["url"], archive, opener=opener.open)
    if archive.stat().st_size != config["bytes"]:
        print(f"{archive} has {archive.stat().st_size:,} bytes instead of {config['bytes']:,}")
        return 1
    digest = file_sha256(archive)
    if config["sha256"] is None:
        # Wikimedia publishes none, so the first download sets it
        text = re.sub(r"^sha256: null$", f"sha256: {digest}", CONFIG.read_text(), flags=re.M)
        CONFIG.write_text(text)
        print(f"Recorded SHA-256 {digest} in {CONFIG}")
    elif digest != config["sha256"]:
        print(f"SHA-256 mismatch: expected {config['sha256']}, got {digest}")
        return 1
    print(f"{archive} is complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
