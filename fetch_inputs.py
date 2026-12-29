"""Fetch only the 30 pinned PHerc0500P2 inputs from the public scroll data bucket."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PREFIX = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/"


def fetch(item):
    key, record = item
    if not re.fullmatch(r"(?:native|t2)/(?:meta\.json|[xyz]\.tif)|ct/\d+_\d+_\d+\.bin", key):
        raise ValueError(f"Unrecognized destination {key}")
    file = HERE / "data" / key
    if not file.resolve().is_relative_to(HERE / "data"):
        raise ValueError("Destination outside data directory")
    url, size = record["url"], record["size"]
    if not (url.startswith(PREFIX) and 0 < size <= 2097152):
        raise ValueError(f"Unexpected object {key}")
    if file.exists():
        if file.stat().st_size == size and sha256(file.read_bytes()).hexdigest() == record["sha256"]:
            return "Verified " + key
        raise ValueError(f"Existing file has unexpected contents: {key}")
    with urlopen(url, timeout=60) as stream:
        if stream.geturl() != url:
            raise ValueError("Unexpected redirect")
        data = stream.read(size + 1)
    if len(data) != size or sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Public object changed or was truncated: {key}")
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("xb") as output:
        output.write(data)
    return "Fetched " + key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-only", action="store_true", help="Skip the 22 CT blocks")
    args = parser.parse_args()
    manifest = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    entries = [kv for kv in manifest.items() if not args.mesh_only or not kv[0].startswith("ct/")]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for status in pool.map(fetch, entries):
            print(status)
