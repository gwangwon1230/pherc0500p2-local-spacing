"""Fetch only the exact meshes and CT blocks in the two manifests."""
import hashlib
import json
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

HOME = Path(__file__).resolve().parent
HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/"
VOLUME = HOST+"volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0/"


def jobs():
    meshes = json.loads((HOME/"inputs.json").read_text("utf8"))
    volumes = json.loads((HOME/"volumes.json").read_text("utf8"))
    if len(meshes)!=45 or len(volumes)!=42:
        raise ValueError("Unexpected number of entries")
    for tag,record in meshes.items():
        if not re.fullmatch(r"[0-9]{14}",tag):
            raise ValueError("Unexpected mesh identifier")
        for fn in ("meta.json","x.tif","y.tif","z.tif"):
            obj = record[fn]
            url = obj["url"]
            rest = url.removeprefix(HOST)
            if not url.startswith(HOST) or not re.fullmatch(
                "segments/"+tag+r"-[A-Za-z0-9_-]+/mesh/"+tag+
                r"-on-20250820143440-9\.362um\.tifxyz/"+re.escape(fn),rest):
                raise ValueError("Unrecognized object")
            yield HOME/"inputs"/tag/fn, obj
    for key,obj in volumes.items():
        if not re.fullmatch(r"\d{1,2}/\d{1,2}/\d{1,2}",key) or obj["url"]!=VOLUME+key:
            raise ValueError("Unexpected block")
        yield HOME/"ct"/(key.replace("/","_")+".bin"),obj


def get(item):
    path,obj = item
    size = obj["size"]
    if not 0<size<=2**21 or not path.resolve().is_relative_to(HOME):
        raise ValueError("Unexpected size or path")
    present = path.exists()
    if present:
        raw = path.read_bytes()
    else:
        with urlopen(obj["url"],timeout=45) as response:
            if response.geturl()!=obj["url"]:
                raise ValueError("Unexpected redirect")
            raw = response.read(size+1)
    if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=obj["sha256"]:
        raise ValueError("Input mismatch for "+path.name)
    if not present:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as f:
            f.write(raw)
    return size


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        verified=list(pool.map(get,jobs()))
    print("Verified",len(verified),"objects,",sum(verified),"bytes")
