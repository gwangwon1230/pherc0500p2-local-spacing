"""Freeze a third PHerc0500P2 holdout using T2 mesh geometry alone.

No CT files are read by this module. Run before receive.py.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent.parent
PUBLIC, DATA = WORK / "public", WORK / "data"
sys.path.insert(0, str(PUBLIC))
from check_ct import pick_chunks
from regrid import read_mesh, complete, corners

ROOT = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
        "PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0/")
SIZE = 128 ** 3
BANDS = range(17, 50, 3)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=True) + "\n").encode("ascii")


def outpath(key):
    return "ct/" + "_".join(map(str, key)) + ".bin"


def url(key):
    return ROOT + "/".join(map(str, key))


def population():
    p, _ = read_mesh(DATA / "t2")
    cells = np.stack(corners(p), axis=2)[complete(p)]
    keys = (cells // 128).astype(int)
    inside = (np.all(keys == keys[:, :1], axis=(1,2)) &
              np.all((cells % 128 > 1) & (cells % 128 < 126), axis=(1,2)))
    keys, counts = np.unique(keys[inside, 0, ::-1], axis=0, return_counts=True)
    return {tuple(map(int,k)): int(n) for k,n in zip(keys, counts)}


def dxy(a, b):
    return max(abs(a[1]-b[1]), abs(a[2]-b[2]))


def choose(counts, first, second):
    left = [k for k in counts if k != first and k != second]
    if not left:
        raise ValueError("No unused block in this band")
    radius = {k:min(dxy(k, first), dxy(k, second)) for k in left}
    threshold = min(3, max(radius.values()))
    eligible = [k for k in left if radius[k] >= threshold]
    chosen = min(eligible, key=lambda k: (-counts[k], k))
    return chosen, threshold, len(left), len(eligible)


def plan():
    manifest = json.loads((PUBLIC / "inputs.json").read_text(encoding="utf8"))
    sources = {}
    for name in ("t2/meta.json", "t2/x.tif", "t2/y.tif", "t2/z.tif"):
        source = DATA / name
        record = manifest[name]
        if source.stat().st_size != record["size"] or digest(source) != record["sha256"]:
            raise ValueError("T2 geometry differs from the pinned public input")
        sources[name] = record
    counts = population()
    firsts = [tuple(map(int,k)) for k in pick_chunks(DATA, False)]
    seconds = [tuple(map(int,k)) for k in pick_chunks(DATA, True)]
    prior_keys = {outpath(k) for k in firsts + seconds}
    if len(prior_keys) != 22 or prior_keys != {n for n in manifest if n.startswith("ct/")}:
        raise ValueError("Prior pair mismatch")
    for key in firsts+seconds:
        ref = manifest[outpath(key)]
        if ref["size"] != SIZE or ref["url"] != url(key):
            raise ValueError("Unexpected scan or byte count in prior manifest")
    picks = []
    for z, a, b in zip(BANDS, firsts, seconds, strict=True):
        group = {k:n for k,n in counts.items() if z <= k[0] < z+3}
        k, threshold, nleft, neng = choose(group, a, b)
        if outpath(k) in prior_keys or any(c < 0 for c in k):
            raise ValueError("Invalid or reused key")
        picks.append({
            "band_zyx_z_inclusive":[z, z+2], "first_zyx":a, "second_zyx":b,
            "remaining_count":nleft, "selection_radius":threshold, "eligible_count":neng,
            "fallback":threshold < 3, "zyx":k, "interior_t2_cells":group[k],
            "xy_chebyshev_from_first":dxy(k,a), "xy_chebyshev_from_second":dxy(k,b),
            "key":outpath(k), "url":url(k), "size":SIZE,
        })
    if len({row["key"] for row in picks}) != 11:
        raise ValueError("Expected eleven distinct new blocks")
    return {
        "source_sha256":{p.name:digest(p) for p in
                         (PUBLIC/"inputs.json", PUBLIC/"check_ct.py", PUBLIC/"regrid.py", Path(__file__))},
        "geometry_inputs":sources,
        "rule":[
            "Source geometry only. A complete T2 cell has four present corners in one 128^3 block, all local coordinates strictly between 1 and 126.",
            "Each three-block Z band excludes the two original choices from check_ct.pick_chunks. Coordinates are Z,Y,X in level-0 block units.",
            "Use only blocks with XY Chebyshev distance at least 3 from both prior choices. If none, maximize the lesser of the two distances.",
            "Within the eligible set maximize the number of interior T2 cells, then choose the lexicographically smallest Z,Y,X.",
        ],
        "blocks":picks,
    }


def locked_plan():
    result = plan()
    if (HERE/"selection.json").read_bytes() != encode(result):
        raise ValueError("Frozen selection differs from recomputation")
    return result


if __name__ == "__main__":
    lock = HERE / "selection.json"
    if not lock.exists():
        payload = encode(plan())
        with lock.open("xb") as f:
            f.write(payload)
    chosen = locked_plan()["blocks"]
    print("Selection SHA-256", digest(lock))
    print("selected",len(chosen),"fallbacks",sum(r["fallback"] for r in chosen))
    for r in chosen:
        print(r["key"],r["interior_t2_cells"],r["xy_chebyshev_from_first"],r["xy_chebyshev_from_second"])
