"""Within-surface comparison, using raw CT blocks and the frozen release code."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import regrid as rg
from sample_uv import Surface

HOME=Path(__file__).resolve().parent
SHAPE=np.array([4196,4196,7057])
AT=4.
TICK=6.
cv2.setNumThreads(1)

def verified(path, meta):
    raw=path.read_bytes()
    if len(raw)!=meta["size"] or sha256(raw).hexdigest()!=meta["sha256"]:
        raise ValueError("Unexpected file contents at "+path.name)
    return raw

def block(zyx,manifest):
    key="/".join(map(str,zyx))
    if not re.fullmatch(r"\d{1,2}/\d{1,2}/\d{1,2}",key):raise ValueError(key)
    path=HOME/"ct"/(key.replace("/","_")+".bin")
    if key not in manifest:raise ValueError("Unpinned CT input")
    return np.frombuffer(verified(path,manifest[key]),dtype=np.uint8).reshape((128,)*3)

def sample(data,xyz):
    idx=np.floor(xyz).astype(int)
    frac=xyz-idx
    values=np.zeros(len(idx))
    for delta in np.ndindex((2,2,2)):
        x,y,z=(idx+delta).T
        weights=np.where(delta,frac,1-frac).prod(axis=1)
        values+=data[z,y,x]*weights
    return values

def interior(grid,mask):
    a,b,c,d=[layer[mask] for layer in rg.corners(grid)]
    mid=np.vstack([b,c])
    a,d=np.tile(a,(2,1)),np.tile(d,(2,1))
    start=.6*a+.3*mid+.1*d
    offset=-.45*a+.1*mid+.35*d
    return start,offset

def test_one(tag,inputs,vol):
    path=HOME/"inputs"/tag
    if not re.fullmatch(r"[0-9]{14}",tag) or tag=="20250611171318":
        raise ValueError("Unsupported or pilot input")
    for filename in ("x.tif","y.tif","z.tif","meta.json"):
        verified(path/filename,inputs[filename])
    p,_=rg.read_mesh(path)
    scale=rg.step_from_mesh(p)
    uv,mask=rg.solve(p,scale)
    if not mask.any():raise ValueError("Empty accepted set")
    valid=rg.complete(p)
    raw=rg.lengths(p)[mask,4:6]
    scales=rg.lengths(uv)[mask,4:6]*scale
    result=dict(segment=tag,cells=int(valid.sum()),kept=int(mask.sum()),
                retained_area_pct=100*rg.surface_area(p,mask)/rg.surface_area(p,valid),
                global_diag_p90=rg.error_summary(raw/scale)["p90"],
                local_diag_p90=rg.error_summary(raw/scales)["p90"])
    # Coordinates match the direct-query convention of the original six-voxel export.
    uv=uv*scale/TICK
    uv=(uv-np.floor(uv.min(axis=(0,1)))+1).astype(np.float32).astype(float)
    start,offset=interior(p,mask)
    org,delta=interior(uv,mask)
    actual=rg.length(offset)
    local=rg.length(delta)*TICK
    global_len=scale*np.hypot(.45,.35)
    plausible=(actual>=AT)&(local>=AT)&(global_len>=AT)
    ref=start+offset*(AT/actual.clip(min=1e-10))[:,None]
    baseline=start+offset*(AT/global_len)
    query=org+delta*(AT/local.clip(min=1e-10))[:,None]
    # Choose by reference-point density before looking at candidate outputs or intensities.
    bins=np.floor(ref/128).astype(int)
    inside=((ref>=0)&(ref<SHAPE-1)&((ref%128)<127)).all(axis=1)
    keys,counts=np.unique(bins[inside & (actual>=AT)],axis=0,return_counts=True)
    if not len(keys):raise ValueError("No eligible interior point")
    xyz=keys[np.argmax(counts)]
    zyx=xyz[::-1]
    low=128*xyz
    result["chunk_zyx"]="_".join(map(str,zyx))
    here=plausible&inside&(bins==xyz).all(axis=1)
    point=Surface(p,uv,mask).at(query[here])
    all_xyz=np.stack([ref[here],baseline[here],point],axis=1)
    good=np.isfinite(all_xyz).all(axis=(1,2))
    good &= ((all_xyz>=low)&(all_xyz<low+127)&(all_xyz<SHAPE-1)).all(axis=(1,2))
    result["candidates"]=int(counts.max())
    result["probes"]=int(good.sum())
    if not good.any():raise ValueError("No supported interior point")
    triplet=all_xyz[good]
    data=block(zyx,vol)
    gray=np.stack([sample(data,x-low) for x in triplet.transpose(1,0,2)],axis=1)
    for index,mode in enumerate(["global","local"],1):
        result[mode+"_ct_mae"]=float(np.mean(abs(gray[:,index]-gray[:,0])))
        result[mode+"_position_mae"]=float(np.mean(rg.length(triplet[:,index]-triplet[:,0])))
    return result

def main():
    records=json.loads((HOME/"inputs.json").read_text("utf8"))
    assert len(records)==45 and "20250611171318" not in records
    target=HOME/"volumes.json"
    vol=json.loads(target.read_text("utf8"))
    rows=[]
    for tag,record in sorted(records.items()):
        rows.append(test_one(tag,record,vol))
        if len(rows)%5==0: print("done",len(rows),flush=True)
    if len(rows)!=45:raise RuntimeError("Incomplete group")
    with (HOME/"reproduced.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    a=lambda k:np.asarray([r[k] for r in rows])
    print("Unique CT blocks",len(vol),"probes",sum(a("probes")))
    for metric in ("diag_p90","position_mae","ct_mae"):
        b=a("global_"+metric)
        c=a("local_"+metric)
        print(metric,"medians",np.median(b),np.median(c),"improve",sum(c<b),"tie",sum(c==b))
    print("Accepted area percent min/median/max",np.percentile(a("retained_area_pct"),[0,50,100]))

if __name__=="__main__":
    main()
