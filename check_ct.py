"""Check where a four-voxel in-plane step lands in the real PHerc0500P2 scan."""
import argparse
import json
from pathlib import Path
import numpy as np
from regrid import read_mesh, corners, complete, length
from sample_uv import Surface


def interp_grid(grid, xy):
    """Evaluate the two a-d triangles of a grid. Return a complete-cell mask."""
    x, y = np.floor(xy).astype(int).T
    h,w = grid.shape[:2]
    valid = (x>=0) & (x<w-1) & (y>=0) & (y<h-1)
    x,y = x.clip(0,w-2), y.clip(0,h-2)
    a,b,c,d = [m[y,x] for m in corners(grid)]
    u,v = (xy - np.stack([x,y],axis=1)).T
    values = (a*(1-np.maximum(u,v))[:,None] + b*(u-v).clip(min=0)[:,None]
              + c*(v-u).clip(min=0)[:,None] + d*np.minimum(u,v)[:,None])
    return values, valid & complete(grid)[y,x]


def trilinear(chunk, xyz):
    ix = np.floor(xyz).astype(int)
    f = xyz - ix
    value = np.zeros(len(xyz))
    for delta in np.ndindex((2,2,2)):
        x,y,z = (ix + delta).T
        weight = np.prod(np.where(delta,f,1-f),axis=1)
        value += chunk[z,y,x]*weight
    return value


def pick_chunks(root, reserved=False):
    """Maximize the count of interior T2 source cells in each three-chunk Z band."""
    p,_ = read_mesh(root/'t2')
    cells = np.stack(corners(p),axis=2)[complete(p)]
    keys = (cells//128).astype(int)
    valid = (np.all(keys == keys[:,0:1],axis=(1,2)) &
             np.all((cells%128 > 1) & (cells%128 < 126),axis=(1,2)))
    keys,counts = np.unique(keys[valid,0,::-1],axis=0,return_counts=True)
    for z in range(17,50,3):
        choices = np.where((keys[:,0]>=z) & (keys[:,0]<z+3))[0]
        first = keys[choices[np.argmax(counts[choices])]]
        if reserved:
            apart = np.abs(keys[choices,1:]-first[1:]).max(axis=1) >= 4
            choices = choices[apart]
        yield keys[choices[np.argmax(counts[choices])]]


def probes(folder, result, distance=4.0):
    """Generate the same physical queries on all methods, then intersect support."""
    p, old_step = read_mesh(folder)
    q, out_step = read_mesh(result/'surface.tifxyz')
    metrics = json.loads((result/'metrics.json').read_text(encoding='utf8'))
    with np.load(result/'correspondence.npz',allow_pickle=False) as arrays:
        mask = arrays['accepted']
        uv = arrays['destination_xy'].astype(float)
    # Each undirected accepted horizontal or vertical edge occurs just once.
    horizontal = np.pad(mask,((0,1),(0,0))) | np.pad(mask,((1,0),(0,0)))
    vertical = np.pad(mask,((0,0),(0,1))) | np.pad(mask,((0,0),(1,0)))
    def edges(a):
        return (np.vstack([a[:-1][vertical],a[:,:-1][horizontal]]),
                np.vstack([a[1:][vertical],a[:,1:][horizontal]]))
    a,b = edges(p)
    u,v = edges(uv)
    diff = (b-a)*distance
    extent = length(v-u)*out_step
    fraction = distance/extent
    queries = u+(v-u)*fraction[:,None]
    estimated, ok = interp_grid(q,queries)
    direct = Surface(p,uv,mask).at(queries)
    ok &= np.isfinite(direct).all(axis=1)
    if min(metrics['median_step'],old_step) < distance:
        raise ValueError('The test displacement exceeds the nominal edge length')
    ok &= (length(b-a)>=distance) & (extent>=distance)
    samples = {
        'reference':a+diff/length(b-a)[:,None],
        'published':a+diff/old_step,
        'global_median':a+diff/metrics['median_step'],
        'local_map':direct,
        'exported':estimated,
    }
    return {name: arr[ok] for name,arr in samples.items()}, len(ok)


def describe(values):
    return {key:round(float(stat),5) for key,stat in zip(
        ('mean','median','p90','p99'),(values.mean(),*np.percentile(values,[50,90,99])))}


def check(data, result, name, reserved=False):
    xyzs, n = probes(data/name,result)
    ref = xyzs['reference']
    g = {method:[] for method in xyzs}
    accepted = []
    by_tile = []
    for zyx in pick_chunks(data,reserved):
        key = '_'.join(map(str,zyx))
        path = data/'ct'/(key+'.bin')
        chunk = np.fromfile(path,dtype=np.uint8).reshape((128,128,128))
        low = zyx[::-1]*128
        valid = np.logical_and.reduce([((a>=low)&(a<low+127)).all(axis=1) for a in xyzs.values()])
        accepted.append(valid)
        for method, points in xyzs.items():
            g[method].append(trilinear(chunk,points[valid]-low))
        tile = {'zyx':key, 'n':int(valid.sum())}
        if valid.any():
            tile['gray_mae'] = {k:round(float(np.abs(v[-1]-g['reference'][-1]).mean()),4)
                                for k,v in g.items() if k!='reference'}
        by_tile.append(tile)
    gray = {k:np.concatenate(v) for k,v in g.items()}
    if not len(gray['reference']) or not np.ptp(gray['reference']):
        raise ValueError('No nontrivial CT samples')
    assert np.logical_or.reduce(accepted).sum()==len(gray['reference'])
    return {'mesh':name, 'reserved':reserved, 'candidate_edges':n, 'supported_probes':len(ref),
            'step_voxels':4, 'ct_probes':len(gray['reference']),
            'position_error_voxels_all_supported':{k:describe(length(arr-ref))
                               for k,arr in xyzs.items() if k!='reference'},
            'ct_absolute_gray_error_0_255':{k:describe(np.abs(arr-gray['reference']))
                               for k,arr in gray.items() if k!='reference'},
            'tiles':by_tile}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('results',type=Path)
    args = parser.parse_args()
    for name in ['native','t2']:
        for reserved, report in [(False,'ct_check.json'), (True,'ct_reserved.json')]:
            result = args.results/name
            info = check(args.data, result, name, reserved)
            with (result/report).open('x',encoding='utf8') as f:
                json.dump(info,f,indent=2)
            print(name, report, info['ct_probes'], info['ct_absolute_gray_error_0_255'])
