"""Redistribute a TIFXYZ surface while retaining a map to its original grid.

Inputs are local, single-channel float32 XYZ arrays in level-zero voxels.
No network calls. Writes only to a new directory. See README.md for limits.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def length(a):
    return np.sqrt((a * a).sum(axis=-1))


def dot(a, b):
    return (a * b).sum(axis=-1)


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def grid(shape):
    y, x = np.indices(shape, dtype=float)
    return np.stack((x, y), axis=-1)


def corners(a):
    return a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]


def complete(p):
    return np.logical_and.reduce(corners((p != -1).any(axis=-1)))


def read_mesh(folder):
    layers = [cv2.imread(str(folder / (k + '.tif')), cv2.IMREAD_UNCHANGED) for k in 'xyz']
    if any(a is None or a.ndim != 2 or a.dtype != np.float32 for a in layers):
        raise ValueError('Expected x.tif, y.tif, z.tif, all single-channel float32')
    p = np.stack(layers, axis=-1).astype(float)
    if not np.isfinite(p).all() or ((p < 0).any(axis=-1) & (p != -1).any(axis=-1)).any():
        raise ValueError('Expected nonnegative coordinates or (-1,-1,-1)')
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf8'))
    scales = np.asarray(meta['scale'], dtype=float)
    if (scales.shape != (2,) or not np.isfinite(scales).all() or
            not np.isclose(scales[0], scales[1]) or scales.min() <= 0):
        raise ValueError('This implementation requires equal positive X and Y scale')
    return p, float(1 / scales[0])


def lengths(p):
    a, b, c, d = corners(p)
    return np.stack([length(b-a), length(d-c), length(c-a), length(d-b),
                     length(d-a) / np.sqrt(2), length(c-b) / np.sqrt(2)], axis=-1)


def metric(p, step):
    # Centered tangents and the positive square root of their 2x2 Gram matrix.
    a, b, c, d = corners(p / step)
    u, v = (b-a+d-c)/2, (c-a+d-b)/2
    xx, xy, yy = dot(u, u), dot(u, v), dot(v, v)
    area = length(np.cross(u, v))
    den = np.sqrt(xx + yy + 2 * area).clip(min=1e-12)
    sx, sy, sxy = (xx + area)/den, (yy + area)/den, xy/den
    # A torn or collapsed cell should not prescribe a target metric.
    edge = lengths(p) / step
    n1, n2 = np.cross(b-a, d-a), np.cross(d-a, c-a)
    trusted = (complete(p) & (edge.min(-1) > .35) & (edge.max(-1) < 1.9)
               & (area > .30) & (area < 2.3) & (dot(n1, n2) > .35*length(n1)*length(n2)))
    return sx, sy, sxy, trusted


def solve(p, step, iterations=24):
    """Fit planar coordinates by alternating local rotations and a Poisson solve."""
    sx, sy, sxy, keep = metric(p, step)
    if not keep.any():
        raise ValueError('No coherent faces')
    h, w = p.shape[:2]
    # Even extensions allow the CPU cosine transform to handle odd input sizes.
    H, W = h+h%2, w+w%2
    uv = grid((H, W))
    eig = 4*(np.sin(np.pi*np.arange(H)/(2*H))[:, None]**2 +
             np.sin(np.pi*np.arange(W)/(2*W))[None, :]**2)
    eig[0, 0] = 1.
    for _ in range(iterations):
        a, b, c, d = corners(uv[:h, :w])
        du, dv = (b-a+d-c)/2, (c-a+d-b)/2
        cx = du[..., 0]*sx + dv[..., 1]*sy + (du[..., 1]+dv[..., 0])*sxy
        cy = du[..., 1]*sx - dv[..., 0]*sy + (dv[..., 1]-du[..., 0])*sxy
        norm = np.hypot(cx, cy).clip(min=1e-12)
        r = np.stack([cx/norm, cy/norm], axis=-1)
        s = np.stack([-r[..., 1], r[..., 0]], axis=-1)
        tx = sx[..., None]*r + sxy[..., None]*s
        ty = sxy[..., None]*r + sy[..., None]*s
        # Both incident cells contribute half an edge. Missing constraints
        # keep the current edge, rather than dragging the border to a rectangle.
        ry, rx = np.zeros_like(uv[:-1]), np.zeros_like(uv[:, :-1])
        for i in (0, 1):
            row = np.s_[i:i+h-1, :w-1]
            col = np.s_[:h-1, i:i+w-1]
            rx[row] += .5*keep[..., None]*(tx - ((b-a) if i == 0 else (d-c)))
            ry[col] += .5*keep[..., None]*(ty - ((c-a) if i == 0 else (d-b)))
        rhs = np.zeros_like(uv)
        rhs[1:] += ry
        rhs[:-1] -= ry
        rhs[:, 1:] += rx
        rhs[:, :-1] -= rx
        for k in (0, 1):
            spectrum = cv2.dct(np.ascontiguousarray(rhs[..., k]))
            spectrum[0, 0] = 0
            uv[..., k] += cv2.idct(spectrum / eig)
    uv = uv[:h, :w]
    a, b, c, d = corners(uv)
    nonfold = (cross2(b-a, d-a) > .10) & (cross2(d-a, c-a) > .10)
    return uv, keep & nonfold


def supported_vertices(faces):
    v = np.zeros((faces.shape[0]+1, faces.shape[1]+1), bool)
    for view in corners(v):
        view |= faces
    return v


def unsupported_boxes(keep, *points):
    """Conservative test: every cell in each source footprint must be accepted."""
    bad = np.pad((~keep).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    lo = np.floor(np.minimum.reduce(points)).astype(int)
    hi = np.ceil(np.maximum.reduce(points)).astype(int)
    limit = np.array(keep.shape[::-1])
    lo = np.clip(lo, 0, limit-1)
    hi = np.clip(hi, lo+1, limit)
    x, y = lo[..., 0], lo[..., 1]
    X, Y = hi[..., 0], hi[..., 1]
    return bad[Y,X] - bad[Y,x] - bad[y,X] + bad[y,x] > 0


def raster(p, uv, keep, ratio):
    """Sample only inside coherent triangles. Mask overlapping, distinct preimages."""
    shift = np.floor(uv.min(axis=(0, 1))*ratio) - 1
    dst = uv*ratio - shift
    width, height = np.ceil(dst.max(axis=(0, 1))).astype(int) + 2
    if height * width > 12_000_000:
        raise ValueError('Requested mesh is too dense')
    q = np.full((height*width, 3), -1., dtype=float)
    src = np.full((height*width, 2), -1., dtype=float)
    indices, points = [], []
    for obj in (dst, p, grid(p.shape[:2])):
        a, b, c, d = [v[keep] for v in corners(obj)]
        indices.append((np.vstack((a, a)), np.vstack((b, d)), np.vstack((d, c))))
    a, b, c = indices[0]
    lo = np.ceil(np.minimum(np.minimum(a,b), c)-1e-9).astype(int)
    hi = np.floor(np.maximum(np.maximum(a,b), c)+1e-9).astype(int)
    span = hi-lo+1
    count = span.prod(axis=1)
    if count.sum() > 10_000_000:
        raise ValueError('Too many triangle candidates for this in-memory implementation')
    tri = np.repeat(np.arange(len(a)), count)
    offset = np.arange(len(tri)) - (np.cumsum(count)-count)[tri]
    xy = lo[tri] + np.stack([offset % span[tri,0], offset // span[tri,0]], axis=1)
    e, f = b-a, c-a
    z = xy-a[tri]
    det = cross2(e, f)[tri]
    u = cross2(z, f[tri])/det
    v = cross2(e[tri], z)/det
    ok = (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)
    tri, xy, u, v = tri[ok], xy[ok], u[ok,None], v[ok,None]
    key = xy[:, 1]*width+xy[:, 0]
    weights = np.hstack([1-u-v, u, v]).clip(min=0)
    weights /= weights.sum(axis=1, keepdims=True)
    for i, j, k in indices[1:]:
        points.append(i[tri]*weights[:,0:1]+j[tri]*weights[:,1:2]+k[tri]*weights[:,2:3])
    q[key], src[key] = points
    conflict = key[length(src[key]-points[1]) > 1e-6]
    q[conflict], src[conflict] = -1, -1
    q = q.reshape(height, width, 3).astype(np.float32)
    src = src.reshape(height, width, 2).astype(np.float32)
    # Check the exact float32 maps we will distribute, including the footprint
    # of a short edge crossing a narrow, untrustworthy part of the source grid.
    drop = np.zeros((height, width), bool)
    pitch = step_from_mesh(p)/ratio
    for ax in (0, 1):
        left, right = (np.s_[:-1], np.s_[1:]) if ax == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        m, n = src[left], src[right]
        bad = ((m[...,0] >= 0) & (n[...,0] >= 0)
               & (unsupported_boxes(keep,m,n) | (length(m-n) > 2.7/ratio)
                  | (length(q[left]-q[right]) > 1.7*pitch)))
        drop[left] |= bad
        drop[right] |= bad
    a,b,c,d = corners(src)
    invalid = complete(q) & (unsupported_boxes(keep,a,b,c,d) |
                             (cross2(b-a,d-a) <= 0) | (cross2(d-a,c-a) <= 0))
    drop[:-1,:-1] |= invalid
    q[drop], src[drop] = -1, -1
    supported = supported_vertices(complete(q))
    q[~supported], src[~supported] = -1, -1
    return q, src, shift


def step_from_mesh(p):
    edges = lengths(p)[complete(p), :4]
    if not edges.size:
        raise ValueError('No complete source cells')
    step = float(np.median(edges))
    if step <= 0:
        raise ValueError('Degenerate source geometry')
    return step


def error_summary(a):
    abs_pct = np.abs(a-1)*100
    return {f'p{n}': round(float(v), 4)
            for n,v in zip((50,90,95,99),np.percentile(abs_pct,[50,90,95,99]))}


def surface_area(p, mask):
    a,b,c,d = (v[mask].astype(float) for v in corners(p))
    return float((length(np.cross(b-a,d-a))+length(np.cross(d-a,c-a))).sum()/2)


def run(folder, out, target=None):
    p, old = read_mesh(folder)
    step = step_from_mesh(p)
    target = float(target if target is not None else step/2)
    if not np.isfinite(target) or not .125*step <= target <= 1.25*step:
        raise ValueError('Target pitch must be 0.125 to 1.25 times the median edge')
    uv, keep = solve(p, step)
    q, src, shift = raster(p, uv, keep, step/target)
    valid = (q[..., 0] >= 0)
    if not complete(q).any():
        raise ValueError('No supported cells left')
    raw = lengths(p)
    all_faces = complete(p)
    corrected = lengths(q.astype(float))[complete(q)]
    area_before, area_kept = surface_area(p,all_faces), surface_area(p,keep)
    area_after = surface_area(q,complete(q))
    metrics = {
        'source_shape_yx': list(p.shape[:2]), 'output_shape_yx': list(q.shape[:2]),
        'published_step': old, 'median_step': step, 'output_step': target,
        'source_cells': int(all_faces.sum()), 'fitted_cells': int(keep.sum()),
        'output_cells': len(corrected), 'output_vertices': int(valid.sum()),
        'fitted_pct': round(100*keep.sum().item()/all_faces.sum().item(),3),
        'area_voxels_squared': {'all':area_before, 'accepted':area_kept, 'exported':area_after},
        'area_pct_of_accepted': round(100*area_after/area_kept,3),
        'area_pct_of_all': round(100*area_after/area_before,3),
    }
    uv_lengths = lengths(uv)
    for label, axes in [('diagonal',slice(4,6)), ('axis',slice(0,4))]:
        metrics['absolute_'+label+'_pitch_error_pct'] = {
            'published_all': error_summary(raw[all_faces,axes]/old),
            'global_median_all': error_summary(raw[all_faces,axes]/step),
            'global_median_same_cells': error_summary(raw[keep,axes]/step),
            'local_uv_same_cells': error_summary(raw[keep,axes]/(uv_lengths[keep,axes]*step)),
            'resampled_complete_output': error_summary(corrected[:,axes]/target)
        }
    out.mkdir(parents=True,exist_ok=False)
    mesh = out / 'surface.tifxyz'
    mesh.mkdir()
    for k, axis in enumerate('xyz'):
        if not cv2.imwrite(str(mesh / (axis+'.tif')), q[...,k], [cv2.IMWRITE_TIFF_COMPRESSION,1]):
            raise IOError('TIFF write failed')
    meta = {'format':'tifxyz','type':'seg','uuid':out.name,
            'scale':[1/target]*2, 'bbox':[q[valid].min(0).tolist(),q[valid].max(0).tolist()]}
    (mesh/'meta.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    mapped = (uv*step/target-shift).astype(np.float32)
    mapped[~supported_vertices(keep)] = -1
    np.savez_compressed(out/'correspondence.npz', source_xy=src,
                        destination_xy=mapped, accepted=keep)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf8')
    print(out, json.dumps(metrics))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--step',type=float,help='output spacing, in full-resolution voxels')
    args = parser.parse_args()
    run(args.source,args.destination,args.step)
