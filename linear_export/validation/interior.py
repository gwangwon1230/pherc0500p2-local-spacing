"""Geometry-only audit of two equal-resolution exports with the same UV map.

The source surface always uses a-b-d and a-d-c triangles. Each accepted
triangle contributes six strictly interior probes, with equal sample weights.
Only the reconstruction rule on the output grid varies. Output is JSON.
Without --candidate, the reference export is compared to itself.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'public'))
from regrid import read_mesh


WEIGHTS = np.array([[63, 26, 11], [11, 63, 26], [26, 11, 63],
                    [17, 46, 37], [37, 17, 46], [46, 37, 17]], float) / 100
MODES = ('main_ad', 'cross_bc', 'bilinear')


def quads(p):
    return p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]


def cells(valid):
    return np.logical_and.reduce(quads(valid))


def changes(b, c):
    return dict(base=int(b.sum()), candidate=int(c.sum()), common=int((b & c).sum()),
                lost=int((b & ~c).sum()), added=int((~b & c).sum()))


def stats(x):
    names = ('mean', 'median', 'p90', 'p99', 'max')
    if not len(x):
        return dict.fromkeys(names)
    return {k: float(v) for k, v in zip(
        names, [x.mean(), *np.percentile(x, [50, 90, 99]), x.max()])}


def norm(x):
    return np.sqrt(np.einsum('...i,...i->...', x, x))


def dot(x, y):
    return np.einsum('...i,...i->...', x, y)


def normals(p, idx, mode):
    a, b, c, d = [v[idx] for v in quads(p)]
    if mode == 'main_ad':
        return np.cross(b-a, d-a), np.cross(d-a, c-a)
    return np.cross(b-a, c-a), np.cross(d-b, c-b)


def inspect(base, cand, bm, cm, step):
    """Flag nonacute angles between adjacent face normals, not global overlap."""
    eps = 1e-8 * step**2
    report = {'double_area_tolerance': eps}
    common = bm & cm
    def fold(u, v):
        return (dot(u, v) <= 0) & (norm(u) > eps) & (norm(v) > eps)

    def seam_counts(grid, mask, mode):
        # The upper triangle shares its top edge with the lower triangle
        # in the preceding row. Left/right ownership depends on diagonal.
        upper, lower = normals(grid, mask, mode)
        left, right = (lower, upper) if mode == 'main_ad' else (upper, lower)
        ids = np.zeros(mask.shape, dtype=int)
        ids[mask] = np.arange(mask.sum())
        vertical = mask[1:] & mask[:-1]
        horizontal = mask[:, 1:] & mask[:, :-1]
        fv = fold(upper[ids[1:][vertical]], lower[ids[:-1][vertical]])
        fh = fold(left[ids[:, 1:][horizontal]], right[ids[:, :-1][horizontal]])
        return np.concatenate((fv, fh))

    for mode in MODES[:2]:
        out = {}
        for name, grid, mask in [('base', base, bm), ('candidate', cand, cm)]:
            u, v = normals(grid, mask, mode)
            du, dv = norm(u), norm(v)
            out[name] = dict(
                degenerate_triangles=int((du <= eps).sum() + (dv <= eps).sum()),
                min_double_area=float(min(du.min(), dv.min())) if mask.any() else None,
                fold_flags=int(((du > eps) & (dv > eps) & (dot(u, v) <= 0)).sum()))
        before = normals(base, common, mode)
        after = normals(cand, common, mode)
        out['fold_flags_on_common'] = changes(fold(*before), fold(*after))
        out['fold_flags_across_common_cells'] = changes(
            seam_counts(base, common, mode), seam_counts(cand, common, mode))
        out['reversed_or_perpendicular_vs_base'] = sum(
            int(fold(a, b).sum()) for a, b in zip(before, after))
        report[mode] = out
    return report


def locate(uv, bm, cm):
    x, y = np.floor(uv).astype(np.int64).T
    h, w = bm.shape
    bounds = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    y = y.clip(0, h-1)
    x = x.clip(0, w-1)
    b, c = bounds & bm[y, x], bounds & cm[y, x]
    ok = b & c
    idx = y[ok], x[ok]
    u, v = uv[ok].T - np.array([idx[1], idx[0]])
    return b, c, ok, idx, u[:, None], v[:, None]


def reconstruct(abcd, u, v, mode):
    a, b, c, d = abcd
    if mode == 'main_ad':
        return (a*(1-np.maximum(u, v)) + b*np.maximum(u-v, 0)
                + c*np.maximum(v-u, 0) + d*np.minimum(u, v))
    if mode == 'cross_bc':
        return (a*np.maximum(1-u-v, 0) + b*np.minimum(u, 1-v)
                + c*np.minimum(v, 1-u) + d*np.maximum(u+v-1, 0))
    return (a*(1-u)+b*u)*(1-v) + (c*(1-u)+d*u)*v


def evaluate(source, base_dir, candidate=None):
    src, _ = read_mesh(source)
    base, step = read_mesh(base_dir / 'surface.tifxyz')
    cand, pitch = read_mesh(candidate or base_dir / 'surface.tifxyz')
    if base.shape != cand.shape or not np.isclose(pitch, step, rtol=1e-7, atol=0):
        raise ValueError('Expected identical output dimensions and spacing')
    with np.load(base_dir / 'correspondence.npz', allow_pickle=False) as data:
        keep = data['accepted']
        uv = data['destination_xy'].astype(float)
    if (keep.dtype != bool or keep.shape != cells(src[..., 0] >= 0).shape
            or uv.shape != src.shape[:2] + (2,) or not keep.any()
            or (keep & ~cells(src[..., 0] >= 0)).any()):
        raise ValueError('Source and accepted cells do not match')
    used = np.zeros(src.shape[:2], bool)
    for mask in quads(used):
        mask |= keep
    if not np.isfinite(uv[used]).all() or np.any(uv[used] < 0):
        raise ValueError('Invalid forward map')
    bv, cv = base[..., 0] >= 0, cand[..., 0] >= 0
    bm, cm = cells(bv), cells(cv)
    motion = norm(cand[bv & cv] - base[bv & cv])
    result = dict(source=source.name, spacing_voxels=step, units='level-zero voxels',
                  weights=WEIGHTS.tolist(), accepted_source_cells=int(keep.sum()),
                  source_triangles=int(2*keep.sum()), output_vertices=changes(bv, cv),
                  output_cells=changes(bm, cm), vertex_displacement=stats(motion),
                  moved_vertices=int((motion > 0).sum()),
                  orientation=inspect(base, cand, bm, cm, step))
    # Measure also at the original vertices, which need not be grid-aligned.
    b, c, ok, idx, u, v = locate(uv[used], bm, cm)
    anchors = [reconstruct([g[idx] for g in quads(grid)], u, v, 'main_ad')
               for grid in (base, cand)]
    result['source_vertices_main_ad'] = dict(
        support=changes(b, c), displacement=stats(norm(anchors[1]-anchors[0])),
        base_error=stats(norm(anchors[0]-src[used][ok])),
        candidate_error=stats(norm(anchors[1]-src[used][ok])))

    def triangles(array):
        a, b, c, d = [q[keep] for q in quads(array)]
        return np.vstack((a, a)), np.vstack((b, d)), np.vstack((d, c))

    points = triangles(src)
    mapped = triangles(uv)
    e, f = mapped[1]-mapped[0], mapped[2]-mapped[0]
    det = e[:, 0]*f[:, 1] - e[:, 1]*f[:, 0]
    if (det <= 0).any():
        raise ValueError('Nonpositive signed area in accepted UV triangles')
    result['min_source_uv_double_area'] = float(det.min())
    support = []
    errors = {mode: ([], []) for mode in MODES}
    for i, j, k in WEIGHTS:
        xyz = i*points[0]+j*points[1]+k*points[2]
        xy = i*mapped[0]+j*mapped[1]+k*mapped[2]
        b, c, ok, idx, u, v = locate(xy, bm, cm)
        support.append((b, c))
        truth = xyz[ok]
        for q, grid in enumerate((base, cand)):
            abcd = [g[idx] for g in quads(grid)]
            for mode in MODES:
                errors[mode][q].append(norm(reconstruct(abcd, u, v, mode)-truth))
    b, c = np.stack(support, axis=1)
    result['interior_probes'] = dict(total=int(b.size), **changes(b, c))
    result['fully_supported_source_triangles'] = changes(b.all(axis=0), c.all(axis=0))
    result['error_voxels'] = {}
    for mode, pairs in errors.items():
        x, y = [np.concatenate(z) for z in pairs]
        result['error_voxels'][mode] = dict(
            n=len(x), base=stats(x), candidate=stats(y),
            improved=int((y < x).sum()), worse=int((y > x).sum()),
            unchanged=int((y == x).sum()))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.source, args.base, args.candidate),
                     allow_nan=False, indent=2))
