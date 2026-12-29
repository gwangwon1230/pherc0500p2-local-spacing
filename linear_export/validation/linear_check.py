"""Audit a fixed-resolution export against bilinear source-cell geometry.

Each accepted source cell receives the same 16 interior (u, v) points.
Both XYZ and destination coordinates use all four source corners. Evaluate
the same output cell in each export, only when all four vertices exist in
both. All supported probes have equal weight, without area weighting.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from interior import cells, changes, inspect, norm, quads, read_mesh, stats


# First 16 elements of the 2D Halton sequence (bases 2 and 3), excluding
# the origin. No point lies on either diagonal or on a cell boundary.
SAMPLES = (
    (1/2, 1/3), (1/4, 2/3), (3/4, 1/9), (1/8, 4/9),
    (5/8, 7/9), (3/8, 2/9), (7/8, 5/9), (1/16, 8/9),
    (9/16, 1/27), (5/16, 10/27), (13/16, 19/27), (3/16, 4/27),
    (11/16, 13/27), (7/16, 22/27), (15/16, 7/27), (1/32, 16/27),
)


def bilinear(corners, u, v):
    """Interpolate along each row, then down the column between results."""
    a, b, c, d = corners
    top = a + u*(b-a)
    bottom = c + u*(d-c)
    return top + v*(bottom-top)


def map_quality(corners):
    # det(J) of a 2D bilinear map is affine in (u, v), so checking its
    # four corner values suffices to locate the minimum on the cell.
    a, b, c, d = corners
    def det(x, y):
        return x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0]
    minimum = np.minimum.reduce([det(dx, dy) for dx in (b-a, d-c)
                                 for dy in (c-a, d-b)])
    return dict(min_jacobian=float(minimum.min()),
                nonpositive_cells=int((minimum <= 0).sum()))


def evaluate(source, base_dir, candidate=None):
    original, _ = read_mesh(source)
    base, step = read_mesh(base_dir / 'surface.tifxyz')
    new, pitch = read_mesh(candidate or base_dir / 'surface.tifxyz')
    if base.shape != new.shape or not np.isclose(pitch, step, rtol=1e-7, atol=0):
        raise ValueError('Expected identical dimensions and pitch for both exports')
    with np.load(base_dir / 'correspondence.npz', allow_pickle=False) as data:
        keep = data['accepted']
        uv = data['destination_xy'].astype(float)
    complete = cells(original[..., 0] >= 0)
    if (keep.dtype != bool or keep.shape != complete.shape or not keep.any()
            or (keep & ~complete).any() or uv.shape != original.shape[:2] + (2,)):
        raise ValueError('Source does not match the accepted-cell map')
    xyz4 = [arr[keep] for arr in quads(original)]
    uv4 = [arr[keep] for arr in quads(uv)]
    if any(not np.isfinite(arr).all() or (arr < 0).any() for arr in uv4):
        raise ValueError('Invalid accepted UV coordinates')
    bv, nv = base[..., 0] >= 0, new[..., 0] >= 0
    bc, nc = cells(bv), cells(nv)
    h, w = bc.shape
    report = dict(source=source.name, units='level-zero voxels', spacing_voxels=step,
                  source_samples_uv=SAMPLES, accepted_source_cells=int(keep.sum()),
                  source_uv=map_quality(uv4), output_vertices=changes(bv, nv),
                  output_cells=changes(bc, nc), orientation=inspect(base, new, bc, nc, step))
    support = np.empty((2, len(SAMPLES), int(keep.sum())), bool)
    errors = [[], []]
    for k, (u, v) in enumerate(SAMPLES):
        truth = bilinear(xyz4, u, v)
        dest = bilinear(uv4, u, v)
        x, y = np.floor(dest).astype(np.int64).T
        inside = (0 <= x) & (x < w) & (0 <= y) & (y < h)
        ix = y.clip(0, h-1), x.clip(0, w-1)
        support[0, k] = inside & bc[ix]
        support[1, k] = inside & nc[ix]
        valid = support[0, k] & support[1, k]
        col, row = x[valid], y[valid]
        du = (dest[valid, 0] - col)[:, None]
        dv = (dest[valid, 1] - row)[:, None]
        for values, grid in zip(errors, (base, new)):
            corners = [arr[row, col] for arr in quads(grid)]
            values.append(norm(bilinear(corners, du, dv)-truth[valid]))
    first, second = support
    report['interior_probes'] = dict(total=int(first.size), **changes(first, second))
    report['fully_supported_source_cells'] = changes(first.all(0), second.all(0))
    x, y = map(np.concatenate, errors)
    report['error_voxels'] = dict(
        n=len(x), base=stats(x), candidate=stats(y), improved=int((y < x).sum()),
        worse=int((y > x).sum()), unchanged=int((y == x).sum()))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.source, args.base, args.candidate),
                     allow_nan=False, indent=2))
