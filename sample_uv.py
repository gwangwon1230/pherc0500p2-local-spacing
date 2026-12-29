"""Direct XYZ lookup on the fitted triangles without a second interpolation.

Query coordinates are floating point (column, row) on the output grid.
Multiply by the mesh scale to convert from level-zero image pixels to this grid.
"""
import numpy as np

from regrid import corners, cross2, length


class Surface:
    """A small uniform spatial index for one patch, in destination grid units."""

    def __init__(self, original, fitted_xy, accepted, bin_size=4.0):
        if original.shape[:2] != fitted_xy.shape[:2] or bin_size <= 0:
            raise ValueError('Check original grid, forward map and bin size')
        self.size = bin_size
        def triangles(arr):
            a,b,c,d = (v[accepted].astype(float) for v in corners(arr))
            return np.stack((np.vstack((a,a)),np.vstack((b,d)),np.vstack((d,c))),axis=1)
        self.xyz = triangles(original)
        self.uv = triangles(fitted_xy)
        if not len(self.uv) or not np.isfinite(self.uv).all():
            raise ValueError('Empty or invalid forward map')
        lo = np.floor(self.uv.min(axis=1)/self.size).astype(int)
        hi = np.floor(self.uv.max(axis=1)/self.size).astype(int)
        if np.any(lo<0) or np.any(hi-lo>32):
            raise ValueError('Unexpected triangle size or negative coordinate')
        self.width, self.height = hi.max(axis=0)+1
        span = hi-lo+1
        counts = span.prod(axis=1)
        tri = np.repeat(np.arange(len(lo)),counts)
        offset = np.arange(len(tri)) - (np.cumsum(counts)-counts)[tri]
        indices = lo[tri] + np.column_stack((offset%span[tri,0],offset//span[tri,0]))
        keys = indices[:,1]*self.width + indices[:,0]
        order = np.argsort(keys,kind='stable')
        self.ids = tri[order]
        self.keys = keys[order]

    def at(self, xy):
        """Map N x 2 queries to N x 3. Holes and conflicting hits return NaN."""
        xy = np.asarray(xy,dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError('Expected finite N x 2 coordinates')
        answer = np.full((len(xy),3), np.nan)
        for start in range(0,len(xy),8192):
            block = xy[start:start+8192]
            bins = np.floor(block/self.size)
            in_bounds = ((bins >= 0) & (bins < [self.width,self.height])).all(axis=1)
            ix = np.flatnonzero(in_bounds)
            keys = (bins[ix,1]*self.width+bins[ix,0]).astype(int)
            lo = np.searchsorted(self.keys,keys)
            counts = np.searchsorted(self.keys,keys,side='right') - lo
            if not counts.sum():
                continue
            slot = np.repeat(np.arange(len(ix)),counts)
            offsets = np.arange(len(slot))-(np.cumsum(counts)-counts)[slot]
            tri = self.ids[lo[slot]+offsets]
            row = ix[slot]
            a,b,c = self.uv[tri].transpose(1,0,2)
            det = cross2(b-a,c-a)
            if np.any(det<=0):
                raise ValueError('Inverted triangle in fitted coordinates')
            delta = block[row]-a
            u = cross2(delta,c-a)/det
            v = cross2(b-a,delta)/det
            w = np.column_stack((1-u-v,u,v))
            hit = (w>=-1e-9).all(axis=1)
            index = start+row[hit]
            weights = w[hit].clip(min=0)
            weights /= weights.sum(axis=1,keepdims=True)
            loc = (self.xyz[tri[hit]]*weights[:,:,None]).sum(axis=1)
            answer[index] = loc
            answer[index[length(answer[index]-loc)>1e-5]] = np.nan
        return answer
