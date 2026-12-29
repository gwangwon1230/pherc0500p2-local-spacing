"""Independent center-layer CT check using a six-pixel TIFXYZ grid step."""
import argparse
import json
from pathlib import Path
import numpy as np
from regrid import read_mesh,corners
from compare_ct import interpolate,read_blocks,run,mesh_inputs


def det(a,b):
    return a[:,0]*b[:,1]-a[:,1]*b[:,0]


def centers(inputs,nodes,blocks):
    p,uv,keep,q,alt,pitch,_=inputs
    if pitch!=6:
        raise ValueError('pixel-center test assumes six level-zero voxels per grid unit')
    # Restrict to source quads intersecting at least one CT box. The test
    # uses public inputs only and has no role in choosing fitted positions.
    patches=np.stack([a[keep] for a in corners(p)],axis=1)
    lo,hi=patches.min(axis=1),patches.max(axis=1)
    use=np.zeros(len(lo),bool)
    for key in blocks:
        box=np.array([int(s) for s in key.split('_')][::-1])*128
        use|=((hi>=box)&(lo<box+127)).all(1)
    dest=np.stack([a[keep][use] for a in corners(uv)],axis=1)*pitch
    src=patches[use]
    lower=np.ceil(dest.min(1)-.5).astype(int)
    size=np.maximum(0,np.floor(dest.max(1)-.5).astype(int)+1-lower)
    counts=size.prod(1)
    if counts.sum()>4_000_000:
        raise ValueError('too many trial points for the selected CT subset')
    rows=np.repeat(np.arange(len(dest)),counts)
    local=np.arange(len(rows))-(np.cumsum(counts)-counts)[rows]
    pixels=lower[rows]+np.column_stack((local%size[rows,0],local//size[rows,0]))
    xy=pixels+.5
    a,b,c,d=dest.transpose(1,0,2)
    # Analytic half-plane test before solving for the inverse. The source
    # UV quads are convex in the two bundled examples.
    valid=np.ones(len(xy),bool)
    for first,last in [(a,b),(b,d),(d,c),(c,a)]:
        valid&=det((last-first)[rows],xy-first[rows])>=-1e-7
    rows,xy,pixels=rows[valid],xy[valid],pixels[valid]
    keys=pixels[:,0]+pixels[:,1]*int(q.shape[1]*pitch)
    _,inv,copies=np.unique(keys,return_inverse=True,return_counts=True)
    unique=copies[inv]==1
    rows,xy=rows[unique],xy[unique]
    A=a[rows]
    B=(b-a)[rows]
    C=(c-a)[rows]
    D=(a-b-c+d)[rows]
    u,v=np.full((2,len(rows)),.5)
    for _ in range(12):
        f=A+B*u[:,None]+C*v[:,None]+D*(u*v)[:,None]-xy
        if abs(f).max()<2e-8:
            break
        left=B+D*v[:,None]
        right=C+D*u[:,None]
        j=det(left,right)
        if np.any(j<=0):
            raise ValueError('folded UV mapping')
        u-=det(f,right)/j
        v-=det(left,f)/j
    if abs(f).max()>2e-7 or min(u.min(),v.min())< -1e-6 or max(u.max(),v.max())>1.000001:
        raise ValueError('bad inverse')
    a,b,c,d=src[rows].transpose(1,0,2)
    u,v=u[:,None],v[:,None]
    truth=(a*(1-u)+b*u)*(1-v)+(c*(1-u)+d*u)*v
    merged={'truth':truth}
    supported=np.ones(len(rows),bool)
    for label,grid in [('before',q),('after',alt),('bilinear_nodes',nodes)]:
        merged[label],ok=interpolate(grid,xy/pitch)
        supported&=ok
    return {k:v[supported] for k,v in merged.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('data','base','candidate','nodes','manifest','extra','report'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--group',choices=['first','second','third'],required=True)
    args=ap.parse_args()
    blocks=read_blocks(args.data,args.group,args.manifest,args.extra)
    rows={}
    for name in ['native','t2']:
        params=mesh_inputs(args.data/name,args.base/name,args.candidate/name)
        nodes,step=read_mesh(args.nodes/name/'surface.tifxyz')
        if step!=6 or nodes.shape!=params[3].shape:
            raise ValueError('mismatched node grid')
        report=run(centers(params,nodes,blocks),blocks)
        rows[name]=report
        print(name,report['n'],report['blocks'],report['improved'],
              {m:round(r['mean'],6) for m,r in report['absolute_errors'].items()})
    with args.report.open('x',encoding='utf8') as f:
        json.dump(rows,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
