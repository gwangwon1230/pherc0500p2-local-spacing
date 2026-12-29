"""Fit a fixed-pitch TIFXYZ export to a source surface between its output vertices.

The input correspondence is a geometric map. Neither the fit nor the safety
checks use CT intensity, ink labels, or validation coordinates.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import cv2
from regrid import read_mesh, length, corners, complete


def weights(u,v,mode):
    if mode=='ad':
        return np.stack((1-np.maximum(u,v),np.maximum(u-v,0),
                          np.maximum(v-u,0),np.minimum(u,v)),axis=-1)
    if mode=='bc':
        return np.stack((np.maximum(1-u-v,0),np.minimum(u,1-v),
                         np.minimum(v,1-u),np.maximum(u+v-1,0)),axis=-1)
    if mode=='bilinear':
        return np.stack(((1-u)*(1-v),u*(1-v),v*(1-u),u*v),axis=-1)
    raise ValueError('unknown interpolation')


def basis(k, edge, source):
    # Stratify by the input surface. Interior midpoints represent area, and
    # samples along the four sides preserve the location of mesh creases.
    a=(np.arange(k)+.5)/k
    u,v=np.meshgrid(a,a)
    uv=np.column_stack((u.ravel(), v.ravel()))
    samples=np.vstack((uv,np.stack([a,a*0],axis=1),np.stack([a,a*0+1],axis=1),
                       np.stack([a*0,a],axis=1),np.stack([a*0+1,a],axis=1)))
    strength=np.r_[np.full(k*k,(1-edge)/(k*k)),np.full(4*k,edge/(4*k))]
    return weights(*samples.T,source),strength


def inverse_nodes(p,uv,accepted,q,xy):
    """Map each old grid site through the same UV quad with bilinear shape functions."""
    active=q[...,0]>=0
    y,x=np.where(active)
    init=xy[active].astype(float)
    i,j=np.floor(init).astype(int).T
    j=j.clip(0,p.shape[0]-2)
    i=i.clip(0,p.shape[1]-2)
    ok=accepted[j,i]
    for dj,di in [(0,-1),(-1,0),(-1,-1)]:
        jj,ii=np.maximum(j+dj,0),np.maximum(i+di,0)
        use=(~ok)&accepted[jj,ii]
        i[use],j[use]=ii[use],jj[use]
        ok|=use
    if not ok.all():
        raise ValueError('mismatched correspondence or unsupported output vertex')
    a,b,c,d=[arr[j,i] for arr in corners(uv)]
    r=b-a
    s=c-a
    twist=a-b-c+d
    target=np.column_stack((x,y))-a
    def det(u,v):
        return u[:,0]*v[:,1]-u[:,1]*v[:,0]
    if any((det(dx,dy)<=0).any() for dx in (b-a,d-c) for dy in (c-a,d-b)):
        raise ValueError('folded UV quad')
    u,v=(init-np.column_stack((i,j))).T.copy()
    def residual():
        return target-u[:,None]*r-v[:,None]*s-(u*v)[:,None]*twist
    for _ in range(9):
        dr=residual()
        if abs(dr).max()<1.e-9:
            break
        dx,dy=r+v[:,None]*twist,s+u[:,None]*twist
        area=det(dx,dy)
        if (area<=0).any():
            raise ValueError('inverse iteration reached an invalid map')
        u+=det(dr,dy)/area
        v+=det(dx,dr)/area
    if abs(residual()).max()>1.e-7 or min(u.min(),v.min())<-.0001 or max(u.max(),v.max())>1.0001:
        raise ValueError('UV inverse failed')
    w=weights(u.clip(0,1),v.clip(0,1),'bilinear')
    baseline=q.copy()
    baseline[active]=np.einsum('ij,ijk->ik',w,np.stack([arr[j,i] for arr in corners(p)],axis=1))
    return baseline


def fit(p,uv,accepted,base,pitch,mode='bilinear',source='bilinear',edge=.08,reg=.04,anchor=None):
    if not 0<=edge<1 or not 0<reg<=1 or not np.isfinite(pitch) or pitch<=0:
        raise ValueError('invalid fit parameters')
    if (p.shape[:2]!=uv.shape[:2] or accepted.shape!=complete(p).shape or
        (accepted&~complete(p)).any() or not accepted.any()):
        raise ValueError('inconsistent input mesh and map')
    h,w=base.shape[:2]
    support=complete(base)
    original=base.reshape(-1,3)
    n=len(original)
    cells=np.stack([a[accepted] for a in corners(p)],axis=1)
    dest=np.stack([a[accepted] for a in corners(uv)],axis=1)
    if not np.isfinite(dest).all() or dest.min()<0:
        raise ValueError('nonfinite or unsupported mapped corner')
    k=int(np.clip(np.ceil(np.median(length(dest[:,1]-dest[:,0]))*2),5,12))
    coords,importance=basis(k,edge,source)
    offsets=np.array([0,1,w,w+1])
    # A rectangular cell couples only its own four corners. Store each
    # unordered pair of neighbors just once, as four bands plus the diagonal.
    bands={off:np.zeros(n) for off in (0,1,w-1,w,w+1)}
    rhs=np.zeros((n,3))
    total=0
    def accum(index,mass):
        return np.bincount(index,weights=mass,minlength=n)
    for start in range(0,len(dest),4096):
        sl=slice(start,start+4096)
        xy=(coords@dest[sl]).reshape(-1,2)
        refs=(coords@cells[sl]).reshape(-1,3)
        x,y=np.floor(xy).astype(int).T
        ok=(x>=0)&(x<w-1)&(y>=0)&(y<h-1)
        ok &= support[y.clip(0,h-2),x.clip(0,w-2)]
        if not ok.any():
            continue
        x,y=x[ok],y[ok]
        alpha=weights(xy[ok,0]-x,xy[ok,1]-y,mode)
        idx=(y*w+x)[:,None]+offsets
        mass=importance[np.flatnonzero(ok)%len(importance)]
        error=refs[ok]-np.einsum('ij,ijk->ik',alpha,original[idx])
        if not np.isfinite(error).all() or length(error).max()>pitch*1.5:
            raise ValueError('unexpected mismatch between source and export')
        for j in range(4):
            f=alpha[:,j]*mass
            for t in range(3):
                rhs[:,t]+=accum(idx[:,j],f*error[:,t])
            for i in range(j,4):
                bands[offsets[i]-offsets[j]]+=accum(idx[:,j],f*alpha[:,i])
        total+=len(idx)
    if total==0:
        raise ValueError('no supported samples')
    diag=bands.pop(0)
    scale=float(np.median(diag[diag>0]))
    diag+=reg*scale
    if anchor is not None:
        rhs+=reg*scale*(anchor.reshape(-1,3)-original)
    degree=diag.copy()
    for off,b in bands.items():
        degree[:-off]+=b[:-off]
        degree[off:]+=b[:-off]
    def product(x):
        r=diag[:,None]*x
        for off,b in bands.items():
            r[:-off]+=b[:-off,None]*x[off:]
            r[off:]+=b[:-off,None]*x[:-off]
        return r
    # The row sum majorizes the mass matrix. Each projected step therefore
    # reduces the regularized quadratic while bounding vertex movement.
    delta=np.zeros_like(original)
    bound=min(.65,.105*pitch)
    margin=2*np.finfo(np.float32).eps*abs(original).max()
    if bound<=margin:
        raise ValueError('float32 resolution is too low for the correction')
    for _ in range(18):
        grad=rhs-product(delta)
        delta+=grad/degree[:,None]
        delta*=np.minimum(1.,(bound-margin)/length(delta).clip(min=1e-10))[:,None]
    result=(original+delta).reshape(base.shape)
    result=guard(base,result,pitch)
    return result,dict(samples=int(total),subdivisions=k,output_interpolation=mode,
                       input_interpolation=source,edge_weight=edge,regularization=reg,
                       move_cap_voxels=bound)


def guard(base,result,pitch):
    if base.shape!=result.shape or not np.isfinite(result).all():
        raise ValueError('invalid geometry')
    active=(base>=0).all(axis=-1)
    result=result.astype(np.float32).astype(float)
    result[~active]=base[~active]
    support=complete(base)
    for _ in range(8):
        drop=active & (result<0).any(axis=-1)
        for j in (0,1):
            a,b=(np.s_[:-1],np.s_[1:]) if j==0 else (np.s_[:,:-1],np.s_[:,1:])
            d0=length(base[a]-base[b]); d1=length(result[a]-result[b])
            bad=active[a]&active[b]&((d1<.85*d0)|(d1>1.15*d0)|(d1>1.7*pitch))
            drop[a]|=bad
            drop[b]|=bad
        def normals(q):
            a,b,c,d=corners(q)
            for i,j,k in ((a,b,d),(a,d,c),(a,b,c),(b,d,c)):
                yield np.cross(j-i,k-i)
        old=list(normals(base))
        new=list(normals(result))
        flagged=np.zeros_like(support)
        for x,y in zip(old,new):
            flagged|=support&(((x*y).sum(-1)<.94*length(x)*length(y))|(length(y)<1e-8*pitch**2))
        def newly_folded(k,l,side,other):
            def alarm(n):
                return (n[k][side]*n[l][other]).sum(-1)<=0
            return support[side]&support[other]&alarm(new)&~alarm(old)
        for k,l in [(0,1),(2,3)]:
            flagged|=newly_folded(k,l,np.s_[:],np.s_[:])
            seam=newly_folded(l,k,np.s_[:-1],np.s_[1:])
            flagged[:-1]|=seam
            flagged[1:]|=seam
            r,s=(k,l) if k==0 else (l,k)
            seam=newly_folded(r,s,np.s_[:,:-1],np.s_[:,1:])
            flagged[:,:-1]|=seam
            flagged[:,1:]|=seam
        for sub in corners(drop):
            sub|=flagged
        if not drop.any():
            assert np.array_equal(complete(result),support)
            return result
        if not np.any(result[drop]!=base[drop]):
            raise ValueError('unusable baseline edges')
        result[drop]=base[drop]
    raise ValueError('geometry safety pass failed to converge')


def export(source_folder,base,out,method='matched',**kwargs):
    p,_=read_mesh(source_folder)
    old,step=read_mesh(base/'surface.tifxyz')
    with np.load(base/'correspondence.npz',allow_pickle=False) as f:
        uv,ok=f['destination_xy'].astype(float),f['accepted']
        anchor=inverse_nodes(p,uv,ok,old,f['source_xy']) if method in ['nodes','anchor','matched'] else None
        if method=='nodes':
            q=guard(old,anchor,step)
            info={}
        elif method=='matched':
            sampled=guard(old,anchor,step)
            trial,info=fit(p,uv,ok,sampled,step,**kwargs)
            q=guard(old,trial,step)
            info['cap_reference']='bilinear node grid before final guard'
            info['max_from_nodes']=float(length(q-sampled).max())
        else:
            q,info=fit(p,uv,ok,old,step,anchor=anchor,**kwargs)
        info['method']=method
    valid=(q>=0).all(-1)
    dist=length(q[valid]-old[valid])
    info.update(vertices=len(dist),changed=int((dist>0).sum()),
                shift_mean=float(dist.mean()),shift_max=float(dist.max()))
    new=out/'surface.tifxyz'
    meta=json.loads((base/'surface.tifxyz/meta.json').read_text('utf8'))
    meta['bbox']=[q[valid].min(0).tolist(),q[valid].max(0).tolist()]
    meta['uuid']=out.name
    out.mkdir(parents=True,exist_ok=False)
    new.mkdir()
    for j,name in enumerate('xyz'):
        fn=new/(name+'.tif')
        if not cv2.imwrite(str(fn),q[...,j].astype(np.float32),[cv2.IMWRITE_TIFF_COMPRESSION,1]):
            raise IOError('failed to write TIFF')
    (new/'meta.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    (out/'fit.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    restored,st=read_mesh(new)
    if st!=step or not np.array_equal(restored,q):
        raise IOError('written mesh differs from calculated grid')
    return info


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for term in ['source','base','output']:
        ap.add_argument(term,type=Path)
    ap.add_argument('--method',choices=['fit','anchor','nodes','matched'],default='matched')
    ap.add_argument('--mode',choices=['ad','bc','bilinear'],default='bilinear')
    ap.add_argument('--source-mode',choices=['ad','bc','bilinear'],default='bilinear')
    ap.add_argument('--edge',type=float,default=.08)
    ap.add_argument('--reg',type=float,default=.04)
    args=ap.parse_args()
    print(export(args.source,args.base,args.output,mode=args.mode,source=args.source_mode,
                 edge=args.edge,reg=args.reg,method=args.method))
