"""Compare equal-support TIFXYZ exports on trilinearly sampled CT gray values."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from regrid import read_mesh,corners,complete,length
from check_ct import trilinear,pick_chunks


def interpolate(q,xy):
    h,w=q.shape[:2]
    x,y=np.floor(xy).astype(int).T
    ok=(x>=0)&(y>=0)&(xy[:,0]<=w-1)&(xy[:,1]<=h-1)
    x=x.clip(0,w-2)
    y=y.clip(0,h-2)
    u,v=(xy-np.column_stack([x,y])).T[:,:,None]
    a,b,c,d=[z[y,x] for z in corners(q)]
    return ((a+(b-a)*u)*(1-v)+(c+(d-c)*u)*v),ok&complete(q)[y,x]


def mesh_inputs(data,root,other):
    p,_=read_mesh(data)
    q,pitch=read_mesh(root/'surface.tifxyz')
    alt,st=read_mesh(other/'surface.tifxyz')
    if q.shape!=alt.shape or pitch!=st or not np.array_equal(q[...,0]<0,alt[...,0]<0):
        raise ValueError('mismatched geometry')
    with np.load(root/'correspondence.npz',allow_pickle=False) as f:
        keep=f['accepted']
        uv=f['destination_xy'].astype(float)
    stats=json.loads((root/'metrics.json').read_text(encoding='utf8'))
    return p,uv,keep,q,alt,pitch,stats['median_step']


def compare_targets(X,Y,q,alt,extra=None,nodes=None):
    old,ok=interpolate(q,Y)
    new,test=interpolate(alt,Y)
    assert np.array_equal(ok,test)
    entries={'truth':X,'before':old,'after':new,**(extra or {})}
    if nodes is not None:
        refnode,node_ok=interpolate(nodes,Y)
        assert np.array_equal(ok,node_ok)
        entries['bilinear_nodes']=refnode
    return {k:v[ok] for k,v in entries.items()}


def edges(p,uv,keep,q,alt,pitch,median,nodes=None):
    # Four-voxel displacement evaluated against the source edge chord.
    hm=np.pad(keep,((0,1),(0,0)))|np.pad(keep,((1,0),(0,0)))
    vm=np.pad(keep,((0,0),(0,1)))|np.pad(keep,((0,0),(1,0)))
    def ends(z):
        return (np.vstack([z[:-1][vm],z[:,:-1][hm]]),
                np.vstack([z[1:][vm],z[:,1:][hm]]))
    a,b=ends(p)
    c,d=ends(uv)
    extent=length(d-c)*pitch
    chord=length(b-a)
    ok=(extent>=4)&(chord>=4)
    t=(4/extent)[:,None]
    delta=b-a
    xyz=a+delta*(4/chord)[:,None]
    xy=c+(d-c)*t
    extra={'global':(a+delta*(4/median))[ok],'direct':(a+delta*t)[ok]}
    return compare_targets(xyz[ok],xy[ok],q,alt,extra,nodes)


def interiors(p,uv,keep,q,alt,pitch,median,nodes=None):
    # A fixed set of off-lattice fractions, used for neither fitting nor tuning.
    def get(z):
        a,b,c,d=[v[keep] for v in corners(z)]
        return np.vstack([(a*(1-u)+b*u)*(1-v)+(c*(1-u)+d*u)*v
                          for u,v in [(0.14,.27),(.53,.12),(.87,.41),(.68,.73),(.21,.86),(.46,.57)]])
    return compare_targets(get(p),get(uv),q,alt,nodes=nodes)


def read_blocks(data,group,manifest,extra):
    known=json.loads(manifest.read_text('utf8'))
    if group=='third':
        known=json.loads((extra/'inputs.json').read_text('utf8'))
        if len(known)!=11 or hashlib.sha256((extra/'inputs.json').read_bytes()).hexdigest()!='f41fd8416532755bf7fb1526813577c122e5454b4e371ce68879dfc71211e294':
            raise ValueError('unrecognized third evaluation set')
        names=sorted(known)
        data=extra
    else:
        names=['ct/'+'_'.join(map(str,k))+'.bin' for k in pick_chunks(data,group=='second')]
    result={}
    for name in names:
        key=Path(name).stem
        buf=(data/name).read_bytes()
        if len(buf)!=128**3 or hashlib.sha256(buf).hexdigest()!=known[name]['sha256']:
            raise ValueError('CT input failed verification')
        result[key]=np.frombuffer(buf,dtype='u1').reshape(128,128,128)
    return result


def stats(v):
    return {k:float(x) for k,x in zip(['mean','median','p90','p99'],[v.mean(),*np.percentile(v,[50,90,99])])}


def run(entries,blocks):
    rows=[]
    all_errors=[]
    for key,volume in blocks.items():
        start=np.array([int(s) for s in key.split('_')][::-1])*128
        # Keep exactly the same sample indices for all competing methods.
        valid=np.logical_and.reduce([((p>=start)&(p<start+127)).all(1) for p in entries.values()])
        val={k:trilinear(volume,p[valid]-start) for k,p in entries.items()}
        err={k:np.abs(v-val['truth']) for k,v in val.items() if k!='truth'}
        row=dict(zyx=key,n=int(valid.sum()))
        if valid.any():
            all_errors.append(err)
            row['mae']={k:float(v.mean()) for k,v in err.items()}
        rows.append(row)
    if not all_errors:
        raise ValueError('no matched samples')
    mae={k:stats(np.concatenate([e[k] for e in all_errors])) for k in all_errors[0]}
    with_data=[row['mae'] for row in rows if row['n']]
    return dict(n=sum(r['n'] for r in rows),blocks=len(with_data),
                improved=sum(m['after']<m['before'] for m in with_data),
                absolute_errors=mae,by_block=rows)


def main():
    ap=argparse.ArgumentParser()
    for name in ('data','base','candidate','manifest','extra','report'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--nodes',type=Path)
    ap.add_argument('--groups',nargs='+',choices=['first','second','third'],required=True)
    args=ap.parse_args()
    blocks={group:read_blocks(args.data,group,args.manifest,args.extra) for group in args.groups}
    result={}
    for name in ['native','t2']:
        inputs=mesh_inputs(args.data/name,args.base/name,args.candidate/name)
        nodes=None
        if args.nodes:
            nodes,step=read_mesh(args.nodes/name/'surface.tifxyz')
            assert step==inputs[5] and nodes.shape==inputs[3].shape
        result[name]={}
        for mode in [edges,interiors]:
            v=mode(*inputs,nodes=nodes)
            entry={}
            result[name][mode.__name__]=entry
            entry['geometry']={k:stats(length(a-v['truth'])) for k,a in v.items() if k!='truth'}
            for group,b in blocks.items():
                r=run(v,b)
                entry[group]=r
                print(name,mode.__name__,group,r['n'],str(r['improved'])+'/'+str(r['blocks']),
                      {k:round(a['mean'],5) for k,a in r['absolute_errors'].items()},flush=True)
    with args.report.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
