"""Rebuild both exports and check the published comparison. Offline by default."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EVAL=HERE/'eval'
sys.path[:0]=[str(ROOT),str(HERE/'validation'),str(EVAL)]
import numpy as np
from regrid import read_mesh
from fit_grid import export
import linear_check
import lock_third

PIN='03665ca3254b4b1457df4070dbecee1ab3acb391a3c8942bb6a1a5103300d87f'


def digest(f):
    data=f.read_bytes()
    # The original experiment ran on Windows. Git stores these JSON files
    # with LF. Recover only the pinned newline convention, without parsing
    # or changing any other bytes. All other inputs use their exact bytes.
    if f==ROOT/'inputs.json' or (f.name=='meta.json' and f.parent.name=='surface.tifxyz'):
        data=data.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    return sha256(data).hexdigest()


def verify_inputs(fetch):
    assert_hash=HERE/'frozen.json'
    if digest(assert_hash)!=PIN:
        raise ValueError('Frozen experiment manifest changed')
    fixed=json.loads(assert_hash.read_text(encoding='utf8'))['sha256']
    for name,h in fixed.items():
        if not name.startswith('nodes/') and digest(HERE/name)!=h:
            raise ValueError('Changed experiment file '+name)
    for name,info in json.loads((ROOT/'inputs.json').read_text(encoding='utf8')).items():
        src=ROOT/'data'/name
        if not src.resolve().is_relative_to(ROOT/'data') or digest(src)!=info['sha256']:
            raise ValueError('Original release inputs do not match')
    # Use the original, byte-pinned selection program with this repository layout.
    lock_third.PUBLIC=ROOT
    lock_third.DATA=ROOT/'data'
    lock_third.digest=digest
    plan=lock_third.locked_plan()['blocks']
    index=json.loads((EVAL/'inputs.json').read_text(encoding='utf8'))
    if len(index)!=11 or set(index)!={item['key'] for item in plan}:
        raise ValueError('Wrong number or selection of CT blocks')
    for item in plan:
        key=item['key']
        f=EVAL/key
        rec=index[key]
        if (not re.fullmatch(r'ct/\d+_\d+_\d+\.bin',key) or f.resolve()!=f or
                rec['url']!=lock_third.url(item['zyx']) or rec['size']!=128**3):
            raise ValueError('Invalid CT destination or input')
        if not f.exists() and fetch:
            with urlopen(rec['url'],timeout=90) as stream:
                if stream.geturl()!=rec['url']:
                    raise ValueError('Unexpected redirect')
                b=stream.read(rec['size']+1)
            if len(b)!=rec['size'] or sha256(b).hexdigest()!=rec['sha256']:
                raise ValueError('Changed CT data')
            f.parent.mkdir(exist_ok=True)
            with f.open('xb') as out:
                out.write(b)
        if not f.exists() or digest(f)!=rec['sha256']:
            raise ValueError('Missing or corrupt third-set inputs. Use --fetch-third for missing files.')
    print('Verified input files, selection and frozen experiment.',flush=True)


def verify_values(actual,expected):
    if isinstance(expected,dict):
        if set(actual)!=set(expected):
            raise ValueError('Mismatched report fields')
        for k in expected:
            verify_values(actual[k],expected[k])
    elif isinstance(expected,(tuple,list)):
        for value,ref in zip(actual,expected,strict=True):
            verify_values(value,ref)
    elif isinstance(expected,float):
        if not np.isclose(actual,expected,atol=1e-7,rtol=1e-6):
            raise ValueError(f'Numeric discrepancy: {actual} vs {expected}')
    elif actual!=expected:
        raise ValueError(f'Report mismatch: {actual} vs {expected}')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fetch-third',action='store_true',help='Download only the 11 missing third-set blocks')
    ap.add_argument('--run',default='replay',help='New folder name inside linear_export/local')
    ap.add_argument('--inputs-only',action='store_true')
    args=ap.parse_args()
    verify_inputs(args.fetch_third)
    if args.inputs_only:
        return
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}',args.run):
        ap.error('Choose a simple unused run name')
    fresh=HERE/'local'/args.run
    if fresh.resolve()!=fresh:
        raise ValueError('Unexpected output directory')
    fresh.mkdir(parents=True,exist_ok=False)
    for n in ('native','t2'):
        src=ROOT/'data'/n
        base=ROOT/'results'/n
        for method in ('nodes','matched'):
            print('Rebuilding',n,method,flush=True)
            dest=fresh/method/n
            export(src,base,dest,method=method)
            if method=='nodes':
                for item in (dest/'surface.tifxyz').iterdir():
                    if digest(item)!=read(HERE/'frozen.json')['sha256'][item.relative_to(fresh).as_posix()]:
                        raise ValueError('Node-only baseline differs from pinned run')
                continue
            truth=HERE/method/n
            before,st=read_mesh(truth/'surface.tifxyz')
            after,st2=read_mesh(dest/'surface.tifxyz')
            if st!=st2 or not np.array_equal(before,after):
                raise ValueError('Regenerated coordinates differ from the stored ones')
            values=linear_check.evaluate(src,base,dest/'surface.tifxyz')
            verify_values(values,read(truth/'quality.json'))
            verify_values(read(dest/'fit.json'),read(truth/'fit.json'))
            print(n,'Float32 vertices and independent probe statistics match.',flush=True)
    env=os.environ.copy()
    env['PYTHONPATH']=str(ROOT)
    flags=['--data',ROOT/'data','--base',ROOT/'results','--candidate',fresh/'matched',
           '--nodes',fresh/'nodes','--manifest',ROOT/'inputs.json','--extra',EVAL]
    def measure(script,name,rest):
        path=fresh/name
        subprocess.run([sys.executable,'-B',HERE/script,*flags,*rest,'--report',path],check=True,cwd=HERE,env=env)
        verify_values(read(path),read(HERE/'matched'/name))
    for label,name in [('first','pilot-pixels.json'),('second','pilot-pixels2.json'),('third','third-pixels.json')]:
        measure('pixel_centres.py',name,['--group',label])
    measure('compare_ct.py','complete.json',['--groups','first','second','third'])
    print('All three block sets and both grids reproduced.',flush=True)


if __name__=='__main__':
    main()
