"""Offline checks for the new comparison. No third-party project code is called."""
import csv
import hashlib
import json
import unittest
import numpy as np
from interiors import HOME, SHAPE, TICK, AT, interior, rg, sample, Surface, verified

class Checks(unittest.TestCase):
    def test_input_inventory(self):
        manifest=json.loads((HOME/'inputs.json').read_text('utf8'))
        self.assertEqual(len(manifest),45)
        self.assertNotIn("20250611171318",manifest)
        for k,entry in manifest.items():
            self.assertEqual(set(entry),{'x.tif','y.tif','z.tif','meta.json'})
            for name,meta in entry.items():
                self.assertIn(k+'-on-20250820143440-9.362um.tifxyz/',meta['url'])
                verified(HOME/'inputs'/k/name,meta)

    def test_release_source_unchanged(self):
        pins={'regrid.py':'b623e7b4b39f1c4c226aa8794019d88e53d7b84c8063f2e320383e6de01bcc85',
              'sample_uv.py':'20a7fdaf614ea906e509802047751a6ba4ee2c5b05e2fb2246b403b7f276582b'}
        for fn,pin in pins.items():
            raw=(HOME.parent/fn).read_bytes().replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(raw).hexdigest(),pin)

    def test_xyz(self):
        z,y,x=np.indices((8,9,10))
        vals=2*x+3*y+7*z
        rng=np.random.default_rng(48)
        probes=rng.uniform(.05,[8.95,7.95,6.95],(100,3))
        np.testing.assert_allclose(sample(vals,probes),probes@[2,3,7],rtol=0,atol=1e-11)

    def test_interior_points(self):
        uv=rg.grid((6,8))
        mask=np.ones((5,7),bool)
        a,delta=interior(uv,mask)
        self.assertEqual(len(a),70)
        np.testing.assert_allclose(delta[:35],np.tile([.45,.35],(35,1)),atol=1e-12)
        np.testing.assert_allclose(delta[35:],np.tile([.35,.45],(35,1)),atol=1e-12)

    def test_anisotropic_plane(self):
        uv=rg.grid((6,8))
        mask=np.ones((5,7),bool)
        p=np.dstack((uv*np.array([24.,16.]),np.ones((6,8))))
        mapping=p[:,:,:2]/TICK+1
        a,d=interior(p,mask)
        s,t=interior(mapping,mask)
        q=s+t*(AT/(TICK*rg.length(t)))[:,None]
        result=Surface(p,mapping,mask).at(q)
        np.testing.assert_allclose(rg.length(result-a),AT,atol=1e-10,rtol=0)
        fixed=a+d*(AT/(20.*np.hypot(.45,.35)))
        self.assertGreater(np.median(abs(rg.length(fixed-a)-AT)),.1)

    def test_report(self):
        raw=json.loads((HOME/'volumes.json').read_text('utf8'))
        with (HOME/'segment_results.csv').open('r',encoding='utf8') as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(set(row['segment'] for row in rows),set(json.loads((HOME/'inputs.json').read_text('utf8'))))
        self.assertEqual(len(rows),45)
        for entry in rows:
            key=entry['chunk_zyx'].replace('_','/')
            verified(HOME/'ct'/(entry['chunk_zyx']+'.bin'),raw[key])
            self.assertTrue(0<int(entry['probes'])<=int(entry['candidates']))
            self.assertTrue(0<float(entry['retained_area_pct'])<=100.00001)
            self.assertTrue(0<int(entry['kept'])<=int(entry['cells']))

if __name__=='__main__':unittest.main(verbosity=2)
