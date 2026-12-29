"""Offline checks on the supplied real data and on small geometry edge cases."""
from pathlib import Path
import hashlib
import json
import unittest
import numpy as np
from regrid import (grid, complete, corners, cross2, length, read_mesh, solve,
                    step_from_mesh, raster, supported_vertices, unsupported_boxes)
from sample_uv import Surface
from check_ct import check, interp_grid, trilinear

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
RESULTS = ROOT/'results'


def plane(h=9,w=8):
    uv = grid((h,w))
    return np.dstack((uv*10,np.zeros((h,w))))


class EdgeCases(unittest.TestCase):
    def test_zero_origin_plane(self):
        p = plane()
        uv, keep = solve(p,step_from_mesh(p))
        self.assertTrue(keep.all())
        np.testing.assert_allclose(uv,grid(p.shape[:2]),atol=1e-9)
        q,src,_ = raster(p,uv,keep,2.)
        ok = q[...,0]>=0
        self.assertEqual(int(ok.sum()),17*15)
        np.testing.assert_allclose(q[ok,:2],src[ok]*10,atol=1e-5)
        self.assertTrue((q[ok]>=0).all())

    def test_disconnected_crack(self):
        p = plane()
        uv = grid(p.shape[:2])
        keep = complete(p)
        keep[:,3] = False
        q,src,_ = raster(p,uv,keep,1.)
        self.assertTrue(complete(q).any())
        self.assertFalse(unsupported_boxes(keep,*corners(src))[complete(q)].any())
        surf = Surface(p,uv,keep)
        xy = np.array([[2.5,2.5],[3.5,2.5],[4.5,2.5],[-1,0]])
        self.assertEqual(np.isnan(surf.at(xy)).all(1).tolist(),[False,True,False,True])

    def test_two_distinct_preimages(self):
        p = plane(4,7)
        uv = grid((4,7))
        uv[:,4:,0] -= 4
        keep = complete(p)
        keep[:,2:4] = False
        answer = Surface(p,uv,keep).at([[.5,1.25],[1.5,1.75]])
        self.assertTrue(np.isnan(answer).all())
        self.assertFalse(complete(raster(p,uv,keep,1.)[0]).any())

    def test_trilinear_axis_order(self):
        z,y,x = np.indices((4,5,6))
        sample = trilinear(100*z+10*y+x,np.array([[1.5,2.25,1.75]]))
        self.assertAlmostEqual(float(sample[0]),199.)

    def test_no_geometry(self):
        with self.assertRaises(ValueError):
            step_from_mesh(np.full((6,6,3),-1.))
        with self.assertRaises(ValueError):
            step_from_mesh(np.zeros((6,6,3)))


class RealPatch(unittest.TestCase):
    def test_input_integrity(self):
        manifest = json.loads((ROOT/'inputs.json').read_text(encoding='utf8'))
        self.assertEqual(len(manifest),30)
        for key, info in manifest.items():
            with self.subTest(key=key):
                path = DATA/key
                self.assertEqual(path.stat().st_size,info['size'])
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),info['sha256'])

    def test_export(self):
        for key in ['native','t2']:
            with self.subTest(key=key):
                out = RESULTS/key
                p,_ = read_mesh(DATA/key)
                q,step = read_mesh(out/'surface.tifxyz')
                self.assertAlmostEqual(step,6.)
                meta = json.loads((out/'surface.tifxyz/meta.json').read_text(encoding='utf8'))
                valid = q[...,0]>=0
                self.assertTrue(np.array_equal(valid,supported_vertices(complete(q))))
                np.testing.assert_allclose(meta['bbox'],[q[valid].min(0),q[valid].max(0)])
                with np.load(out/'correspondence.npz',allow_pickle=False) as m:
                    src,uv,keep = m['source_xy'],m['destination_xy'],m['accepted']
                self.assertTrue(np.array_equal(valid,src[...,0]>=0))
                self.assertTrue(np.array_equal(uv[...,0]>=0,supported_vertices(keep)))
                self.assertFalse((keep & ~complete(p)).any())
                faces = complete(q)
                a,b,c,d = corners(src)
                self.assertFalse(unsupported_boxes(keep,a,b,c,d)[faces].any())
                self.assertGreater(cross2(b-a,d-a)[faces].min(),0.)
                self.assertGreater(cross2(d-a,c-a)[faces].min(),0.)
                values,ok = interp_grid(p,src[valid].astype(float))
                self.assertTrue(ok.all())
                self.assertLess(length(values-q[valid]).max(),.002)
                metrics = json.loads((out/'metrics.json').read_text(encoding='utf8'))
                self.assertGreater(metrics['area_pct_of_all'],88)
                self.assertEqual(int(faces.sum()),metrics['output_cells'])
                for axis in ('diagonal','axis'):
                    e = metrics['absolute_'+axis+'_pitch_error_pct']
                    self.assertLess(e['local_uv_same_cells']['p90'],e['global_median_same_cells']['p90'])
                    self.assertLess(e['resampled_complete_output']['p90'],4.)

    def test_reserved_ct(self):
        for key in ['native','t2']:
            with self.subTest(key=key):
                out = RESULTS/key
                saved = json.loads((out/'ct_reserved.json').read_text(encoding='utf8'))
                result = check(DATA,out,key,reserved=True)
                self.assertEqual(len(result['tiles']),11)
                self.assertEqual(result['ct_probes'],saved['ct_probes'])
                errors = result['ct_absolute_gray_error_0_255']
                self.assertLess(errors['local_map']['mean'],errors['global_median']['mean'])
                for name in errors:
                    self.assertAlmostEqual(errors[name]['mean'],
                        saved['ct_absolute_gray_error_0_255'][name]['mean'],places=4)

    def test_triangle_interiors(self):
        """Recover points inside every accepted triangle, away from the CT edge probes."""
        for key in ['native','t2']:
            with self.subTest(key=key):
                p,_ = read_mesh(DATA/key)
                with np.load(RESULTS/key/'correspondence.npz',allow_pickle=False) as m:
                    uv,keep = m['destination_xy'].astype(float),m['accepted']
                def interior(x):
                    a,b,c,d = (v[keep] for v in corners(x))
                    return np.vstack([.21*a+.48*b+.31*d, .12*a+.36*d+.52*c])
                direct = Surface(p,uv,keep).at(interior(uv))
                valid = np.isfinite(direct).all(axis=1)
                self.assertGreater(valid.mean(),.999)
                self.assertLess(length(direct[valid]-interior(p)[valid]).max(),1e-6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
