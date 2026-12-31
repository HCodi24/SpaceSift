import unittest
import numpy as np
from line_structure import merge, families, extend


class StructureTest(unittest.TestCase):
    def test_gap_and_mask(self):
        lines = np.array([[[-150.,0],[-20,0]],[[20,1],[140,1]],[[20,10],[140,10]]])
        mask = np.ones((800,800),np.uint8)
        self.assertEqual(len(merge(lines,mask)),2)
        mask[:,395:405] = 0
        self.assertEqual(len(merge(lines,mask)),3)

    def test_vanishing_point_and_outlier(self):
        vp = np.array([4000.,0])
        start = np.array([[0.,y] for y in range(-200,201,100)])
        lines = np.stack([start,start+.1*(vp-start)],axis=1)
        lines[-1,1,1] += 40
        g = families(lines)[0]
        np.testing.assert_allclose(g['vp'],vp,atol=1e-6)
        self.assertEqual(len(g['support']),4)

    def test_repeated_ribs(self):
        lines = np.array([[[0.,y],[200,y]] for y in (0,100,200,300)])
        groups = families(lines)
        self.assertIsNone(groups[0]['vp'])
        self.assertEqual(extend(lines,lines+25,groups,groups,{0:0,2:2}),{1:1,3:3})
        self.assertFalse(extend(lines,lines,groups,groups,{0:0}))
        repeated = lines[[0,1,1,2,3]]
        self.assertEqual(extend(lines,repeated,groups,families(repeated),{0:0,2:3}),{3:4})
