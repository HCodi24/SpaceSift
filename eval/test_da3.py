import unittest
import numpy as np
from compare_da3 import errors


class ProjectionTest(unittest.TestCase):
    def test_translation_and_scale(self):
        depth = np.full((2,100,100),2.)
        K = np.array([[[100.,0,50],[0,100,50],[0,0,1]]]*2)
        E = np.array([np.eye(4)[:3]]*2)
        E[1,0,3] = -.2
        pairs = np.array([[[0,0],[-160,0]],[[0,0],[-157,0]]])
        np.testing.assert_allclose(errors(depth,K,E,0,1,pairs),[0,3])
        np.testing.assert_allclose(errors(depth,K,E,1,0,pairs[:,::-1]),[0,3])
        E[1,2,3] = -3
        self.assertTrue(np.isinf(errors(depth,K,E,0,1,pairs)).all())
