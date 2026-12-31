import unittest
import cv2 as cv
import numpy as np
from compare_lines import corner, detect, match, projected_matches


class LineTest(unittest.TestCase):
    def setUp(self):
        self.lines = np.array([[[0.,0],[100,0]],[[0,0],[0,100]]])
        self.shift = np.array([30.,20.])

    def test_crossing_and_parallel(self):
        np.testing.assert_allclose(corner(*self.lines),[0,0])
        self.assertIsNone(corner(self.lines[0],self.lines[0]+self.shift))
        self.assertIsNone(corner(self.lines[0],self.lines[1]+200))

    def test_repeated_edges(self):
        p = np.array([[20,0],[90,0],[0,20],[0,90]])
        pairs = np.stack([p,p+self.shift],axis=1)
        self.assertEqual(match(self.lines,self.lines+self.shift,pairs),{0:0,1:1})
        self.assertEqual(match(self.lines,self.lines[[0,0,1]]+self.shift,pairs),{1:2})

    def test_projection(self):
        p = np.mgrid[0:100:25,0:100:25].reshape(2,-1).T.astype(float)
        pairs = np.stack([p,p+self.shift],axis=1)
        self.assertEqual(projected_matches(self.lines,self.lines+self.shift,pairs),{0:0,1:1})
        self.assertEqual(projected_matches(self.lines,self.lines+self.shift,pairs[:5]),{})

    def test_mask(self):
        image = np.zeros((200,200,3),np.uint8)
        cv.line(image,(10,100),(190,100),(255,255,255),3)
        mask = np.ones((200,200),np.uint8)
        self.assertGreater(len(detect(image,mask)),0)
        mask[:,90:110] = 0
        self.assertEqual(len(detect(image,mask)),0)
