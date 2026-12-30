"""Synthetic camera and fallback checks."""
import unittest
import numpy as np
from itertools import permutations
from spacesift_views import solve, project, report


class CameraTests(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(7).uniform([-2,-1,5], [2,1,9], (100,3))
        self.points = {i: project(x, np.c_[np.eye(3), [i*.35, i%2*.15, 0]])[0]*1600 for i in range(5)}
        self.matches = {pair: dict(enumerate(range(100))) for pair in permutations(range(5),2)}

    def test_five_cameras(self):
        result = solve(self.points, self.matches)
        self.assertIsNotNone(result)
        _, cloud, poses, seen, error = result
        self.assertEqual(len(poses),5)
        self.assertGreater(len(cloud),90)
        self.assertTrue((seen.sum(0)>=3).all())
        self.assertLess(error,.01)

    def test_duplicate_views(self):
        self.assertIsNone(solve(dict.fromkeys(range(5),self.points[0]),self.matches))

    def test_missing_images(self):
        data=report(["missing"]*5)
        self.assertEqual(len(data["rejected"]),5)
        self.assertNotIn("samples",data)

    def test_textured_views(self):
        # Markers at different depths, rendered at a pinhole focal length of 1600.
        rng = np.random.default_rng(18)
        frames = [np.zeros((900,1600),np.uint8) for _ in range(5)]
        for y in range(90,850,130):
            for x in range(220,1450,150):
                tile = rng.integers(0,256,(45,45),dtype=np.uint8)
                depth = rng.uniform(4,10)
                for i, frame in enumerate(frames):
                    left = x-round(i*160/depth)
                    frame[y:y+45,left:left+45] = tile
        result = report(frames)
        self.assertEqual(result["status"],"sparse")
        self.assertEqual(len(result["world_to_camera"]),5)
        self.assertEqual(result["units"],"relative")
        self.assertEqual(len(result["occupancy"]),3)
        self.assertLessEqual(result["median_px"],2)
        self.assertLessEqual(len(result["samples"]),64)


if __name__=="__main__":
    unittest.main()
