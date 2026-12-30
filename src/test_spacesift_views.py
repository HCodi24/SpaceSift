"""Synthetic camera and fallback checks."""
import unittest
import numpy as np
from itertools import permutations
from spacesift_views import solve, project, report, foreground, read_frames, detail_regions, occlusion_preview, aligned_view
import io
import struct
import cv2 as cv
from spacesift_views import landmarks, landmark_pairs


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

    def test_structural_points_ignore_tape_and_find_neighboring_notches(self):
        mask=np.zeros((400,400),np.uint8)
        mask[40:360,40:360]=255
        for x in [100,210]:
            mask[40:94,x:x+40]=0
            cv.circle(mask,(x+20,94),20,0,-1)
        tape=np.zeros_like(mask)
        tape[:,290:310]=255
        mask[tape>0]=0
        rgb=np.zeros((400,400,3),np.uint8)
        rgb[mask>0]=[30,80,205]
        rgb[tape>0]=255
        cv.circle(rgb,(160,220),15,(245,245,245),2)
        xy,kinds,_=landmarks(rgb,mask,tape)
        pixels=xy/4+200
        for x in [120,230]:
            self.assertTrue(any(np.linalg.norm(p-[x,114])<15 for p in pixels[kinds=="concavity"]))
        self.assertTrue(any(np.linalg.norm(p-[160,220])<5 for p in pixels[kinds=="circle"]))
        self.assertFalse(np.any(abs(pixels[:,0]-300)<14))

    def test_landmark_matches_do_not_mix_types(self):
        d=np.eye(4,dtype=np.float32)
        kinds=np.array(["circle","circle","corner","corner"])
        self.assertEqual(landmark_pairs((None,kinds,d),(None,kinds,d)),dict(enumerate(range(4))))
        self.assertFalse(landmark_pairs((None,kinds,d),(None,kinds[::-1],d)))

    def test_crop_is_not_a_camera_baseline(self):
        checks=[]
        images={i:self.points[0]*(1+.04*i)+i*25 for i in range(5)}
        self.assertIsNone(solve(images,self.matches,diagnostics=checks))
        self.assertEqual(len(checks),10)
        self.assertTrue(all(c["reason"]=="dominant_homography" for c in checks))

    def test_duplicate_orientations_do_not_inflate_matches(self):
        checks=[]
        images={i:np.repeat(p[:10],10,axis=0) for i,p in self.points.items()}
        self.assertIsNone(solve(images,self.matches,diagnostics=checks))
        self.assertTrue(all(c["distinct"]==10 for c in checks))

    def test_missing_images(self):
        data=report(["missing"]*5)
        self.assertEqual(len(data["rejected"]),5)
        self.assertNotIn("samples",data)

    def test_color_pipe_and_fallback(self):
        rgb=np.full((240,320,3),180,np.uint8)
        self.assertIsNone(foreground(rgb)[0])
        rgb[30:210,50:270]=[170,20,45]
        stream=io.BytesIO(struct.pack("<II",320,240)+rgb.tobytes())
        frame,=read_frames(stream)
        np.testing.assert_array_equal(frame,rgb)
        mask,strip=foreground(frame)
        self.assertTrue(mask[100,160] and not mask[20,20])
        self.assertFalse(strip.any())

    def test_marked_strip_and_interior_detail(self):
        rgb=np.full((500,500,3),160,np.uint8)
        rgb[50:450,60:440]=[20,160,40]
        rgb[:,220:240]=230
        rgb[::5,220:235]=0
        rgb[150:180:4,120:150:4]=255
        rgb[300:310,300:308]=245
        rgb[300:310,330:338]=0
        mask,strip=foreground(rgb)
        self.assertTrue(strip[250,230] and not mask[250,230])
        self.assertTrue(np.all(strip[60:440,220:240]))
        self.assertTrue(np.all(mask[60:440,[216,243]]))
        self.assertTrue(mask[165,135])
        self.assertTrue(mask[305,304])
        self.assertFalse(mask[305,334])
        boxes=detail_regions(cv.cvtColor(rgb,cv.COLOR_RGB2GRAY),mask)
        self.assertTrue(any(l<.27<r and t<.33<b for l,t,r,b in boxes))

    def test_tapered_door_on_light_floor(self):
        rgb=np.full((500,500,3),180,np.uint8)
        rgb[60:370,50:450]=[20,55,175]
        cv.fillConvexPoly(rgb,np.array([[55,369],[445,369],[412,430],[87,430]]),(250,245,225))
        rgb[428:439,170:330]=[110,120,170]
        mask,_=foreground(rgb)
        self.assertTrue(mask[408,250] and mask[433,230])
        self.assertFalse(mask[420,57] or mask[420,442])

    def test_rib_preview_is_separate(self):
        rgb=np.full((120,120,3),[20,60,180],np.uint8)
        rgb[50:60]=[30,100,230]
        rgb[:,48:64]=240
        original=rgb.copy()
        ruler=np.zeros((120,120),np.uint8)
        ruler[:,48:64]=255
        mask=255-ruler
        mask[:30,64:]=0
        preview,state,_=occlusion_preview(rgb,mask,ruler)
        np.testing.assert_array_equal(rgb,original)
        self.assertTrue((state[55,48:64]==2).all())
        self.assertTrue((state[10,48:64]==0).all())
        self.assertTrue((mask[:,48:64]==0).all())
        np.testing.assert_array_equal(preview[55,54],rgb[55,44])

    def test_transfer_requires_distributed_matches(self):
        pts=np.mgrid[-400:401:200,-400:401:200].reshape(2,-1).T
        links={i:i for i in range(len(pts))}
        self.assertIsNone(aligned_view(pts,pts,{},(800,800),(800,800)))
        self.assertIsNone(aligned_view(pts/50,pts/50,links,(800,800),(800,800)))
        self.assertIsNotNone(aligned_view(pts,pts+20,links,(800,800),(800,800)))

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
