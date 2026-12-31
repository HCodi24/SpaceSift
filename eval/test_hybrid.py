import json
import sys
import unittest
import numpy as np
from compare_matchers import ss, adjust, prepare, fuse_locations


def fixture():
    rng=np.random.default_rng(761)
    x=rng.uniform([-2,-1,5],[2,1,9],(100,3))
    truth={i:np.c_[np.eye(3),[i*.35,i%2*.15,0]] for i in range(5)}
    poses={i:p.copy() for i,p in truth.items()}
    for i in range(2,5):
        poses[i][:,3]+=rng.normal(0,.03,3)
    tracks={i:ss.project(x,p)[0]+rng.normal(0,.35,(100,2))/1600 for i,p in truth.items()}
    tracks[3][::4]=np.nan
    initial=x+rng.normal(0,.02,x.shape)
    def stats(pts):
        errors=[]
        offsets=[]
        for i,p in poses.items():
            errors.extend(np.linalg.norm(ss.project(pts,p)[0]-tracks[i],axis=1)*1600)
            offsets.append(np.linalg.norm(-p[:,:3].T@p[:,3]+truth[i][:,3]))
        return dict(median_px=float(np.nanmedian(errors)),mean_center_error=float(np.mean(offsets)),
                    mean_point_error=float(np.linalg.norm(pts-x,axis=1).mean()))
    initial=ss.refine_tracks(initial,poses,tracks)
    before=stats(initial)
    result=adjust(initial,poses,tracks)
    after=stats(result)
    np.testing.assert_allclose(poses[0],truth[0])
    np.testing.assert_allclose(np.linalg.norm(poses[1][:,3]),np.linalg.norm(truth[1][:,3]))
    return dict(seed=761,views=5,points=100,noise_px=.35,before=before,after=after)


class Tests(unittest.TestCase):
    def test_joint(self):
        data=fixture()
        for key in data["before"]:
            self.assertLess(data["after"][key],data["before"][key])

    def test_no_geometry_without_three_views(self):
        pts=np.ones((20,3))
        self.assertIs(adjust(pts,{},{}),pts)
        poses={i:np.c_[np.eye(3),[i*.35,0,0]] for i in range(3)}
        tracks={i:np.zeros((20,2)) for i in poses}
        tracks[2][:10]=np.nan
        self.assertIs(adjust(pts,poses,tracks),pts)

    def test_single_id(self):
        pts,ids=fuse_locations(np.array([[10.,10.]]),np.array([[11.,11.],[10.,9.],[20.,20.]]))
        np.testing.assert_array_equal(ids,[0,0,1])
        self.assertEqual(len(pts),2)

    def test_original_unchanged(self):
        a=np.full((80,80),120,np.uint8)
        a[40,40]=255
        a[:,:12]=245
        mask=np.full_like(a,255)
        mask[:,:12]=0
        copy=a.copy()
        cleaned=prepare(a,mask,255-mask)
        self.assertTrue(cleaned[40,40]<255 and cleaned[40,2]<150)
        np.testing.assert_array_equal(copy,a)


if __name__=="__main__":
    if "--metrics" in sys.argv:
        print(json.dumps(fixture(),indent=2))
    else:
        unittest.main()
