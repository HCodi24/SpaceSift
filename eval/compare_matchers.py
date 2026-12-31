"""Isolated CPU benchmark. Run each mode in a fresh process with the same photos.
ONNX weights: fabio-sim/LightGlue-ONNX release v0.1.0 (separate networks).
No downloads or production configuration changes.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from dataclasses import dataclass
from unittest.mock import patch

import cv2 as cv
import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import spacesift_views as ss
from bundle import adjust


class Learned:
    def __init__(self, models, edge):
        self.edge = edge
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        def load(name):
            return ort.InferenceSession(str(models / name), opts, providers=["CPUExecutionProvider"])
        self.extractor = load("superpoint_1024.onnx")
        self.matcher = load("superpoint_lightglue.onnx")
        self.version = ort.__version__

    def extract(self, rgb, audit, layers, *, segmentation=None, clean=False):
        mask, ruler = ss.foreground(rgb) if segmentation is None else segmentation
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        if clean and mask is not None:
            gray = prepare(gray, mask, ruler)
        h, w = gray.shape
        if mask is not None:
            if segmentation is None:
                layers.append((rgb, mask, ruler))
                audit["detail_boxes"] = ss.detail_regions(gray, mask)
        # Pad at right/bottom to the encoder stride. Keep camera coordinates
        # relative to the unpadded image, and discard all padded keypoints.
        if self.edge and max(h,w)>self.edge:
            ratio=self.edge/max(h,w)
            gray=cv.resize(gray,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv.INTER_AREA)
        rh,rw=gray.shape
        im = np.pad(gray, ((0, -rh % 8), (0, -rw % 8)), mode="edge")
        xy, _, desc = self.extractor.run(None, {"image": im[None,None].astype(np.float32)/255})
        xy, desc = xy[0], desc[0]
        valid = ((xy >= 0) & (xy < [rw,rh])).all(1)
        xy, desc = xy[valid], desc[valid]
        xy = (xy+.5)*[w/rw,h/rh]-.5
        if mask is not None:
            radius = max(1, round(3*max(h,w)/1600))
            keep = cv.erode(mask, np.ones((2*radius+1,)*2,np.uint8))
            u,v=np.rint(xy).astype(int).T
            inside = keep[v,u] > 0
            xy, desc = xy[inside], desc[inside]
        audit.update(masked=mask is not None, keys=len(xy), strip=bool(ruler is not None and ruler.any()))
        if len(xy)<20:
            raise ValueError("few_features")
        pts = (xy-[w/2,h/2])*(1600/max(w,h))
        # A single array preserves the worker's descriptor indexing contract.
        return pts, np.column_stack((pts/800,desc)).astype(np.float32)

    def match(self, a, b):
        if a.shape[1] == 128:  # existing structural landmark descriptors
            return original_pairs(a,b)
        inputs = {}
        for i,features in enumerate((a,b)):
            inputs[f"kpts{i}"] = features[None,:,:2].copy()
            inputs[f"desc{i}"] = features[None,:,2:].copy()
        ab,ba,_,_ = self.matcher.run(None,inputs)
        return {i:int(j) for i,j in enumerate(ab[0]) if 0<=j<len(b) and ba[0,j]==i}


def prepare(gray, mask, ruler):
    """Attenuate distractors only in the detector input. Preserve raw evidence."""
    usable=(mask>0)&(ruler==0)
    if not usable.any():
        return gray.copy()
    mid=float(np.median(gray[usable]))
    # Suppress fine clutter outside the object and taper the transition.
    smooth=cv.GaussianBlur(gray,(0,0),5)
    background=.25*smooth+.75*mid
    background[ruler>0]=mid
    alpha=cv.GaussianBlur(usable.astype(np.float32),(0,0),2)
    # Compress localized bright highlights without darkening a flat white panel.
    highlight=np.maximum(gray.astype(np.float32)-smooth-25,0)
    adjusted=gray-.6*highlight*(gray>180)
    return np.rint(alpha*adjusted+(1-alpha)*background).clip(0,255).astype(np.uint8)


@dataclass
class Combined:
    learned: np.ndarray
    sift: np.ndarray
    index: np.ndarray
    count: int

    def __len__(self):
        return self.count


def fuse_locations(primary, secondary, radius=3.):
    """One spatial ID for co-located detections in the 1600px camera frame."""
    positions=list(primary)
    lookup=[]
    for x in secondary:
        distances=np.sum((primary-x)**2,axis=1)
        if len(primary) and distances.min()<=radius**2:
            lookup.append(int(distances.argmin()))
        else:
            lookup.append(len(positions))
            positions.append(x)
    return np.asarray(positions),np.asarray(lookup,dtype=int)


class Hybrid(Learned):
    clean=False

    def extract(self,rgb,audit,layers):
        xy,sift=original_features(rgb,audit,layers)
        segmentation=layers[0][1:] if layers else (None,None)
        pts,learned=super().extract(rgb,{},layers,segmentation=segmentation,clean=self.clean)
        merged,index=fuse_locations(pts,xy)
        audit.update(sift_keys=len(xy),superpoint_keys=len(pts),keys=len(merged))
        return merged,Combined(learned,sift,index,len(merged))

    def match(self,a,b):
        if not isinstance(a,Combined):
            return original_pairs(a,b)
        links=super().match(a.learned,b.learned)
        used=set(links.values())
        for i,j in original_pairs(a.sift,b.sift).items():
            u,v=int(a.index[i]),int(b.index[j])
            if u not in links and v not in used:
                links[u]=v
                used.add(v)
        return links


original_features = ss.features
original_pairs = ss.pairs
original_solve = ss.solve


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["sift","lightglue","lightglue_marks","hybrid","hybrid_clean"])
    parser.add_argument("photos",nargs=5,type=Path)
    parser.add_argument("--models",type=Path)
    parser.add_argument("--edge",type=int,default=0,help="Optional SuperPoint input long-edge limit")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.mode!="sift" and args.models is None:
        parser.error("--models is required for LightGlue")
    frames=[cv.cvtColor(cv.imdecode(np.fromfile(p,np.uint8),1),cv.COLOR_BGR2RGB) for p in args.photos]
    captured={}
    def capture(points,links,**kwargs):
        captured.update(points=points,links=links)
        return original_solve(points,links,**kwargs)
    start=time.perf_counter()
    engine=Hybrid if args.mode.startswith("hybrid") else Learned
    net=engine(args.models,args.edge) if args.mode!="sift" else None
    if isinstance(net,Hybrid):
        net.clean=args.mode=="hybrid_clean"
    loaded=time.perf_counter()
    overrides={"solve":capture}
    adjustments=[]
    triangulate=ss.refine_tracks
    def refine(x,poses,tracks):
        initial=triangulate(x,poses,tracks)
        result=adjust(initial,poses,tracks)
        adjustments.append(dict(views=len(poses),points=len(x),
                                changed=not np.array_equal(initial,result)))
        return result
    if isinstance(net,Hybrid):
        overrides["refine_tracks"]=refine
    if net:
        overrides.update(features=net.extract,pairs=net.match)
    if args.mode=="lightglue":
        overrides["landmarks"]=lambda *_:(np.empty((0,2)),np.empty(0,dtype=str),None)
    with patch.multiple(ss,**overrides):
        data=ss.report(frames)
    elapsed=time.perf_counter()-start
    data["bundle_attempts"]=adjustments
    mem=psutil.Process().memory_info()
    data.update(mode=args.mode,edge=args.edge,seconds=round(elapsed,3),load_seconds=round(loaded-start,3),
                peak_working_set_mib=round(mem.peak_wset/2**20,1) if hasattr(mem,"peak_wset") else None,
                opencv=cv.__version__,onnxruntime=net.version if net else None)
    args.out.mkdir(parents=True,exist_ok=True)
    points,links=captured["points"],captured["links"]
    for item in data["pair_checks"]:
        a,b=item["views"]
        pairs=links[a,b]
        item["cycles_by_third_view"]={c:sum(i in links[a,c] and links[a,c][i]==links[b,c].get(j)
            for i,j in pairs.items()) for c in points if c not in (a,b)}
        if not pairs:
            continue
        i,j=np.array(list(pairs.items())).T
        coords=np.stack((points[a][i],points[b][j]),axis=1)
        np.save(args.out/f"{args.mode}-{a+1}-{b+1}.npy",coords)
    (args.out/f"{args.mode}.json").write_text(json.dumps(data,indent=2,allow_nan=False))
    print(args.mode,data["status"],data["seconds"],data["peak_working_set_mib"],
          [v["keys"] for v in data["foreground"].values()],
          [p["matches"] for p in data["pair_checks"]])


if __name__=="__main__":
    main()
