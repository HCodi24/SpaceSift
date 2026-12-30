"""Optional CPU worker. Input paths are resolved by MutiS, never by the model."""
import json
import sys
from itertools import combinations
import struct

import cv2 as cv
import numpy as np

cv.setNumThreads(2)
cv.setRNGSeed(23)


def features(path):
    gray = path if isinstance(path, np.ndarray) else cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("decode")
    h, w = gray.shape
    ratio = 1600 / max(h, w)
    gray = cv.resize(gray, None, fx=ratio, fy=ratio)
    h, w = gray.shape
    keys, desc = cv.SIFT_create(nfeatures=2400).detectAndCompute(gray, None)
    if desc is None or len(keys) < 20:
        raise ValueError("few_features")
    # Approximate focal length. Never interpret the baseline as a metric length.
    xy = np.array([k.pt for k in keys]) - [w / 2, h / 2]
    return xy, desc


def pairs(a, b):
    def nearest(left, right):
        return {m.queryIdx: m.trainIdx for m, n in cv.BFMatcher().knnMatch(left, right, k=2)
                if m.distance < .72 * n.distance}
    ab, ba = nearest(a, b), nearest(b, a)
    return {i: j for i, j in ab.items() if ba.get(j) == i}


def project(x, pose):
    q = x @ pose[:, :3].T + pose[:, 3]
    return q[:, :2] / np.maximum(q[:, 2:], 1e-9), q[:, 2]


def solve(points, matches, focal=1600.):
    coords = {i: xy / focal for i, xy in points.items()}
    origin = np.eye(3, 4)
    best = None
    for (a, b), links in matches.items():
        if a >= b or len(links) < 20:
            continue
        ia, ib = np.array(list(links.items())).T
        u, v = coords[a][ia], coords[b][ib]
        try:
            e, mask = cv.findEssentialMat(u, v, np.eye(3), cv.RANSAC, .999, 1.5 / focal)
            if e is None or e.shape != (3, 3):
                continue
            _, r, t, mask = cv.recoverPose(e, u, v, np.eye(3), mask=mask)
        except cv.error:
            continue
        second = np.column_stack((r, t))
        xh = cv.triangulatePoints(origin, second, u.T, v.T).T
        x = xh[:, :3] / np.where(abs(xh[:, 3:]) > 1e-10, xh[:, 3:], np.nan)
        parallax = np.linalg.norm(u - project(np.c_[v, np.ones(len(v))], np.c_[r.T, np.zeros(3)])[0], axis=1)
        good = (mask.ravel() > 0) & (parallax > .015) & np.isfinite(x).all(axis=1)
        if good.sum() < 18:
            continue
        x, ia, ib = x[good], ia[good], ib[good]
        poses = {a: origin, b: second}
        tracks = {a: coords[a][ia], b: coords[b][ib]}
        for c in coords.keys() - poses.keys():
            ac, bc = matches[a, c], matches[b, c]
            # Require a consistent cycle through all three images.
            ids = [k for k, (i, j) in enumerate(zip(ia, ib)) if i in ac and ac[i] == bc.get(j)]
            if len(ids) < 12:
                continue
            uv = coords[c][[ac[ia[k]] for k in ids]]
            ok, rot, trans, inliers = cv.solvePnPRansac(x[ids], uv, np.eye(3), None,
                iterationsCount=200, reprojectionError=3 / focal, flags=cv.SOLVEPNP_EPNP)
            if not ok or len(inliers) < 12:
                continue
            pose = np.column_stack((cv.Rodrigues(rot)[0], trans))
            center = -pose[:, :3].T @ trans.ravel()
            if any(np.linalg.norm(center + p[:, :3].T @ p[:, 3]) < .03 for p in poses.values()):
                continue
            poses[c] = pose
            tracks[c] = np.full_like(u[good], np.nan)
            tracks[c][ids] = uv
        if len(poses) < 3:
            continue
        errors = []
        for i, pose in poses.items():
            uv, depth = project(x, pose)
            errors.append(np.where(depth > 0, np.linalg.norm(uv - tracks[i], axis=1)*focal, np.inf))
        err = np.array(errors)
        seen = err <= 4
        valid = seen.sum(axis=0) >= 3
        if valid.sum() < 12 or np.ptp(tracks[a][valid], axis=0).min() < .08:
            continue
        median = float(np.median(err[seen & valid]))
        score = (len(poses), int(valid.sum()), -median)
        if median <= 2 and (best is None or score > best[0]):
            best = score, x[valid], poses, seen[:, valid], median
    return best


def reconstruct(paths):
    points, desc, rejected = {}, {}, {}
    for i, path in enumerate(paths):
        try:
            points[i], desc[i] = features(path)
        except (OSError, ValueError, cv.error):
            rejected[i] = "unreadable_or_few_features"
    links = {}
    for a, b in combinations(desc, 2):
        links[a, b] = pairs(desc[a], desc[b])
        links[b, a] = {v: k for k, v in links[a, b].items()}
    result = solve(points, links)
    used = result[2] if result else {}
    for i in points.keys() - used.keys():
        rejected[i] = "no_reliable_baseline_or_tracks"
    return result, rejected


def report(paths, full=False):
    result, rejected = reconstruct(paths)
    data = dict(received=len(paths), rejected=rejected, status="insufficient")
    if result is None:
        return data
    _, x, poses, seen, median = result
    indices = np.linspace(0, len(x)-1, len(x) if full else min(64, len(x)), dtype=int)
    # Orthographic occupancy in the first camera frame, never object dimensions.
    projections = {}
    for axes, label in [([0,1],"xy"),([0,2],"xz"),([1,2],"yz")]:
        counts, _, _ = np.histogram2d(*x[:,axes].T, bins=10)
        projections[label] = ["".join("#" if n else "." for n in row) for row in counts.T]
    data["occupancy"] = projections
    data.update(status="sparse", units="relative", focal_assumed_px=1600,
                median_px=round(median, 3), point_count=len(x),
                world_to_camera={k: v.round(5).tolist() for k, v in poses.items()},
                samples=[[*x[i].round(5), [k for k, yes in zip(poses, seen[:, i]) if yes]]
                         for i in indices])
    return data


def read_frames(stream):
    while header := stream.read(8):
        w, h = struct.unpack("<II", header)
        yield np.frombuffer(stream.read(w*h), np.uint8).reshape(h,w)


if __name__ == "__main__":
    paths = list(read_frames(sys.stdin.buffer)) if "--frames" in sys.argv else json.load(sys.stdin)
    if not 3 <= len(paths) <= 5:
        raise ValueError("Expected three to five references")
    print(json.dumps(report(paths, "--full" in sys.argv), allow_nan=False))

