"""Geometry in the centered 1600 px frame used by SpaceSift."""
from itertools import combinations
import numpy as np


def merge(lines, mask):
    result = []
    for seg in sorted(lines, key=lambda s: -np.linalg.norm(s[1]-s[0])):
        for i, ref in enumerate(result):
            d = ref[1]-ref[0]
            length = np.linalg.norm(d)
            u = d/length
            offset = seg-ref[0]
            if np.max(abs(offset @ [-u[1],u[0]])) > 4:
                continue
            lo,hi = sorted(offset @ u)
            if lo > length+75 or hi < -75:
                continue
            joined = ref[0]+np.outer([min(lo,0),max(hi,length)],u)
            xy = (joined/1600+.5)*len(mask)
            x,y = np.linspace(*xy, int(np.linalg.norm(xy[1]-xy[0])*2)+2).round().astype(int).T
            if min(x.min(),y.min())<0 or max(x.max(),y.max())>=len(mask) or not mask[y,x].all():
                continue
            result[i] = joined
            break
        else:
            result.append(seg)
    return np.asarray(result).reshape(-1,2,2)


def families(lines):
    d = lines[:,1]-lines[:,0]
    u = d/np.linalg.norm(d,axis=1)[:,None]
    aligned = abs(u@u.T) >= np.cos(np.deg2rad(6))
    remaining = set(range(len(lines)))
    groups = []
    while remaining:
        ids = sorted(remaining)
        seed = max(ids,key=lambda i: aligned[i,ids].sum())
        members = [i for i in ids if aligned[seed,i]]
        remaining.difference_update(members)
        if len(members)<3:
            continue
        # Estimate finite convergence only when the angular spread is measurable.
        normals = u[members][:,::-1]*[1,-1]
        centers = lines[members].mean(axis=1)
        rhs = (normals*centers).sum(axis=1)
        best = []
        for pair in combinations(range(len(members)),2):
            A = normals[list(pair)]
            if abs(np.linalg.det(A))<.04:
                continue
            p = np.linalg.solve(A,rhs[list(pair)])
            dist = np.linalg.norm(centers-p,axis=1)
            good = np.flatnonzero((dist>150)&(abs(normals@p-rhs)<.012*dist))
            if len(good)>len(best):
                best = good
        vp = None
        if len(best)>=max(4,.65*len(members)) and np.ptp(centers[best]@normals[0])>80:
            p,_,_,sv = np.linalg.lstsq(normals[best],rhs[best],rcond=None)
            dist = np.linalg.norm(centers[best]-p,axis=1)
            if sv[-1]>.015*sv[0] and dist.min()>150 and np.all(abs(normals[best]@p-rhs[best])<.018*dist):
                vp = p.tolist()
        groups.append(dict(ids=members,vp=vp,support=[members[k] for k in best] if vp else []))
    return groups


def extend(left,right,groups_a,groups_b,seeds):
    """Two anchors in the same family determine spacing along the normal."""
    extra = {}
    for a in groups_a:
        for b in groups_b:
            anchors = [(i,seeds[i]) for i in a['ids'] if seeds.get(i) in b['ids']]
            if len(anchors)<2:
                continue
            def positions(lines, first):
                dx,dy = lines[first,1]-lines[first,0]
                return lines.mean(1)@np.array([-dy,dx])/np.hypot(dx,dy)
            x = positions(left,anchors[0][0])
            y = positions(right,anchors[0][1])
            ia,ib = zip(*anchors)
            if min(np.ptp(x[list(ia)]),np.ptp(y[list(ib)]))<80:
                continue
            scale,bias = np.polyfit(x[list(ia)],y[list(ib)],1)
            if not .5<abs(scale)<2:
                continue
            err = abs(x[:,None]*scale+bias-y)
            if err[ia,ib].max()>8:
                continue
            for i in a['ids']:
                if i in seeds:
                    continue
                near = [j for j in b['ids'] if err[i,j]<12]
                if len(near)!=1 or near[0] in seeds.values():
                    continue
                j = near[0]
                if (err[a['ids'],j]<12).sum()!=1:
                    continue
                # Reject unrelated collinear fragments using both anchor centers.
                ca,cb = left.mean(1),right.mean(1)
                pred = cb[list(ib)]+abs(scale)*(ca[i]-ca[list(ia)])
                if np.max(np.linalg.norm(pred-cb[j],axis=1))<70:
                    extra[i] = j
    return {i:j for i,j in extra.items() if list(extra.values()).count(j)==1}
