"""Optional CPU worker. Input paths are resolved by MutiS, never by the model."""
import json
import sys
from itertools import combinations
import struct

import cv2 as cv
import numpy as np

cv.setNumThreads(2)
cv.setRNGSeed(23)


def strip_edges(rgb, segment, size):
    """Fit the two long brightness transitions independently, allowing taper."""
    delta = segment[1]-segment[0]
    tangent = delta/np.linalg.norm(delta)
    normal = np.array([-tangent[1],tangent[0]])
    radius = max(6,round(.055*size))
    t = np.linspace(-1,1,160)
    xy = np.linspace(*segment,len(t))[:,None,:]+np.arange(-radius,radius+1)[:,None]*normal
    gray = cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    band = cv.remap(gray,xy.astype(np.float32),None,cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE).astype(float)
    # Average along the tape so short tick marks do not define its borders.
    grad = np.clip(band[:,2:]-band[:,:-2],-70,70)
    drift = max(1,round(.012*size))
    cols = np.arange(-radius+1+drift,radius-drift)
    scores = []
    for slope in range(-drift,drift+1):
        idx = cols+radius-1+np.rint(t*slope).astype(int)[:,None]
        scores.append(np.take_along_axis(grad,idx,axis=1).mean(0))
    scores = np.asarray(scores)
    width = cols[None,:]-cols[:,None]
    valid = (width>=.015*size)&(width<=.062*size)&(abs(cols[:,None]+cols)<=.046*size)
    quality = scores.max(0)[:,None]-scores.min(0)
    i,j = np.unravel_index(np.where(valid,quality,-np.inf).argmax(),quality.shape)
    left,right = scores[:,i].argmax()-drift,scores[:,j].argmin()-drift
    if (not valid[i,j] or min(scores[:,i].max(),-scores[:,j].min())<5
            or width[i,j]-abs(right-left)<.01*size):
        return None
    ends = np.array([-1,1])[:,None]
    base = segment+ends*tangent*round(.008*size)
    a = base+(cols[i]-1+ends*left)*normal
    b = base+(cols[j]+1+ends*right)*normal
    return np.rint(np.vstack((a,b[::-1]))).astype(np.int32)


def strip_mask(rgb, body):
    """Long marked strip crossing the subject. Keep original pixels for scale reading."""
    h,w = body.shape
    size = max(h,w)
    edges = cv.Canny(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), 35, 90)
    lines = cv.HoughLinesP(edges,1,np.pi/720,max(30,size//11),
                           minLineLength=.32*size,maxLineGap=.04*size)
    excluded = np.zeros_like(body)
    if lines is None:
        return excluded
    best, segment = 0, None
    for x,y,r,b in lines[:120,0]:
        length = np.hypot(r-x,b-y)
        normal = np.array([y-b,r-x])/length
        xy = np.linspace([x,y],[r,b],120)
        for shift in [-.014,0,.014]:
            mid = xy + normal*size*shift
            sample = mid[:,None,:]+np.linspace(-.05,.05,41)[None,:,None]*size*normal
            u,v = np.rint(sample).astype(int).T
            u,v = u.clip(0,w-1),v.clip(0,h-1)
            inside = body[v,u]>0
            flank = np.minimum(inside[:7].mean(0),inside[-7:].mean(0))
            marks = (edges[v[14:27],u[14:27]]>0).mean(0)
            contrast = flank-inside[15:26].mean(0)
            score = length/size*np.mean((np.maximum(contrast,0)+flank*.6)*marks)
            if score>best and marks.mean()>.11:
                best,segment = score,np.rint(mid[[0,-1]]).astype(int)
    if best>.018:
        polygon = strip_edges(rgb,segment,size)
        if polygon is not None:
            cv.fillConvexPoly(excluded,polygon,255)
        else:
            cv.line(excluded,tuple(segment[0]),tuple(segment[1]),255,max(3,round(size*.03)))
    return excluded


def foreground(rgb):
    """Conservative mask for a centrally framed subject with a dominant hue."""
    h,w = rgb.shape[:2]
    if rgb.ndim!=3 or min(h,w)<40:
        return None,None
    hue,sat,val = cv.split(cv.cvtColor(rgb,cv.COLOR_RGB2HSV))
    center = np.zeros((h,w),bool)
    center[h//4:3*h//4,w//4:3*w//4] = True
    votes = hue[center & (sat>115) & (val>32)]
    if len(votes)<.06*w*h:
        return None,None
    hist = np.bincount(votes,minlength=180)
    peak = sum(np.roll(hist,k) for k in range(-5,6)).argmax()
    gap = abs(hue.astype(int)-peak)
    body = ((np.minimum(gap,180-gap)<17)&(sat>98)&(val>22)).astype(np.uint8)*255
    if body[center].mean()<115 or body.mean()>225:
        return None,None
    kernel = np.ones((5,5),np.uint8)
    body=cv.morphologyEx(body,cv.MORPH_CLOSE,kernel)
    n,labels,stats,_=cv.connectedComponentsWithStats(body)
    central=set(np.unique(labels[center]))
    keep=[i for i in range(1,n) if stats[i,4]>.012*w*h and i in central]
    if not keep:
        return None,None
    body=np.isin(labels,keep).astype(np.uint8)*255
    ruler=strip_mask(rgb,body)
    # Retain contrasting inserts bounded by the subject, without filling notches.
    # A bright removable panel can extend past the colored shell. Separate it
    # from a similarly bright floor with the actual boundaries of the panel.
    rim=cv.dilate(body,np.ones((25,25),np.uint8))
    edges=cv.dilate(cv.Canny(rgb,25,65),kernel)
    light=((sat<85)&(val>155)&(ruler==0)&(edges==0)).astype(np.uint8)
    light=cv.morphologyEx(light,cv.MORPH_OPEN,kernel)
    n,labels,stats,_=cv.connectedComponentsWithStats(light)
    bx,by,bw,bh=cv.boundingRect(body)
    for i in np.flatnonzero((stats[:,4]>.005*w*h)&(stats[:,4]<.18*w*h)):
        if i:
            region=labels==i
            if rim[region].mean()>12 and not (region[0].any() or region[-1].any() or region[:,0].any() or region[:,-1].any()):
                panel=np.zeros_like(body)
                cv.drawContours(panel,cv.findContours(region.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,255,-1)
                x,y,pw,ph,_=stats[i]
                # Include holes and hardware in a long end panel. Clip to the
                # shell width and stop at the measured panel's vertical extent.
                if pw>2*ph and pw>.5*bw and (y>=by+.8*bh or y+ph<=by+.2*bh):
                    # Trace the actual side edges, including hardware. The
                    # bright floor may have the same color as the panel.
                    boundary=cv.Canny(rgb,40,100)[y:y+ph,bx:bx+bw]>0
                    boundary |= body[y:y+ph,bx:bx+bw]>0
                    limits=[]
                    for side in (boundary,boundary[:,::-1]):
                        pos=side.argmax(1)
                        good=side.any(1)&(pos<.18*bw)
                        good[:3]=False
                        good[-3:]=False
                        if good.sum()<ph/3:
                            break
                        line=np.interp(np.arange(ph),np.flatnonzero(good),pos[good])
                        limits.append(cv.medianBlur(line.astype(np.float32),5).astype(int).ravel())
                    if len(limits)==2:
                        for row,(left,right) in enumerate(zip(*limits),y):
                            panel[row,bx+left:bx+bw-right]=255
                        # Keep low-saturation shell tabs immediately beside the door.
                        margin=max(3,ph//5)
                        band=np.s_[max(0,y-margin):y+ph+margin,bx:bx+bw]
                        tab=(np.minimum(gap[band],180-gap[band])<12)&(sat[band]>48)
                        panel[band] |= cv.morphologyEx(tab.astype(np.uint8)*255,cv.MORPH_OPEN,kernel)
                body |= cv.dilate(panel,kernel)
    body=cv.morphologyEx(body,cv.MORPH_CLOSE,kernel)
    # Keep small specular highlights enclosed by the shell. Never bridge the tape.
    _,holes,stats,_=cv.connectedComponentsWithStats(255-body)
    x,y,ww,hh,area=stats.T
    bright=np.bincount(holes.ravel(),weights=val.ravel())
    enclosed=(x>0)&(y>0)&(x+ww<w)&(y+hh<h)
    restore=enclosed & (area<.0005*w*h) & (bright>area*155)
    body[restore[holes]]=255
    body[ruler>0]=0
    return body,ruler


def detail_regions(gray, mask):
    # Rank local changes in multiple directions. Long straight seams alone
    # are weak evidence. These are inspection windows, not part labels.
    h,w=gray.shape
    radius=max(4,round(.04*max(h,w)))
    local=cv.createCLAHE(2.0,(8,8)).apply(gray)
    corners=cv.cornerMinEigenVal(local,3)
    score=cv.boxFilter(corners,-1,(radius,radius))
    interior=cv.distanceTransform(mask,cv.DIST_L2,3)
    score[interior<radius*.65]=0
    boxes=[]
    for _ in range(8):
        _,peak,_,(x,y)=cv.minMaxLoc(score)
        if peak<.0001:
            break
        boxes.append([round(v,4) for v in (max(0,x-radius)/w,max(0,y-radius)/h,
                                           min(w,x+radius)/w,min(h,y+radius)/h)])
        cv.circle(score,(x,y),2*radius,0,-1)
    return boxes


def occlusion_preview(rgb, mask, ruler):
    """Separate preview states: 0 unknown, 1 original, 2 inferred, 3 transferred."""
    state = (mask>0).astype(np.uint8)
    preview = rgb.copy()
    if not ruler.any():
        return preview,state,[]
    h,w = mask.shape
    rect = cv.minAreaRect(cv.findNonZero(ruler))
    corners = cv.boxPoints(rect)
    d = np.roll(corners,-1,axis=0)-corners
    axis = d[np.argmax(np.linalg.norm(d,axis=1))]
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1],axis[0]])
    # Sample just outside each side along the normal, preserving slanted ribs.
    length,width = sorted(rect[1],reverse=True)
    t = np.arange(-length/2,length/2+1)
    rows = np.array(rect[0])+t[:,None]*axis
    half = int(np.ceil(width/2))+6
    grid = rows[:,None,:]+np.arange(-half,half+1)[:,None]*normal
    x,y = np.rint(grid).astype(int).transpose(2,0,1)
    inside = (x>=0)&(y>=0)&(x<w)&(y<h)
    x,y = x.clip(0,w-1),y.clip(0,h-1)
    covered = (ruler[y,x]>0)&inside
    left = covered.argmax(1)-3
    right = 2*half-covered[:,::-1].argmax(1)+3
    valid = covered.any(1)&(left>=0)&(right<=2*half)
    idx = np.arange(len(rows))
    sides = []
    for col in (left.clip(0,2*half),right.clip(0,2*half)):
        u,v = x[idx,col],y[idx,col]
        valid &= inside[idx,col] & (mask[v,u]>0)
        sides.append(rgb[v,u].astype(float))
    a,b = sides
    similar = (valid & (np.linalg.norm(a-b,axis=1)<65)).astype(np.uint8)
    # Do not bridge unrelated colors or isolated specks.
    similar = cv.morphologyEx(similar,cv.MORPH_CLOSE,np.ones((5,1),np.uint8))
    valid &= cv.morphologyEx(similar,cv.MORPH_OPEN,np.ones((5,1),np.uint8)).ravel()>0
    yy,xx = np.nonzero(ruler)
    offsets = np.stack([xx,yy],1)-rect[0]
    k = np.rint(offsets@axis-t[0]).astype(int).clip(0,len(t)-1)
    ok = valid[k]
    f = ((offsets@normal+half-left[k])/np.maximum(1,right[k]-left[k])).clip(0,1)[:,None]
    preview[yy[ok],xx[ok]] = ((1-f)*a[k]+f*b[k])[ok].round().astype(np.uint8)
    state[yy[ok],xx[ok]] = 2
    return preview,state,(corners/[w,h]).clip(0,1).round(4).tolist()


def aligned_view(target, source, matches, target_shape, source_shape):
    """Only transfer inside the support of a near-identical, registered view."""
    if len(matches)<12:
        return None
    i,j = np.array(list(matches.items())).T
    def pixels(points,shape):
        return points*max(shape)/1600+np.array(shape[::-1])/2
    dst,src = pixels(target[i],target_shape),pixels(source[j],source_shape)
    matrix,inliers = cv.findHomography(src,dst,cv.RANSAC,2.0)
    if matrix is None or inliers.sum()<max(12,.65*len(i)):
        return None
    pts = dst[inliers.ravel()>0].astype(np.float32)
    hull = cv.convexHull(pts)
    if cv.contourArea(hull)<.025*np.prod(target_shape):
        return None
    return matrix,hull


def features(path, audit=None, layers=None):
    rgb = path if isinstance(path, np.ndarray) else cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    if rgb is None:
        raise ValueError("decode")
    if not isinstance(path,np.ndarray):
        rgb=cv.cvtColor(rgb,cv.COLOR_BGR2RGB)
    mask,ruler=foreground(rgb)
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY) if rgb.ndim==3 else rgb
    if mask is not None and audit is not None:
        audit["detail_boxes"]=detail_regions(gray,mask)
        if layers is not None:
            layers.append((rgb,mask,ruler))
    h, w = gray.shape
    ratio = 1600 / max(h, w)
    gray = cv.resize(gray, None, fx=ratio, fy=ratio)
    h, w = gray.shape
    if mask is not None:
        mask=cv.resize(mask,(w,h),interpolation=cv.INTER_NEAREST)
        mask=cv.erode(mask,np.ones((7,7),np.uint8))
    # Preserve weak molded seams without amplifying the floor texture.
    keys, desc = cv.SIFT_create(nfeatures=2400,contrastThreshold=.025 if mask is not None else .04).detectAndCompute(gray, mask)
    if audit is not None:
        audit.update(masked=mask is not None, keys=len(keys),
                     kept_pct=round(mask.mean()/2.55,1) if mask is not None else 100,
                     strip=bool(mask is not None and ruler.any()))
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


def landmarks(rgb,mask,ruler):
    """Observed 2D candidates only. Concavities and circles are not part labels."""
    h,w=mask.shape
    size=max(h,w)
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    local=cv.createCLAHE(2.,(8,8)).apply(gray)
    safe=cv.dilate(ruler,np.ones((max(3,size//30),)*2,np.uint8))==0
    allowed=(mask>0)&safe
    points=[]
    kinds=[]
    def add(x,y,kind):
        x,y=round(float(x)),round(float(y))
        if not (0<=x<w and 0<=y<h and allowed[y,x]):
            return
        if any((x-u)**2+(y-v)**2<(size*.012)**2 for u,v in points):
            return
        points.append((x,y))
        kinds.append(kind)
    for contour in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(contour)<.01*w*h:
            continue
        poly=cv.approxPolyDP(contour,.005*size,True)
        if len(poly)<4:
            continue
        # A global convex hull merges adjacent notches along a straight wall.
        # Look for short mouths across empty space between two observed lips.
        vertices=poly[:,0].astype(float)
        mouths=[]
        for start,a in enumerate(vertices):
            for n in range(3,min(11,len(vertices)-1)):
                arc=vertices[(start+np.arange(n+1))%len(vertices)]
                dx,dy=arc[-1]-a
                width=np.hypot(dx,dy)
                if not .025*size<width<.16*size:
                    continue
                u,v=np.rint(np.linspace(a,arc[-1],13)).astype(int).T
                if (not safe[v,u].all() or mask[v[2:-2],u[2:-2]].any()
                        or ruler[arc[:,1].astype(int),arc[:,0].astype(int)].any()):
                    continue
                depth=(arc-a)@[dy,-dx]/width
                if depth.min()>=-1 and .025*size<depth.max()<3*width:
                    # A lip can be paired with several points on the opposite
                    # side. Prefer the full recess, with its base near mid-span.
                    along=(arc-a)@[dx,dy]/width**2
                    if along.min()<-.35 or along.max()>1.35:
                        continue
                    score=depth*(1-.6*abs(along-.5))
                    edges=set((start+np.arange(n))%len(vertices))
                    mouths.append((score.max(),edges,arc[score.argmax()]))
        occupied=set()
        for _,edges,base in sorted(mouths,key=lambda item:item[0],reverse=True):
            if not occupied.intersection(edges):
                add(*base,"concavity")
                occupied.update(edges)
    # Bound Hough cost on large frames. Reject circles on silhouettes and tape.
    scale=min(1.,800/size)
    small=cv.resize(local,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    circles=cv.HoughCircles(cv.GaussianBlur(small,(5,5),1),cv.HOUGH_GRADIENT,
             1,max(6,.025*size*scale),param1=75,param2=22,
             minRadius=max(3,round(.009*size*scale)),maxRadius=max(6,round(.04*size*scale)))
    # A second, smaller radius band recovers dark recessed fittings. Verify
    # actual edge directions before admitting low-contrast candidates.
    dim=cv.HoughCircles(cv.GaussianBlur(small,(5,5),1),cv.HOUGH_GRADIENT,
        1,max(6,.015*size*scale),param1=55,param2=12,
        minRadius=max(3,round(.0075*size*scale)),maxRadius=max(5,round(.025*size*scale)))
    angles=np.arange(32)*np.pi/16
    normals=np.array([np.cos(angles),np.sin(angles)])
    gx,gy=cv.spatialGradient(cv.GaussianBlur(local,(5,5),1))
    for candidates,dark in ((circles,False),(dim,True)):
        if candidates is None:
            continue
        interior=cv.distanceTransform(allowed.astype(np.uint8),cv.DIST_L2,3)
        for x,y,r in candidates[0,:180 if dark else 80]/scale:
            if y>=h or x>=w or interior[int(y),int(x)]<=r:
                continue
            if dark and gray[int(y),int(x)]>50:
                continue
            # Ribs give Hough votes too. Verify radial gradients around the rim.
            u,v=np.rint(np.array([x,y])[:,None,None]+normals[:,None,:]*
                        (r+np.arange(-2,3)[:,None])).astype(int)
            u,v=u.clip(0,w-1),v.clip(0,h-1)
            dot=abs(gx[v,u]*normals[0]+gy[v,u]*normals[1])
            radial=(dot>(20 if dark else 32))&(dot>.85*np.hypot(gx[v,u],gy[v,u]))
            if radial.any(0).mean()>=.625:
                # Keep textured hubs or a closed, high-contrast rim around
                # a plain hole. Parallel surface ribs can also vote for circles.
                patch=cv.getRectSubPix(gray,(17,17),(float(x),float(y)))
                response=cv.cornerMinEigenVal(patch,7)[3:-3,3:-3]
                if response.max()<(.005 if dark else .0008):
                    ring=gray[v,u].astype(float)
                    contrast=ring[-1]-ring[0]
                    if max((contrast>18).mean(),(contrast< -18).mean())<.65:
                        continue
                add(x,y,"circle")
    corners=cv.goodFeaturesToTrack(local,180,.008,max(4,size*.012),
        mask=cv.erode(allowed.astype(np.uint8),np.ones((5,5),np.uint8)),blockSize=5)
    if corners is not None:
        for x,y in corners[:,0]:
            add(x,y,"corner")
    if not points:
        return np.empty((0,2)),np.empty(0,dtype=str),None
    # Exclude the background and occluder from the local gradient descriptors.
    local[~allowed]=0
    keys=[cv.KeyPoint(float(x),float(y),max(4,size*.012),0) for x,y in points]
    _,desc=cv.SIFT_create().compute(local,keys)
    return (np.asarray(points)-[w/2,h/2])*(1600/size),np.array(kinds),desc


def landmark_pairs(left,right):
    result={}
    for kind in ("corner","circle","concavity"):
        i,j=np.flatnonzero(left[1]==kind),np.flatnonzero(right[1]==kind)
        if min(len(i),len(j))<2:
            continue
        result.update({int(i[a]):int(j[b]) for a,b in pairs(left[2][i],right[2][j]).items()})
    return result


def structural_pairs(left,right,anchors_a,anchors_b):
    """Use an independently supported layout to disambiguate repeated features."""
    found=landmark_pairs(left,right)
    xy,kinds,desc=left
    uv,types,other=right
    if not len(xy) or not len(uv):
        return {},0
    # Estimate scale, rotation and translation without reflections. A nearly
    # collinear row of slots alone cannot resolve the object's orientation.
    if len(anchors_a)<12:
        seed=list(found.items())
        if len(seed)<6:
            return {},0
        a,b=np.array(seed).T
        anchors_a,anchors_b=xy[a],uv[b]
    transform,inliers=cv.estimateAffinePartial2D(anchors_a,anchors_b,ransacReprojThreshold=3.)
    if transform is None or inliers.sum()<max(6,.65*len(anchors_a)):
        return found,0
    support=anchors_a[inliers.ravel()>0]
    if cv.contourArea(cv.convexHull(support.astype(np.float32)))<.01*1600**2:
        return {},0
    predicted=xy@transform[:,:2].T+transform[:,2]
    found={i:j for i,j in found.items() if np.linalg.norm(predicted[i]-uv[j])<=3}
    # The neighborhood must be unique in both directions. Test descriptor
    # agreement as well, so an expected position cannot manufacture a point.
    dist=np.linalg.norm(predicted[:,None,:]-uv,axis=2)
    near=(dist<=3)&(kinds[:,None]==types)
    unique=near&(near.sum(1)[:,None]==1)&(near.sum(0)==1)
    added=0
    for i,j in zip(*np.nonzero(unique)):
        if i in found or j in found.values():
            continue
        if np.linalg.norm(desc[i]-other[j])<230:
            found[int(i)]=int(j)
            added+=1
    return found,added


def project(x, pose):
    q = x @ pose[:, :3].T + pose[:, 3]
    return q[:, :2] / np.maximum(q[:, 2:], 1e-9), q[:, 2]


def refine_tracks(x,poses,tracks):
    """Re-triangulate with all observations, keeping both baseline cameras fixed."""
    equations=[]
    for i,p in poses.items():
        uv=tracks[i]
        rows=uv[:,:,None]*p[2]-p[:2]
        rows[~np.isfinite(uv).all(1)]=0
        equations.append(rows)
    system=np.concatenate(equations,axis=1)
    _,_,vt=np.linalg.svd(system,full_matrices=False)
    q=vt[:,-1]
    valid=abs(q[:,3])>1e-9
    candidate=x.copy()
    candidate[valid]=q[valid,:3]/q[valid,3:]
    def cost(points):
        total=np.zeros(len(points))
        for i,p in poses.items():
            uv,z=project(points,p)
            e=((tracks[i]-uv)**2).sum(1)
            total+=np.where(np.isfinite(tracks[i][:,0]),np.where(z>0,e,np.inf),0)
        return total
    better=cost(candidate)<cost(x)
    return np.where(better[:,None],candidate,x)


def solve(points, matches, focal=1600., diagnostics=None):
    coords = {i: xy / focal for i, xy in points.items()}
    origin = np.eye(3, 4)
    best = None
    for (a, b), links in matches.items():
        if a >= b:
            continue
        check = dict(views=[int(a),int(b)],matches=len(links),reason="few_matches")
        if diagnostics is not None:
            diagnostics.append(check)
        if len(links) < 20:
            continue
        ia, ib = np.array(list(links.items())).T
        # Multiple SIFT orientations at one pixel are one observation.
        used_a,used_b,unique=set(),set(),[]
        for k,(pa,pb) in enumerate(zip(points[a][ia].round(),points[b][ib].round())):
            if tuple(pa) not in used_a and tuple(pb) not in used_b:
                unique.append(k)
                used_a.add(tuple(pa))
                used_b.add(tuple(pb))
        ia,ib=ia[unique],ib[unique]
        check["distinct"]=len(unique)
        if len(unique)<20:
            continue
        u, v = coords[a][ia], coords[b][ib]
        check["reason"]="degenerate_geometry"
        try:
            # A crop, zoom or planar scene can fit an essential matrix while
            # providing no independent depth. Keep such pairs for 2D transfer.
            homography, planar = cv.findHomography(u*focal,v*focal,cv.RANSAC,3.)
            if homography is not None:
                check["homography_inliers"]=int(planar.sum())
                if planar.sum()>=.65*len(u) and len(u)-planar.sum()<18:
                    check["reason"]="dominant_homography"
                    continue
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
        check.update(parallax_inliers=int(good.sum()),reason="low_parallax_or_outliers")
        if good.sum() < 18:
            continue
        if homography is not None and planar.sum()>=.65*len(u):
            # Unmatched outliers outside the plane are not evidence of depth.
            independent=int((good & (planar.ravel()==0)).sum())
            check["off_plane_inliers"]=independent
            if independent<18:
                check["reason"]="dominant_homography"
                continue
        check["reason"]="no_third_view"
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
            accepted = inliers.ravel()
            rot,trans=cv.solvePnPRefineLM(x[np.asarray(ids)[accepted]],uv[accepted],
                                          np.eye(3),None,rot,trans)
            pose = np.column_stack((cv.Rodrigues(rot)[0], trans))
            center = -pose[:, :3].T @ trans.ravel()
            if any(np.linalg.norm(center + p[:, :3].T @ p[:, 3]) < .03 for p in poses.values()):
                continue
            poses[c] = pose
            tracks[c] = np.full_like(u[good], np.nan)
            tracks[c][np.asarray(ids)[accepted]] = uv[accepted]
        if len(poses) < 3:
            continue
        x=refine_tracks(x,poses,tracks)
        errors = []
        for i, pose in poses.items():
            uv, depth = project(x, pose)
            errors.append(np.where(depth > 0, np.linalg.norm(uv - tracks[i], axis=1)*focal, np.inf))
        err = np.array(errors)
        seen = err <= 4
        valid = seen.sum(axis=0) >= 3
        check.update(tracks=int(valid.sum()),reason="few_or_clustered_tracks")
        if valid.sum() < 12 or np.ptp(tracks[a][valid], axis=0).min() < .08:
            continue
        median = float(np.median(err[seen & valid]))
        check.update(median_px=round(median,3),reason="accepted" if median<=2 else "reprojection_error")
        score = (len(poses), int(valid.sum()), -median)
        if median <= 2 and (best is None or score > best[0]):
            best = score, x[valid], poses, seen[:, valid], median
    return best


def transfer_support(shared,error,ruler,radius):
    """Require independent photometric support on both banks of a tape gap."""
    rect=cv.minAreaRect(cv.findNonZero(ruler))
    corners=cv.boxPoints(rect)
    d=np.roll(corners,-1,axis=0)-corners
    dx,dy=d[np.argmax(np.linalg.norm(d,axis=1))]
    y,x=np.ogrid[:shared.shape[0],:shared.shape[1]]
    side=(x-rect[0][0])*dy>(y-rect[0][1])*dx
    good=ruler>0
    window=(2*radius+1,)*2
    good &= cv.blur(shared.astype(np.float32),window,borderType=cv.BORDER_CONSTANT)>.25
    for bank in (side,~side):
        region=shared&bank
        count=cv.blur(region.astype(np.float32),window,borderType=cv.BORDER_CONSTANT)
        diff=cv.blur(error*region,window,borderType=cv.BORDER_CONSTANT)
        good &= (count>.08)&(diff<count*18)
    return good


def reconstruct(paths, audit, previews=None, diagnostics=None):
    points, desc, rejected = {}, {}, {}
    views = {}
    for i, path in enumerate(paths):
        try:
            audit[i]={}
            layer = []
            points[i], desc[i] = features(path,audit[i],layer)
            if layer:
                views[i] = layer[0]
        except (OSError, ValueError, cv.error):
            rejected[i] = "unreadable_or_few_features"
    links = {}
    for a, b in combinations(desc, 2):
        links[a, b] = pairs(desc[a], desc[b])
        links[b, a] = {v: k for k, v in links[a, b].items()}
    for i,(rgb,mask,ruler) in views.items():
        if not ruler.any():
            continue
        preview,state,polygon = occlusion_preview(rgb,mask,ruler)
        sources = {}
        for j,(other,support,_) in views.items():
            if i==j:
                continue
            fit = aligned_view(points[i],points[j],links[i,j],mask.shape,support.shape)
            if fit is None:
                continue
            matrix,hull = fit
            size = mask.shape[::-1]
            usable = cv.fillConvexPoly(np.zeros_like(mask),np.rint(hull).astype(np.int32),255)
            usable &= cv.warpPerspective(cv.erode(support,np.ones((5,5),np.uint8)),matrix,size)
            warped = cv.warpPerspective(other,matrix,size)
            # Require local RGB agreement around the gap before copying pixels.
            shared = (usable==255)&(mask>0)
            error = cv.absdiff(rgb,warped).mean(2)
            radius = max(5,round(.05*max(size)))
            good = transfer_support(shared,error,ruler,radius)
            use = good & (usable==255) & (ruler>0) & (state!=3)
            if use.any():
                preview[use] = warped[use]
                state[use] = 3
                sources[j] = int(use.sum())
        audit[i]["occlusion"] = dict(strip_xy=polygon,estimated_px=int((state==2).sum()),
            other_view_px=sources,unknown_px=int(((state==0)&(ruler>0)).sum()))
        if previews is not None:
            previews[i] = (preview,state,ruler)
    # Never use inferred preview pixels to register a camera or re-fill a gap.
    marks={}
    for i,view in views.items():
        marks[i]=landmarks(*view)
        audit[i]["landmarks"]={k:int((marks[i][1]==k).sum()) for k in ("circle","corner","concavity")}
        h,w=view[1].shape
        normalized=marks[i][0]*(max(h,w)/1600)/[w,h]+.5
        audit[i]["candidate_xy"]={k:normalized[marks[i][1]==k][:12].round(4).tolist()
                                  for k in ("circle","concavity")}
        points[i]=np.vstack((points[i],marks[i][0]))
    extra,layout={},{}
    for a,b in combinations(marks,2):
        u,v=np.asarray(list(links[a,b].items()),dtype=int).reshape(-1,2).T
        found,layout[a,b]=structural_pairs(marks[a],marks[b],points[a][u],points[b][v])
        extra[a,b]=len(found)
        for u,v in found.items():
            i,j=len(desc[a])+u,len(desc[b])+v
            links[a,b][i]=j
            links[b,a][j]=i
    result = solve(points, links,diagnostics=diagnostics)
    if diagnostics is not None:
        for check in diagnostics:
            check["landmark_matches"]=extra.get(tuple(check["views"]),0)
            check["layout_matches"]=layout.get(tuple(check["views"]),0)
    used = result[2] if result else {}
    for i in points.keys() - used.keys():
        rejected[i] = "no_reliable_baseline_or_tracks"
    return result, rejected


def report(paths, full=False, previews=None):
    audit={}
    diagnostics=[]
    result, rejected = reconstruct(paths,audit,previews,diagnostics)
    data = dict(received=len(paths), rejected=rejected, status="insufficient", foreground=audit,
                pair_checks=diagnostics)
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
        yield np.frombuffer(stream.read(w*h*3), np.uint8).reshape(h,w,3)


if __name__ == "__main__":
    paths = list(read_frames(sys.stdin.buffer)) if "--frames" in sys.argv else json.load(sys.stdin)
    if not 3 <= len(paths) <= 5:
        raise ValueError("Expected three to five references")
    print(json.dumps(report(paths, "--full" in sys.argv), allow_nan=False))

