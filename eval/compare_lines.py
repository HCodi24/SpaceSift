"""Point-supported segment matches on saved square SpaceSift crops (1600 px frame)."""
import json
import sys
import time
from itertools import combinations, permutations
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import spacesift_views as ss


def detect(image, mask):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    raw = cv.createLineSegmentDetector().detect(gray)[0]
    lines = []
    if raw is not None:
        for line in raw.reshape(-1, 2, 2):
            length = np.linalg.norm(line[1]-line[0])
            if length < .04*len(mask):
                continue
            x,y = np.linspace(*line, int(2*length)+2).round().astype(int).T
            if mask[y,x].all():
                lines.append(line)
    return (np.array(lines).reshape(-1,2,2)/len(mask)-.5)*1600


def support(lines, points):
    delta = lines[:,1]-lines[:,0]
    length = np.linalg.norm(delta,axis=1)[:,None]
    u = delta/length
    offset = points[None,:,:]-lines[:,None,0,:]
    t = (offset*u[:,None,:]).sum(2)
    dist = abs((offset*u[:,None,::-1]*[1,-1]).sum(2))
    return (dist<=14)&(t>=-8)&(t<=length+8), t/length


def match(left,right,pairs):
    if not len(left) or not len(right) or len(pairs)<2:
        return {}
    a,x = support(left,pairs[:,0])
    b,y = support(right,pairs[:,1])
    votes = a.astype(int)@b.T
    result = {}
    for i,j in zip(*np.where(votes>=2)):
        n = votes[i,j]
        if (votes[i]>=n).sum()!=1 or (votes[:,j]>=n).sum()!=1:
            continue
        ids = a[i]&b[j]
        if min(np.ptp(x[i,ids]),np.ptp(y[j,ids]))>=.3:
            result[int(i)] = int(j)
    return result


def projected_matches(left,right,pairs):
    """2D hypotheses only. Require nearby inliers and unambiguous overlap."""
    if len(pairs)<12 or not len(left) or not len(right):
        return {}
    H,keep = cv.findHomography(pairs[:,0],pairs[:,1],cv.RANSAC,5.)
    if H is None or keep.sum()<10:
        return {}
    nearby = pairs[keep.ravel()>0,0]
    projected = cv.perspectiveTransform(left.astype(float),H)
    _,t = support(right,projected.reshape(-1,2))
    # Compare perpendicular distance separately to allow partially overlapping ends.
    u = right[:,1]-right[:,0]
    length = np.linalg.norm(u,axis=1)
    delta = projected[None,:,:,:]-right[:,None,None,0,:]
    dist = abs((delta*u[:,None,None,::-1]*[1,-1]).sum(3))/length[:,None,None]
    lo,hi = np.sort(t.reshape(len(right),-1,2),axis=2).transpose(2,0,1)
    overlap = np.minimum(hi,1)-np.maximum(lo,0)
    good = (dist.max(2)<8)&(overlap>.55*np.maximum(1,hi-lo))
    close = np.linalg.norm(left.mean(1)[:,None]-nearby,axis=2)<180
    return {int(i):int(j) for j,i in zip(*np.where(good))
            if good[j].sum()==good[:,i].sum()==1 and close[i].sum()>=3}


def corner(a,b):
    M = np.column_stack((a[1]-a[0],b[0]-b[1]))
    if abs(np.linalg.det(M)) < .45*np.prod(np.linalg.norm(M,axis=0)):
        return None
    t = np.linalg.solve(M,b[0]-a[0])
    if np.any(np.maximum(-t,t-1)*np.linalg.norm(M,axis=0)>12):
        return None
    return a[0]+t[0]*M[:,0]


def cycles(links):
    return {f'{a}-{b}-{c}':sum(i in links[a,c] and links[a,c][i]==links[b,c].get(j)
            for i,j in links[a,b].items()) for a,b,c in combinations(range(1,6),3)}


def evaluate(points,links):
    cv.setRNGSeed(42)
    checks = []
    solution = ss.solve({i:np.array(list(p)).reshape(-1,2) for i,p in points.items()},links,diagnostics=checks)
    return dict(cycles=cycles(links),checks=checks,solved=solution is not None)


def main(root, structural=False):
    start = time.perf_counter()
    views = range(1,6)
    output = root/('structure' if structural else 'lines')
    groups, extra = {}, {}
    if structural:
        from line_structure import merge, families, extend
    output.mkdir(exist_ok=True)
    images, masks, lines = {},{},{}
    points = {i:{} for i in views}
    links = {(a,b):{} for a,b in permutations(views,2)}
    edges = {key:{} for key in links}
    for i in views:
        folder = root/'bc-relations'
        image = cv.imread(str(folder/f'preview-{i}.png'))
        source = cv.imread(str(folder/f'source-{i}.png'))
        assert image.shape == source.shape and image.shape[0]==image.shape[1]
        mask = cv.erode(np.all(source==135,axis=2).astype('uint8'),np.ones((5,5),np.uint8))
        images[i],masks[i],lines[i] = image,mask,detect(image,mask)
        if structural:
            lines[i] = merge(lines[i],mask)
            groups[i] = families(lines[i])
        image[mask==0] = 100
    direct = {}
    for a,b in combinations(views,2):
        path = root/'hybrid/final'/f'hybrid_clean-{a}-{b}.npy'
        if not path.exists():
            continue
        pairs = np.load(path)
        for p,q in pairs:
            i = points[a].setdefault(tuple(p),len(points[a]))
            j = points[b].setdefault(tuple(q),len(points[b]))
            links[a,b][i],links[b,a][j] = j,i
        edges[a,b] = match(lines[a],lines[b],pairs)
        direct[f'{a}-{b}'] = len(edges[a,b])
        for i,j in projected_matches(lines[a],lines[b],pairs).items():
            if i not in edges[a,b] and j not in edges[a,b].values():
                edges[a,b][i] = j
        if structural:
            new = extend(lines[a],lines[b],groups[a],groups[b],edges[a,b])
            extra[f'{a}-{b}'] = len(new)
            edges[a,b].update(new)
        edges[b,a] = {v:k for k,v in edges[a,b].items()}
    report = dict(direct=direct,segments=[len(lines[i]) for i in views],line_cycles=cycles(edges),
                  matches={f'{a}-{b}':len(edges[a,b]) for a,b in combinations(views,2)},
                  before=evaluate(points,links))
    added = 0
    corners = {i:{} for i in views}
    for a,b in combinations(views,2):
        for i,j in combinations(edges[a,b],2):
            keys = [(i,j),tuple(sorted((edges[a,b][i],edges[a,b][j])))]
            ids = []
            for v,key in zip((a,b),keys):
                p = corner(*lines[v][list(key)])
                if p is None:
                    break
                x,y = np.rint((p/1600+.5)*len(masks[v])).astype(int)
                if not (0<=x<len(masks[v]) and 0<=y<len(masks[v]) and masks[v][y,x]):
                    break
                if key not in corners[v]:
                    if points[v] and np.min(np.linalg.norm(np.array(list(points[v]))-p,axis=1))<6:
                        break
                    corners[v][key] = points[v].setdefault(tuple(p),len(points[v]))
                ids.append(corners[v][key])
            if len(ids)==2:
                links[a,b][ids[0]],links[b,a][ids[1]] = ids[1],ids[0]
                added += 1
    report.update(added=added,after=evaluate(points,links),seconds=time.perf_counter()-start)
    tiles = []
    if structural:
        # Two links sharing an edge do not independently confirm the third.
        chains = []
        for mid in views:
            for a,b in combinations([v for v in views if v!=mid],2):
                for k in edges[mid,a].keys() & edges[mid,b].keys():
                    i,j = edges[mid,a][k],edges[mid,b][k]
                    if i not in edges[a,b] and j not in edges[b,a]:
                        chains.append(dict(views=[a,mid,b],ids=[i,k,j]))
        report.update(groups=groups,extra=extra,open_chains=chains,
                      lines={v:lines[v].tolist() for v in views})
    for v in views:
        tile = cv.resize(images[v],(320,320))
        for i,line in enumerate(lines[v]):
            color = (0,230,255) if any(i in edges[v,w] for w in views if w!=v) else (200,150,70)
            cv.line(tile,*np.rint(line/5+160).astype(int),color,2 if color[0]==0 else 1,cv.LINE_AA)
        if structural:
            for g,color in zip(groups[v],[(0,210,255),(100,250,80),(240,110,240),(255,220,60)]):
                for index in g['ids']:
                    cv.line(tile,*np.rint(lines[v][index]/5+160).astype(int),color,2,cv.LINE_AA)
        cv.putText(tile,str(v),(10,26),cv.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        tiles.append(tile)
    cv.imwrite(str(output/'edges.png'),np.hstack(tiles))
    rows = []
    for (a,b),mapping in edges.items():
        if a>=b or not mapping:
            continue
        row = np.hstack([cv.resize(images[v],(480,480)) for v in (a,b)])
        for k,(i,j) in enumerate(mapping.items(),1):
            for v,index,shift in [(a,i,0),(b,j,480)]:
                xy = np.rint(lines[v][index]*.3+[240+shift,240]).astype(int)
                cv.line(row,*xy,(0,235,255),3,cv.LINE_AA)
                cv.putText(row,str(k),xy.mean(0).astype(int),(cv.FONT_HERSHEY_SIMPLEX),.6,(30,60,255),2)
        cv.putText(row,f'{a} - {b}',(12,28),cv.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
        rows.append(row)
    if rows:
        cv.imwrite(str(output/'pairs.png'),np.vstack(rows))
    (output/'report.json').write_text(json.dumps(report,indent=2,default=int))
    print({k:v for k,v in report.items() if k not in ('before','after','lines','groups')})
    for k in ('before','after'):
        print(k,report[k]['cycles'],report[k]['solved'])


if __name__=='__main__':
    main(Path(sys.argv[1]), '--structure' in sys.argv[2:])
