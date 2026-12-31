"""Experimental joint adjustment in normalized camera coordinates."""
import cv2 as cv
import numpy as np


def adjust(points, poses, tracks, iterations=8, focal=1600.):
    """Fix camera zero and the baseline length. Reject steps that raise robust loss."""
    order=list(poses)
    if len(order)<3 or not np.allclose(poses[order[0]],np.eye(3,4)):
        return points
    base=np.linalg.norm(poses[order[1]][:,3])
    if base<1e-8:
        return points
    # The worker only supplies accepted PnP measurements. Never optimize
    # unobserved points or treat a projection behind a camera as evidence.
    indices={i:np.flatnonzero(np.isfinite(tracks[i]).all(1)) for i in order}
    if any(len(ids)<12 for ids in indices.values()):
        return points
    scale=2./focal
    def loss(x,cameras):
        total=0.
        for i,ids in indices.items():
            p=cameras[i]
            q=x[ids]@p[:,:3].T+p[:,3]
            if not np.isfinite(q).all() or np.any(q[:,2]<=1e-8):
                return np.inf
            residual=q[:,:2]/q[:,2:]-tracks[i][ids]
            total+=np.log1p(np.sum(residual**2,axis=1)/scale**2).sum()
        return total

    x=points.copy()
    cameras=dict(poses)
    cost=loss(x,cameras)
    if not np.isfinite(cost) or cost<1e-10:
        return points
    damping=1e-4
    dim=6*(len(order)-1)
    for _ in range(iterations):
        # Eliminate independent 3x3 point blocks. Only a small camera system
        # remains, even with thousands of observations.
        A=np.eye(dim)*damping
        B=np.zeros((len(x),3,dim))
        C=np.tile(np.eye(3)*damping,(len(x),1,1))
        g=np.zeros(dim)
        h=np.zeros_like(x)
        for k,i in enumerate(order):
            ids=indices[i]
            p=cameras[i]
            R=p[:,:3]
            pred,J=cv.projectPoints(x[ids],cv.Rodrigues(R)[0],p[:,3],np.eye(3),None)
            residual=pred[:,0]-tracks[i][ids]
            weight=(1.+np.sum(residual**2,axis=1)/scale**2)**-.5
            J=J[:,:6].reshape(-1,2,6)*weight[:,None,None]
            e=residual*weight[:,None]
            P=J[:,:,3:]@R
            C[ids]+=P.transpose(0,2,1)@P
            h[ids]+=np.einsum('nij,ni->nj',P,e)
            if k:
                sl=slice(6*(k-1),6*k)
                B[ids,:,sl]=P.transpose(0,2,1)@J
                flat=J.reshape(-1,6)
                A[sl,sl]+=flat.T@flat
                g[sl]+=flat.T@e.ravel()
        try:
            inv=np.linalg.inv(C)
            D=(inv@B).reshape(-1,dim)
            dc=np.linalg.solve(A-B.reshape(-1,dim).T@D,D.T@h.ravel()-g)
        except np.linalg.LinAlgError:
            break
        dx=-(inv@(h+B@dc)[...,None])[...,0]
        trial=dict(cameras)
        for i,step in zip(order[1:],dc.reshape(-1,6)):
            p=cameras[i]
            rotation=cv.Rodrigues(p[:,:3])[0].ravel()+step[:3]
            trial[i]=np.column_stack((cv.Rodrigues(rotation)[0],p[:,3]+step[3:]))
        length=np.linalg.norm(trial[order[1]][:,3])
        if not np.isfinite(length) or length<1e-8:
            break
        for i in order[1:]:
            trial[i][:,3]*=base/length
        candidate=(x+dx)*(base/length)
        new_cost=loss(candidate,trial)
        if new_cost>=cost:
            damping*=10
            continue
        x,cameras=candidate,trial
        damping=max(1e-9,damping/3)
        if cost-new_cost<1e-7:
            break
        cost=new_cost
    centers=np.array([-p[:,:3].T@p[:,3] for p in cameras.values()])
    distances=np.linalg.norm(centers[:,None]-centers,axis=2)
    if np.any(distances[np.triu_indices(len(order),1)]<.03):
        return points
    poses.update(cameras)
    return x
