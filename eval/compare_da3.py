"""Evaluate official DA3-Small on SpaceSift square object crops and saved hybrid matches."""
from pathlib import Path
import json
import sys
import time

import cv2 as cv
import numpy as np


def errors(depth, K, E, a, b, matches):
    size = depth.shape[-1]
    uv = (matches / 1600 + .5) * size
    x, y = uv[:, 0].round().astype(int).clip(0, size-1).T
    rays = np.c_[uv[:, 0], np.ones(len(x))] @ np.linalg.inv(K[a]).T
    xyz = rays * depth[a, y, x, None]
    world = (xyz - E[a, :3, 3]) @ E[a, :3, :3]
    target = world @ E[b, :3, :3].T + E[b, :3, 3]
    projected = target @ K[b].T
    valid = (xyz[:, 2] > 0) & (target[:, 2] > 0)
    result = np.full(len(x), np.inf)
    delta = projected[valid, :2] / projected[valid, 2:] - uv[valid, 1]
    result[valid] = np.linalg.norm(delta, axis=1) * 1600 / size
    return result


def main(root, edge, strategy='saddle_balanced'):
    start = time.perf_counter()
    sys.path[:0] = [str(root/'lib'), str(root/'upstream/src')]
    import torch
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    model = create_object(OmegaConf.load(root/'config.json').config)
    weights = load_file(root/'model.safetensors')
    # Only the camera decoder is used. Discard the auxiliary ray predictions.
    missing, extra = model.load_state_dict({k.removeprefix('model.'): v for k,v in weights.items()}, strict=False)
    if extra or any(not k.startswith('head.scratch.output_conv2_aux.') for k in missing):
        raise ValueError((missing, extra))
    model.eval()
    frames = []
    masks = []
    for i in range(1,6):
        folder = root.parent/'bc-relations'
        rgb = cv.imread(str(folder/f'preview-{i}.png'))[:,:,::-1].copy()
        source = cv.imread(str(folder/f'source-{i}.png'))
        observed = (source == 135).all(axis=2)
        assert observed.any() and rgb.shape[0] == rgb.shape[1]
        rgb[~observed] = 127
        masks.append(observed)
        frames.append(cv.resize(rgb,(edge,edge),interpolation=cv.INTER_AREA))
    images = torch.tensor(np.stack(frames)).float()/255
    images = (images-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    ready = time.perf_counter()
    with torch.inference_mode():
        out = model(images.permute(0,3,1,2)[None], use_ray_pose=False, ref_view_strategy=strategy)
    elapsed = time.perf_counter()
    depth,K,E = [out[k][0].float().numpy() for k in ('depth','intrinsics','extrinsics')]
    assert depth.shape == (5,edge,edge) and np.isfinite(depth).all()
    report = dict(seconds=elapsed-start, inference=elapsed-ready, edge=edge,
                  input='observed crop pixels only', pairs={}, K=K.tolist(), E=E.tolist())
    tiles = []
    for frame,z,mask in zip(frames,depth,masks):
        keep = cv.resize(mask.astype('uint8'),(edge,edge),interpolation=cv.INTER_NEAREST)>0
        lo,hi = np.percentile(z[keep],[2,98])
        color = cv.applyColorMap(np.clip((z-lo)*255/max(hi-lo,1e-6),0,255).astype('uint8'),cv.COLORMAP_VIRIDIS)
        color[~keep] = 32
        tiles.append(np.vstack([frame[:,:,::-1],color]))
    tag = str(edge) if strategy == 'saddle_balanced' else f'{edge}-{strategy}'
    report['reference'] = strategy
    cv.imwrite(str(root/f'depth-{tag}.png'),np.hstack(tiles))
    for path in sorted((root.parent/'hybrid/final').glob('hybrid_clean-*.npy')):
        a,b = [int(v)-1 for v in path.stem.split('-')[1:]]
        m = np.load(path)
        valid = np.ones(len(m),bool)
        for j,index in enumerate((a,b)):
            mask = masks[index]
            x,y = ((m[:,j]/1600+.5)*len(mask)).round().astype(int).clip(0,len(mask)-1).T
            valid &= mask[y,x]
        m = m[valid]
        err = np.maximum(errors(depth,K,E,a,b,m),errors(depth,K,E,b,a,m[:,::-1]))
        median = float(np.median(err)) if len(err) else None
        report['pairs'][f'{a+1}-{b+1}'] = dict(n=len(err),within2=int(sum(err<=2)),
            median=median if median is not None and np.isfinite(median) else None)
    (root/f'report-{tag}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['seconds'],report['pairs'])


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
