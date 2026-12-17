"""Depth Anything 3 depth and camera estimates."""
import json,sys,os
from pathlib import Path
import numpy as np
import torch
from PIL import Image


def load_model(request=None):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backends/Depth-Anything-3/src'))
    from depth_anything_3.api import DepthAnything3
    name=os.environ.get('WORLDGS_DEPTH_MODEL','depth-anything/DA3-LARGE')
    return DepthAnything3.from_pretrained(name).to((request or {}).get('device','cuda')).eval()


def run(request,bundle=None):
    model=bundle if bundle is not None else load_model(request)
    with torch.inference_mode():
        result=model.inference([request['image']],process_res=504)
    image=Image.open(request['image'])
    depth=torch.from_numpy(result.depth[0].copy())[None,None]
    depth=torch.nn.functional.interpolate(depth,size=(image.height,image.width),mode='bilinear',align_corners=False)[0,0].numpy()
    if not np.isfinite(depth).all() or (depth<=0).any():
        raise RuntimeError('Invalid DA3 depth')
    np.save(request['output'],depth)
    if request.get('pointmap'):
        K=result.intrinsics[0].copy()
        K[0,:]*=image.width/result.depth.shape[2]
        K[1,:]*=image.height/result.depth.shape[1]
        y,x=np.indices(depth.shape)
        rays=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T
        normalized=K.copy();normalized[0,:]/=image.width;normalized[1,:]/=image.height
        np.savez_compressed(request['pointmap'],depth=depth,points=rays*depth[...,None],
                            intrinsics=normalized,mask=np.isfinite(depth))
    return depth


if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text()))
