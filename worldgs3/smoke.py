"""Actual CUDA forward/backward RGB-only fitting and binary PLY roundtrip."""
import json,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from gsplat import rasterization
from .common import save
from .train import train
from worldgs.ply import read_gaussian_ply

def main():
 out=Path(tempfile.mkdtemp(prefix='worldgs3-smoke-',dir=Path(__file__).resolve().parent.parent/'checks'))
 x,y=np.meshgrid(np.linspace(-.8,.8,8),np.linspace(-.8,.8,8));xyz=np.column_stack([x.ravel(),y.ravel(),np.full(64,3)]).astype(np.float32)
 fixed=dict(means=xyz,scales=np.tile([.15,.15,.01],(64,1)).astype(np.float32),quats=np.tile([1,0,0,0],(64,1)).astype(np.float32),
   opacities=np.full(64,.95,np.float32),component_ids=np.zeros(64,np.int32),normals=np.tile([0,0,1],(64,1)).astype(np.float32),face_ids=np.zeros(64,np.int32))
 K=np.array([[24,0,16],[0,24,16],[0,0,1]],np.float32)
 geometry={k:torch.tensor(fixed[k],device='cuda') for k in ['means','scales','quats','opacities']}
 with torch.no_grad():rgb,alpha,_=rasterization(**geometry,colors=torch.tensor(np.tile([.8,.3,.1],(64,1)),dtype=torch.float32,device='cuda'),viewmats=torch.eye(4,device='cuda')[None],Ks=torch.tensor(K,device='cuda')[None],width=32,height=32,packed=False)
 Image.fromarray(np.uint8(np.clip(rgb[0].cpu().numpy(),0,1)*255)).save(out/'target.png');mask=alpha[0,...,0].cpu().numpy()>.2;np.save(out/'mask.npy',mask)
 np.savez_compressed(out/'initial_gaussians.npz',**fixed,colors=np.full((64,3),.5,np.float32))
 save(out/'dataset.json',dict(width=32,height=32,seed=1,frames=[dict(id='test',K=K.tolist(),transform_matrix=np.eye(4).tolist(),file_path='target.png',mask_file='mask.npy')]))
 result=train(out,100)
 assert result['all_fixed_fields_unchanged'];assert result['mean_view_mse']<.001,result['mean_view_mse']
 fields,values=read_gaussian_ply(out/'scene_unity.ply');assert len(values)==64;assert np.array_equal(values[:,:3],xyz*np.array([1,-1,1]))
 again=train(out,100,resume=True);assert again['all_fixed_fields_unchanged']
 save(out.parent/'latest_smoke.json',dict(path=str(out),passed=True,mse=result['mean_view_mse'],ply_vertices=len(values),resume_passed=True));print('GPU RGB-only + geometry invariant + Unity binary PLY + resume passed:',out)
if __name__=='__main__':
 (Path(__file__).resolve().parent.parent/'checks').mkdir(exist_ok=True);main()
