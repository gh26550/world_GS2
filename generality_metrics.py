"""Held-out synthetic-view fidelity, not ground-truth scene accuracy."""
import os
os.environ.update(NUM_CHANNELS='3,4',MAX_JOBS='2',CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='12.0')
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image

def camera_key(frame):return hashlib.sha256(json.dumps([frame['K'],frame['transform_matrix']],sort_keys=True).encode()).hexdigest()

def run(out,proposal,count=12):
 from worldgs.local_room import load_proxy
 from worldgs.mesh_scene import MeshRenderer
 from worldgs3.shared_surface import SharedSurface
 from worldgs3.observation_integrity import require_shared_observations
 import torch
 from gsplat import rasterization
 out,proposal=Path(out),Path(proposal);require_shared_observations(out)
 dataset=json.loads((out/'dataset.json').read_text());frames=dataset['frames'];used={camera_key(f) for f in frames};pool=json.loads((proposal/'cameras.json').read_text());available=[f for f in pool if camera_key(f) not in used];chosen=[]
 # Deterministic broad positional and directional coverage; no RGB is used to choose.
 def feature(f):
  pose=np.array(f['transform_matrix']);return np.r_[pose[:3,3]/6,pose[:3,2]]
 if available:
  chosen.append(available.pop(0))
  while available and len(chosen)<count:
   scores=[min(np.linalg.norm(feature(f)-feature(c)) for c in chosen) for f in available];chosen.append(available.pop(int(np.argmax(scores))))
 (out/'heldout').mkdir(exist_ok=True);mesh,layout,owners=load_proxy(out);renderer=MeshRenderer(mesh,layout['components'],owners);surface=SharedSurface(mesh);state=np.load(out/'shared_surface.npz')
 for k in ['rgb','score','locked','resolution','offset']:setattr(surface,k,state[k])
 surface.freeze();gauss=np.load(out/'gaussians.npz');tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda');geom={k:tensor(gauss[k]) for k in ['means','scales','quats','opacities']};colors=tensor(gauss['colors']);size=int(dataset['width']);rows=[]
 for i,f in enumerate(chosen):
  assert camera_key(f) not in used
  hit=renderer.render(np.array(f['K']),np.array(f['transform_matrix']),size);target=surface.render(hit);valid=(hit['faces']>=0)&(hit['depth']>0)
  with torch.no_grad():image,alpha,_=rasterization(**geom,colors=colors,viewmats=torch.linalg.inv(tensor(f['transform_matrix']))[None],Ks=tensor(f['K'])[None],width=size,height=size,packed=False,render_mode='RGB+ED')
  rgb=image[0,:,:,:3].cpu().numpy();depth=image[0,:,:,3].cpu().numpy();opacity=alpha[0,:,:,0].cpu().numpy();mse=float(np.mean((rgb[valid]-target[valid]/255)**2)) if valid.any() else None;dm=valid&np.isfinite(depth)&(opacity>.9)
  name=f'heldout_{i:02d}';Image.fromarray(target).save(out/'heldout'/f'{name}_teacher.png');Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).save(out/'heldout'/f'{name}_gs.png')
  rows.append(dict(camera=f['id'],pose=f['transform_matrix'],K=f['K'],not_in_training=True,mse=mse,psnr_db=float(-10*np.log10(max(mse,1e-12))) if mse is not None else None,depth_absrel=float(np.mean(np.abs(depth[dm]-hit['depth'][dm])/hit['depth'][dm])) if dm.any() else None,valid_fraction=float(valid.mean()),depth_valid_fraction=float(dm.mean()),teacher=f'heldout/{name}_teacher.png',render=f'heldout/{name}_gs.png'))
 result=dict(views=rows,heldout_count=len(rows),mean_psnr_db=float(np.mean([r['psnr_db'] for r in rows if r['psnr_db'] is not None])) if rows else None,scope='Fidelity to the generated fixed shared scene at untrained cameras; not real-world shape, prompt adherence or photorealism',iqa=None,aesthetic=None,human_review='pending')
 (out/'generality_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='views'},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('proposals');a=p.parse_args();run(a.output,a.proposals)
