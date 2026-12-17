"""Finite point budget shared across geometry boundaries and texture variation."""
import numpy as np
from scipy.spatial.transform import Rotation

def aggregate_demand(face_ids,errors,face_count):
 ids=np.asarray(face_ids,int);errors=np.asarray(errors,float)
 sums=np.bincount(ids,weights=errors,minlength=face_count);count=np.bincount(ids,minlength=face_count)
 mean=sums/np.maximum(count,1);positive=mean[(count>0)&(mean>0)]
 scale=float(np.quantile(positive,.75)) if len(positive) else 1.
 return 1+np.minimum(mean/max(scale,1e-9),4)

def projected_demand(mesh,owners,surface,renderer,frames,spacing,max_points,seed,sigma_factor,opacity):
 import torch
 from gsplat import rasterization
 from .sampling import sample as uniform_sample
 base,_,_=uniform_sample(mesh,owners,spacing,max_points,seed,sigma_factor,opacity)
 colors=surface.rgb[surface.indices(base['face_ids'],base['means'])].astype(np.float32)/255
 def t(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
 geom={k:t(base[k]) for k in ['means','scales','quats','opacities']};geom['colors']=t(colors)
 all_ids=[];all_errors=[];rows=[]
 for index in np.unique(np.linspace(0,len(frames)-1,min(8,len(frames))).astype(int)):
  f=frames[index];K=np.asarray(f['K']);pose=np.asarray(f['transform_matrix']);size=int(round(K[0,2]*2+1));hit=renderer.render(K,pose,size);target=surface.render(hit).astype(np.float32)/255;valid=hit['faces']>=0
  with torch.inference_mode():rgb,alpha,_=rasterization(**geom,viewmats=torch.linalg.inv(t(pose))[None],Ks=t(K)[None],width=size,height=size,packed=False,render_mode='RGB')
  prediction=rgb[0].cpu().numpy();a=alpha[0,...,0].cpu().numpy();error=((prediction-target)**2).mean(-1)+.05*(1-a)**2
  all_ids.append(hit['faces'][valid]);all_errors.append(error[valid]);rows.append(dict(camera=f.get('id',str(index)),initial_mse=float(((prediction[valid]-target[valid])**2).mean())))
 demand=aggregate_demand(np.concatenate(all_ids),np.concatenate(all_errors),len(mesh.faces))
 del geom;torch.cuda.empty_cache()
 return demand,dict(method='same-scene initial Gaussian reprojection error, not a quality gate',views=rows)

def allocation(weights,total):
 weights=np.asarray(weights,float)
 if total<len(weights):raise ValueError('Point budget cannot represent every component')
 exact=weights/weights.sum()*(total-len(weights));counts=np.floor(exact).astype(int)+1
 for i in np.argsort(-(exact-np.floor(exact)))[:total-counts.sum()]:counts[i]+=1
 return counts

def sample(mesh,owners,surface,spacing=.015,max_points=400000,seed=0,sigma_factor=.65,opacity=.95,renderer=None,frames=None):
 if spacing<=0 or max_points<0 or sigma_factor<=0 or not 0<opacity<1:raise ValueError('Invalid sampling settings')
 areas=np.asarray(mesh.area_faces);valid=np.flatnonzero(areas>1e-12);owners=np.asarray(owners);rng=np.random.default_rng(seed);groups=np.unique(owners[valid])
 if not len(valid):raise ValueError('No valid mesh surface')
 group_area=np.asarray([areas[valid[owners[valid]==g]].sum() for g in groups]);total=max(len(groups),int(np.ceil(group_area.sum()/spacing**2)))
 if max_points:total=min(total,max_points)
 demand=np.ones(len(areas));probe=None
 if renderer is not None and frames:
  demand,probe=projected_demand(mesh,owners,surface,renderer,frames,spacing,max_points,seed,sigma_factor,opacity)
 group_demand=np.array([np.average(demand[valid[owners[valid]==g]],weights=areas[valid[owners[valid]==g]]) for g in groups])
 counts=allocation(group_area**.75*np.sqrt(group_demand),total)
 importance=np.ones(len(areas));adj=mesh.face_adjacency;angle=mesh.face_adjacency_angles
 weight=1+2*np.minimum(angle/(np.pi/4),1)
 np.maximum.at(importance,adj[:,0],weight);np.maximum.at(importance,adj[:,1],weight)
 # A shared texel field supplies detail variation without separate image generation.
 count=surface.resolution.astype(np.int64)**2;offset=surface.offset;rgb=surface.rgb.astype(np.float32)
 mean=np.add.reduceat(rgb,offset,axis=0)/count[:,None];square=np.add.reduceat(rgb*rgb,offset,axis=0)/count[:,None]
 importance*=(1+np.sqrt(np.maximum(square-mean*mean,0)).mean(1)/32)*demand
 ids=[];radius=[];statistics=[]
 for group,area,n in zip(groups,group_area,counts):
  faces=valid[owners[valid]==group];prob=areas[faces]*importance[faces];prob/=prob.sum();selected=rng.choice(len(faces),int(n),p=prob)
  ids.extend(faces[selected]);radius.extend(np.sqrt(areas[faces[selected]]/(n*prob[selected]))*sigma_factor)
  statistics.append(dict(id=int(group),area=float(area),points=int(n)))
 ids=np.asarray(ids);tri=mesh.triangles[ids];u=rng.random((len(ids),2));s=np.sqrt(u[:,0]);b=np.c_[1-s,s*(1-u[:,1]),s*u[:,1]];means=(tri*b[:,:,None]).sum(1)
 normal=mesh.face_normals[ids];U=tri[:,1]-tri[:,0];U/=np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-12);V=np.cross(normal,U);basis=np.stack([U,V,normal],axis=2)
 q=Rotation.from_matrix(basis).as_quat();q=q[:,[3,0,1,2]];radius=np.asarray(radius)
 data=dict(means=means.astype(np.float32),quats=q.astype(np.float32),scales=np.c_[radius,radius,np.minimum(radius*.05,.001)].astype(np.float32),opacities=np.full(len(ids),opacity,np.float32),component_ids=owners[ids].astype(np.int32),face_ids=ids.astype(np.int32),normals=normal.astype(np.float32),sampling_version=np.array(2,np.int32))
 colors=surface.rgb[surface.indices(ids,means)].astype(np.float32)/255
 return data,colors,dict(version=2,points=len(ids),components=statistics,centers_on_mesh=True,allocation='area^0.75, initial reprojection error, curvature and shared texture variation',projection_probe=probe,spacing=spacing,sigma_factor=sigma_factor)
