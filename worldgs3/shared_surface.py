"""Immutable world-surface RGB: every camera samples the SAME color field."""
import hashlib
import numpy as np
import trimesh

class SharedSurface:
 def __init__(self,mesh,spacing=.025):
  self.mesh=mesh
  self.resolution=np.clip(np.ceil(np.sqrt(np.maximum(mesh.area_faces,0)*2)/spacing),1,256).astype(np.int32)
  count=self.resolution.astype(np.int64)**2;self.offset=np.r_[0,np.cumsum(count)[:-1]]
  self.rgb=np.repeat(np.asarray(mesh.visual.face_colors)[:,:3],count,axis=0).astype(np.uint8)
  self.score=np.zeros(len(self.rgb),np.float32);self.locked=np.zeros(len(self.rgb),bool);self.frozen=False
 def indices(self,faces,xyz):
  faces=np.asarray(faces,dtype=np.int64)
  bary=trimesh.triangles.points_to_barycentric(self.mesh.triangles[faces],np.asarray(xyz))[:,1:]
  n=self.resolution[faces];uv=np.minimum(np.maximum(np.floor(bary*n[:,None]),0),n[:,None]-1).astype(np.int64)
  return self.offset[faces]+uv[:,0]*n+uv[:,1]
 def observe(self,hit,image,K,pose,anchor=False):
  if self.frozen:raise RuntimeError('Frozen shared surface cannot absorb camera-specific colors')
  valid=(hit['faces']>=0)&np.isfinite(hit['xyz']).all(-1)&(hit['depth']>0)
  faces=hit['faces'][valid];xyz=hit['xyz'][valid];key=self.indices(faces,xyz)
  ray=xyz-np.asarray(pose)[:3,3];distance=np.linalg.norm(ray,axis=1);normal=self.mesh.face_normals[faces]
  incidence=np.abs((ray*normal).sum(1)/np.maximum(distance,1e-6))
  weight=(incidence**2*float(K[0][0])**2/(distance**2+.25)*(2 if anchor else 1)).astype(np.float32)
  order=np.lexsort((-weight,key));ordered=key[order];best=order[np.r_[True,ordered[1:]!=ordered[:-1]]]
  chosen=key[best];better=(weight[best]>self.score[chosen]) & (~self.locked[chosen] | anchor);chosen=chosen[better];selected=best[better]
  self.rgb[chosen]=np.asarray(image)[valid][selected];self.score[chosen]=weight[selected]
  if anchor:self.locked[chosen]=True
 def freeze(self):
  self.frozen=True
  for x in [self.rgb,self.score,self.offset,self.resolution,self.locked,self.mesh.vertices,self.mesh.faces]:x.flags.writeable=False
  return self.digest()
 def digest(self):
  h=hashlib.sha256()
  for x in [self.mesh.vertices,self.mesh.faces,self.resolution,self.offset,self.rgb]:h.update(np.ascontiguousarray(x).tobytes())
  return h.hexdigest()
 def render(self,hit):
  if not self.frozen:raise RuntimeError('Freeze the scene before rendering any teacher')
  valid=hit['faces']>=0;rgb=np.full((*valid.shape,3),204,np.uint8)
  rgb[valid]=self.rgb[self.indices(hit['faces'][valid],hit['xyz'][valid])]
  return rgb
 def save(self,path):
  if not self.frozen:raise RuntimeError('Only immutable surfaces can be exported')
  np.savez_compressed(path,resolution=self.resolution,offset=self.offset,rgb=self.rgb,score=self.score,locked=self.locked)
