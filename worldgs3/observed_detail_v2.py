"""Preserve only observed, owner-consistent RGB; hidden texels retain shared UVs."""
import numpy as np

def unambiguous_region(region,role,object_union,other_architecture):
 region=np.asarray(region,bool).copy()
 if role in ('floor','wall','ceiling'):region &= ~np.asarray(object_union,bool)
 if role=='floor':region &= ~np.asarray(other_architecture,bool)
 return region

def preserve(surface,selected,base,hit,region,image,pose,minimum_incidence=.25):
 region=region.copy() & (hit['faces']>=0)
 if not region.any():return base,dict(observed_detail_texels=0)
 faces=hit['faces'][region];xyz=hit['xyz'][region];ray=xyz-np.asarray(pose)[:3,3];distance=np.linalg.norm(ray,axis=1)
 incidence=np.abs((ray*surface.mesh.face_normals[faces]).sum(1)/np.maximum(distance,1e-9));keys=surface.indices(faces,xyz)
 good=np.isfinite(xyz).all(1)&(incidence>=minimum_incidence)&(distance>0)
 keys=keys[good];colors=np.asarray(image)[region][good];quality=incidence[good]**2/np.maximum(distance[good]**2,1e-9)
 if not len(keys):return base,dict(observed_detail_texels=0)
 order=np.lexsort((-quality,keys));sorted_keys=keys[order];best=order[np.r_[True,sorted_keys[1:]!=sorted_keys[:-1]]]
 index=np.searchsorted(selected,keys[best]);valid=index<len(selected);valid[valid]&=selected[index[valid]]==keys[best][valid]
 result=base.copy();result[index[valid]]=colors[best][valid]
 return result,dict(observed_detail_texels=int(valid.sum()),policy='same owner and depth-visible source RGB only; no hidden-area source projection',minimum_incidence=minimum_incidence)
