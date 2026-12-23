"""Area-aware surface seeds; physical mesh is never moved."""
import numpy as np
from .policy import fixed_digest

def sample(mesh,owners,spacing=0.015,max_points=400000,seed=0,sigma_factor=.65,opacity=.95):
    if spacing<=0 or max_points<0 or not 0<opacity<1 or sigma_factor<=0:raise ValueError('Invalid Gaussian sampling settings')
    faces=np.asarray(mesh.faces);vertices=np.asarray(mesh.vertices);areas=np.asarray(mesh.area_faces,dtype=float)
    valid=np.flatnonzero(np.isfinite(areas)&(areas>1e-12));groups=np.asarray(owners)[valid];rng=np.random.default_rng(seed)
    if not len(valid):raise ValueError('Mesh has no nondegenerate surface')
    unique=np.unique(groups);group_area=np.array([areas[valid[groups==g]].sum() for g in unique])
    count=max(len(unique),int(np.ceil(group_area.sum()/spacing**2)))
    if max_points:
        if max_points<len(unique):raise ValueError('Point budget cannot represent every component')
        count=min(count,max_points)
    counts=np.ones(len(unique),dtype=int);rest=count-len(unique);fraction=group_area/group_area.sum()*rest;counts+=np.floor(fraction).astype(int)
    for j in np.argsort(-(fraction-np.floor(fraction)))[:count-counts.sum()]:counts[j]+=1
    face_ids=[];sigmas=[]
    for group,area,n in zip(unique,group_area,counts):
        ids=valid[groups==group];prob=areas[ids]/areas[ids].sum();face_ids.extend(rng.choice(ids,int(n),p=prob));sigmas.extend([np.sqrt(area/n)*sigma_factor]*int(n))
    ids=np.asarray(face_ids);tri=vertices[faces[ids]];uv=rng.random((len(ids),2));su=np.sqrt(uv[:,0]);weights=np.column_stack([1-su,su*(1-uv[:,1]),su*uv[:,1]])
    xyz=(tri*weights[:,:,None]).sum(1);normals=np.asarray(mesh.face_normals)[ids]
    from worldgs.gaussian_geometry import normal_quaternions
    radius=np.asarray(sigmas);normal=np.minimum(radius*.15,.003)
    data=dict(means=xyz.astype(np.float32),quats=normal_quaternions(normals).astype(np.float32),
      scales=np.column_stack([radius,radius,normal]).astype(np.float32),opacities=np.full(len(ids),opacity,np.float32),
      component_ids=np.asarray(owners)[ids].astype(np.int32),face_ids=ids.astype(np.int32),normals=normals.astype(np.float32))
    colors=np.asarray(mesh.visual.face_colors)[ids,:3].astype(np.float32)/255
    return data,colors,dict(points=len(ids),requested_spacing=spacing,area=float(group_area.sum()),geometry_sha256=fixed_digest(data),
      components=[dict(id=int(g),points=int(n),area=float(a),tangent_sigma=float(np.sqrt(a/n)*sigma_factor)) for g,a,n in zip(unique,group_area,counts)])
