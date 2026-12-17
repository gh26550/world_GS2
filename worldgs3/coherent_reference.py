"""Shape stays fixed. Restore mesh UVs; complete materials in world coordinates."""
import json,subprocess,sys,os
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt,binary_closing,binary_erosion,gaussian_filter
from scipy.spatial import cKDTree


def texel_positions(surface):
 xyz=[]
 for face,n in enumerate(surface.resolution):
  u,v=np.indices((int(n),int(n)));b=np.c_[(u.ravel()+.25)/n,(v.ravel()+.25)/n];outside=b.sum(1)>1;b[outside]=1-b[outside]
  tri=surface.mesh.triangles[face];xyz.append(tri[0]+b[:,0,None]*(tri[1]-tri[0])+b[:,1,None]*(tri[2]-tri[0]))
 return np.concatenate(xyz)


def sample_uv(part,points,global_triangles):
 centers=global_triangles.mean(1);distance,local=cKDTree(part.triangles_center).query(centers)
 if distance.max(initial=0)>1e-3:return None
 if part.visual.kind!='texture' or part.visual.uv is None:return None
 material=part.visual.material;image=getattr(material,'baseColorTexture',None)
 if image is None:image=getattr(material,'image',None)
 if image is None:return None
 # Each points entry carries a local global-face index for triangle matching.
 face,xyz=points;local=local[face];
 with np.errstate(divide='ignore',invalid='ignore'):b=trimesh.triangles.points_to_barycentric(part.triangles[local],xyz)
 b[~np.isfinite(b).all(1)]=1/3
 uv=np.nan_to_num((part.visual.uv[part.faces[local]]*b[:,:,None]).sum(1),nan=.5)
 return trimesh.visual.color.uv_to_color(uv,image)[:,:3]


def planar_color(points,samples,colors,axes,fallback):
 if len(samples)<30:return np.tile(fallback,(len(points),1))
 origin=np.median(samples[:,axes],0);scale=np.maximum(np.ptp(samples[:,axes],axis=0),.2)
 X=np.c_[np.ones(len(samples)),(samples[:,axes]-origin)/scale]
 weights=np.ones(len(samples))
 for _ in range(4):
  coef=np.linalg.lstsq(X*weights[:,None],colors*weights[:,None],rcond=None)[0]
  residual=np.linalg.norm(X@coef-colors,axis=1);weights=np.minimum(1.,15/np.maximum(residual,1e-6))
 result=np.c_[np.ones(len(points)),(points[:,axes]-origin)/scale]@coef
 return np.clip(result,np.percentile(colors,10,axis=0),np.percentile(colors,90,axis=0))


def floor_tile(points,samples,colors):
 if len(samples)<50:return None,dict(status='insufficient_floor_samples')
 step=.015;lo=samples[:,[0,2]].min(0);ij=np.rint((samples[:,[0,2]]-lo)/step).astype(int);shape=ij.max(0)+1
 sums=np.zeros((*shape,3));count=np.zeros(shape);np.add.at(sums,(ij[:,0],ij[:,1]),colors);np.add.at(count,(ij[:,0],ij[:,1]),1)
 valid=count>0;rgb=sums/np.maximum(count[...,None],1);nearest=distance_transform_edt(~valid,return_distances=False,return_indices=True);filled=rgb[tuple(nearest)]
 clean=binary_closing(valid,iterations=2);distance=distance_transform_edt(clean);center=np.array(np.unravel_index(np.argmax(distance),shape));radius=max(2,int(distance.max()/np.sqrt(2)))
 low=np.maximum(center-radius,0);high=np.minimum(center+radius+1,shape);tile=filled[low[0]:high[0],low[1]:high[1]]
 # Separate broad source illumination before repeating the floor material.
 # Otherwise the same photographic shadow repeats once per tile.
 illumination=gaussian_filter(tile,sigma=(max(2,tile.shape[0]/4),max(2,tile.shape[1]/4),0),mode='reflect')
 material=tile/np.maximum(illumination,24)*np.median(colors,axis=0)
 coord=np.floor((points[:,[0,2]]-lo)/step).astype(int)-low
 # Mirrored repeats meet continuously at the tile boundary.
 for axis in (0,1):
  size=tile.shape[axis];q=np.mod(coord[:,axis],size*2);coord[:,axis]=np.where(q<size,q,size*2-1-q)
 lighting=planar_color(points,samples,colors,[0,2],np.median(colors,axis=0))
 result=material[coord[:,0],coord[:,1]]*lighting/np.maximum(np.median(colors,axis=0),24)
 return np.clip(result,0,255),dict(illumination_repetition_removed=True,status='rectified_source_floor_tile',patch_world_size=(np.array(tile.shape[:2])*step).tolist(),source_samples=len(samples))


def complete(surface,source,out,layout,owners,renderer,initial):
 source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True);masks=out/'architecture_masks';masks.mkdir(exist_ok=True)
 from worldgs.mask_handoff import file_sha,architecture_references
 roots=[source]
 snapshot=source/'source_snapshot.json'
 if snapshot.exists():roots.append(Path(json.loads(snapshot.read_text())['source']))
 cached=json.loads((masks/'mask_report.json').read_text()) if (masks/'mask_report.json').exists() else {}
 if cached.get('_source_sha256')!=file_sha(source/'source_front.png') or cached.get('_handoff_version')!=1:
  request=dict(root=str(Path(__file__).resolve().parent.parent/'backends/runtime'),image=str(source/'source_front.png'),output=str(masks),confidence=.2,device='cuda',existing_masks=architecture_references(roots,source/'source_front.png'));path=out/'architecture_mask_job.json';path.write_text(json.dumps(request));python=os.environ.get('WORLDGS_SAM3_PYTHON',str(Path.home()/'miniforge/envs/worldmesh-sam3/bin/python'))
  subprocess.run([python,str(Path(__file__).resolve().parent.parent/'worldgs/architecture_masks_worker.py'),str(path)],check=True)
 image=np.asarray(Image.open(source/'source_front.png').convert('RGB'));K=np.array(initial['K']);pose=np.array(initial['transform_matrix']);hit=renderer.render(K,pose,image.shape[0]);valid=hit['faces']>=0;owner_image=np.full(valid.shape,-1,int);owner_image[valid]=owners[hit['faces'][valid]]
 roots=[source]
 snapshot=source/'source_snapshot.json'
 if snapshot.exists():roots.append(Path(json.loads(snapshot.read_text())['source']))
 maskroot=next((p for p in roots if (p/'assets').exists()),None)
 object_union=np.zeros(valid.shape,bool)
 if maskroot is not None:
  for file in (maskroot/'assets').glob('*/full_scene_mask.png'):object_union |= np.asarray(Image.open(file))>127
 other_architecture=np.zeros(valid.shape,bool)
 for label in ('wall','ceiling','window'):other_architecture |= np.asarray(Image.open(masks/(label+'.png')))>127
 xyz=texel_positions(surface);face_for_texel=np.repeat(np.arange(len(owners)),surface.resolution.astype(np.int64)**2);component_for_texel=owners[face_for_texel];reports=[]
 for group,component in enumerate(layout['components']):
  name=component['name'];selected=np.flatnonzero(component_for_texel==group);faces=np.flatnonzero(owners==group);base=surface.rgb[selected].copy();part=trimesh.load(source/'meshes'/(name+'.glb'),force='mesh',process=False)
  mapping=np.full(len(owners),-1,int);mapping[faces]=np.arange(len(faces));uv=sample_uv(part,(mapping[face_for_texel[selected]],xyz[selected]),surface.mesh.triangles[faces])
  if uv is not None:base=uv.copy()
  region=None;role='object_uv'
  if name.startswith('room_'):
   role='floor' if name=='room_1_1' else 'ceiling' if name=='room_1_0' else 'wall'
   region=np.asarray(Image.open(masks/(role+'.png')))>127
   if role=='floor' and not region.any():
    region=~(object_union|other_architecture)
    report_floor_method='mesh_floor_with_observed_object_and_other_architecture_exclusion'
   else:report_floor_method='semantic_mask'
  elif maskroot is not None and (maskroot/'assets'/name/'full_scene_mask.png').exists():region=np.asarray(Image.open(maskroot/'assets'/name/'full_scene_mask.png'))>127
  if region is None:region=np.zeros(valid.shape,bool)
  from .observed_detail_v2 import unambiguous_region
  region=unambiguous_region(region,role,object_union,other_architecture)
  region=binary_erosion(region,iterations=2)&(owner_image==group)
  samples=hit['xyz'][region];colors=image[region].astype(float);report=dict(component=name,role=role,source_pixels=int(region.sum()),uv_restored=uv is not None)
  if role=='floor':
   rgb,tile_report=floor_tile(xyz[selected],samples,colors);report.update(tile_report);report['mask_method']=report_floor_method
   if rgb is not None:base=rgb
  elif role in ('wall','ceiling'):
   fullmask=np.asarray(Image.open(masks/(role+'.png')))>127;fallback=np.median(image[fullmask],axis=0) if fullmask.any() else np.median(base,axis=0)
   axes=[0,2] if role=='ceiling' else [2,1] if name.startswith('room_0') else [0,1]
   base=planar_color(xyz[selected],samples,colors,axes,fallback);report['completion']='shared_planar_material_and_low_frequency_light'
  elif len(samples)>30:
   # Transfer broad appearance only. No source pixels are painted over another
   # surface; mesh UV detail is retained on front and hidden parts alike.
   keys=surface.indices(hit['faces'][region],samples);baseline=surface.rgb[keys].astype(float)
   # Use restored UV values corresponding to those same texels.
   local=np.searchsorted(selected,keys);baseline=base[local].astype(float)
   gain=np.clip(np.median((colors+16)/(baseline+16),axis=0),.6,1.6);base=base*gain;report['color_gain']=gain.tolist()
  from .observed_detail_v2 import preserve
  base,detail=preserve(surface,selected,base,hit,region,image,pose)
  report.update(detail)
  surface.rgb[selected]=np.uint8(np.clip(base,0,255));reports.append(report)
 # The field is completed from shared materials, not independent proposals.
 surface.score[:]=0;surface.locked[:]=False
 (out/'appearance_completion.json').write_text(json.dumps(dict(policy='coherent_reference_v4_observed_detail',components=reports,independent_proposal_colors_used=False,geometry_modified=False,limitations=['Room lighting is a low-frequency baked approximation','Hidden object detail comes from the original reconstructed UV mesh, not new geometric evidence','Floor texture repeats a rectified source patch','Incorrect mesh shape or UVs are not repaired']),indent=2))
 return reports
