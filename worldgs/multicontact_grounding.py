"""Measured/prior support planes, rigid support groups and source-layout guards."""
import json,time
from pathlib import Path
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import binary_erosion,binary_dilation
from scipy.optimize import least_squares


def align_normals(source,target):
 a=np.asarray(source,float);a/=np.linalg.norm(a);b=np.asarray(target,float);b/=np.linalg.norm(b)
 v=np.cross(a,b);c=float(np.clip(a@b,-1,1))
 if c<-.999999:
  axis=np.cross(a,np.eye(3)[np.argmin(abs(a))]);axis/=np.linalg.norm(axis)
  return 2*np.outer(axis,axis)-np.eye(3)
 K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
 return np.eye(3)+K+K@K/max(1+c,1e-12)


def contacts(mesh):
 m=mesh.copy();m.merge_vertices(merge_tex=True,merge_norm=True);height=float(m.extents[1]);band=max(height*.2,1e-5)
 selected=m.vertices[:,1]>=m.bounds[1,1]-band;ids=np.flatnonzero(selected)
 mapping=np.full(len(m.vertices),-1,int);mapping[ids]=np.arange(len(ids));edges=m.edges_unique;edges=edges[selected[edges].all(1)];edges=mapping[edges]
 graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(ids),len(ids)))
 n,labels=connected_components(graph,directed=False);points=[];weights=[]
 for i in range(n):
  p=m.vertices[ids[labels==i]]
  if len(p)<4:continue
  bottom=p[p[:,1]>=p[:,1].max()-max(height*.002,1e-5)]
  points.append(bottom.mean(0));weights.append(len(p))
 method='disconnected_basal_regions'
 if len(points)<3:
  # Continuous flat bases are estimated from downward-facing lower surfaces.
  good=(m.face_normals[:,1]>.7)&(m.triangles_center[:,1]>=m.bounds[1,1]-band)
  triangles=m.triangles[good];area=m.area_faces[good]
  if not len(triangles):return dict(confident=False,reason='insufficient_independent_contact_regions',points=np.asarray(points).reshape(-1,3).tolist())
  keep=np.argsort(-area)[:96];points=np.unique(triangles[keep].reshape(-1,3),axis=0).tolist();weights=area[keep].tolist();method='downward_surface_patches'
 points=np.asarray(points,float);xz=points[:,[0,2]];spread=np.linalg.svd(xz-xz.mean(0),compute_uv=False)
 if len(spread)<2 or spread[1]<max(spread[0]*.03,1e-5):return dict(confident=False,reason='contact_points_collinear',points=points.tolist())
 A=np.c_[xz,np.ones(len(xz))];coef=np.linalg.lstsq(A,points[:,1],rcond=None)[0];residual=points[:,1]-A@coef;rmse=float(np.sqrt(np.mean(residual**2)))
 normal=np.array([-coef[0],1.,-coef[1]]);normal/=np.linalg.norm(normal);tilt=float(np.rad2deg(np.arccos(np.clip(normal[1],-1,1))))
 threshold=max(1e-4,height*.005)
 return dict(confident=bool(rmse<=threshold and tilt<=30),reason='supported_plane' if rmse<=threshold and tilt<=30 else 'noncoplanar_or_ambiguous_base',method=method,points=points.tolist(),normal=normal.tolist(),rmse=rmse,noise_tolerance=threshold,tilt_degrees=tilt)


def plane_gaps(contact,normal,offset):
 p=np.asarray(contact.get('points',[]),float).reshape(-1,3)
 return (float(offset)-p@np.asarray(normal)).tolist() if len(p) else []


def support_group(objects,root):
 group={root}
 while True:
  children={k for k,o in objects.items() if o.get('support') in group and o.get('placement_spec',{}).get('basis')=='support_surface' and o.get('support_observation',{}).get('resolution_status')!='unresolved_geometry'}
  if children<=group:return group
  group|=children


def support_plane(parent,contact,current_level):
 from trimesh.ray.ray_pyembree import RayMeshIntersector
 p=np.asarray(contact['points']);origins=p.copy();origins[:,1]=parent.bounds[0,1]-.1
 hits,ids,faces=RayMeshIntersector(parent).intersects_location(origins,np.tile([0.,1.,0.],(len(p),1)),multiple_hits=True)
 keep=parent.face_normals[faces,1]<-.5;hits,ids,faces=hits[keep],ids[keep],faces[keep]
 selected=[]
 for index in np.unique(ids):
  options=np.flatnonzero(ids==index);selected.append(options[np.argmin(abs(hits[options,1]-current_level))])
 if len(selected)<max(3,int(np.ceil(len(p)*.95))):return None
 hits,faces=hits[selected],faces[selected];normal=-np.mean(parent.face_normals[faces],axis=0);normal/=np.linalg.norm(normal);offset=float(np.median(hits@normal));noise=float(np.max(abs(hits@normal-offset)))
 if noise>max(parent.extents[1]*.005,1e-4):return None
 return dict(normal=normal,offset=offset,source='actual_parent_mesh_rays',noise=noise)


class Observation:
 def __init__(self,plan,folder,names):
  from PIL import Image
  from .front_alignment import source_mask
  self.names=names;self.size=Image.open(Path(folder)/'source_front.png').size;self.K=np.asarray(plan['reference_intrinsics']);self.pose=np.asarray(plan['front_alignment']['camera_to_world'])
  self.targets={o['id']:source_mask(Path(folder),o,self.size) for o in plan['objects'] if o.get('evidence')=='front'}
  y,x=np.indices((self.size[1],self.size[0]));self.directions=(np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(self.K).T@self.pose[:3,:3].T).reshape(-1,3);self.origin=np.tile(self.pose[:3,3],(len(self.directions),1));self.uncertainty=max(1.,max(self.size)*.004)
 def project(self,xyz):
  p=(xyz-self.pose[:3,3])@self.pose[:3,:3];q=p@self.K.T;return q[:,:2]/np.maximum(p[:,2:],.03)
 def measure(self,meshes):
  from trimesh.ray.ray_pyembree import RayMeshIntersector
  parts=[meshes[k] for k in self.names];owner=np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts]);m=trimesh.util.concatenate(parts)
  xyz,rays,faces=RayMeshIntersector(m).intersects_location(self.origin,self.directions,multiple_hits=False);visible=np.full(len(self.directions),-1,int);visible[rays]=owner[faces];visible=visible.reshape(self.size[1],self.size[0]);metrics={}
  for k,target in self.targets.items():
   predicted=visible==self.names.index(k);union=int((predicted|target).sum());p=np.argwhere(predicted);t=np.argwhere(target)
   def box(a):return np.r_[a.min(0)[::-1],a.max(0)[::-1]] if len(a) else np.full(4,np.nan)
   center_error=float(np.linalg.norm(p.mean(0)-t.mean(0))) if len(p) and len(t) else np.inf
   box_error=float(np.nanmean(abs(box(p)-box(t)))) if len(p) and len(t) else np.inf
   ambiguous=binary_dilation(target,iterations=2)^binary_erosion(target,iterations=2)
   metrics[k]=dict(iou=float((predicted&target).sum()/max(union,1)),center_error=center_error,box_error=box_error,iou_uncertainty=min(.08,float(ambiguous.sum()/max(union,1))*.25))
  return dict(owner=visible,metrics=metrics,xyz=xyz,hit_owners=owner[faces])
 def guard(self,before,after):
  for k,target in self.targets.items():
   a,b=before['metrics'][k],after['metrics'][k]
   if not np.isfinite(a['center_error']) and np.isfinite(b['center_error']):
    y,x=np.where(target);radius=float(np.linalg.norm([np.ptp(x),np.ptp(y)])/2)+self.uncertainty
    if b['center_error']>radius:return False,'new_visibility_outside_observed_location'
   if b['center_error']>a['center_error']+self.uncertainty:return False,'projected_center'
   if b['box_error']>a['box_error']+self.uncertainty:return False,'projected_size'
   if b['iou']<a['iou']-a['iou_uncertainty']:return False,'visible_shape'
   core=binary_erosion(target&(before['owner']==self.names.index(k)),iterations=2)
   if np.any(core&(after['owner']!=self.names.index(k))):return False,'protected_visible_core'
  return True,'source_layout_preserved'


def refine(plan,placed,background,folder,budget_seconds=150):
 from .mesh_interference import CollisionState
 folder=Path(folder);objects={o['id']:o for o in plan['objects']};state=CollisionState(dict(background,**placed));transforms={k:np.eye(4) for k in state.meshes};meshes=state.placed();observation=Observation(plan,folder,list(meshes));base=observation.measure(meshes);current=base
 def events(rows):return {tuple(sorted([r['a'],r['b']])) for r in rows if r['correction_candidate']}
 allowed=events(state.inspect(plan,details=False));rows=[];deadline=time.monotonic()+budget_seconds;half=np.asarray(plan['room']['size'])/2
 ordered=[];pending=set(objects)
 while pending:
  ready=sorted(k for k in pending if objects[k].get('support') not in pending)
  if not ready:raise ValueError('Cyclic contact support graph')
  ordered+=ready;pending-=set(ready)
 for root in ordered:
  obj=objects[root];parent=obj.get('support','floor');basis=obj.get('placement_spec',{}).get('basis');report=dict(id=root,support=parent,basis=basis,accepted=False)
  if time.monotonic()>=deadline:report['reason']='contact_search_budget';rows.append(report);continue
  if basis not in ('floor_contact','support_surface') or obj.get('support_observation',{}).get('resolution_status')=='unresolved_geometry':report['reason']='support_not_established';rows.append(report);continue
  group=support_group(objects,root)
  if any(objects[k].get('placement_spec',{}).get('numeric_locked') for k in group):report['reason']='explicit_numeric_lock';rows.append(report);continue
  contact=contacts(meshes[root]);report['before']=contact
  if not contact['confident']:report['reason']=contact['reason'];rows.append(report);continue
  if parent=='floor':plane=dict(normal=np.array([0.,1.,0.]),offset=float(half[1]),source='canonical_room_floor')
  elif parent in placed:plane=support_plane(meshes[parent],contact,meshes[root].bounds[1,1])
  else:plane=None
  if plane is None:report['reason']='support_plane_unobservable';rows.append(report);continue
  n=np.asarray(plane['normal']);d=float(plane['offset']);report['support_plane']=dict(normal=n.tolist(),offset=d,source=plane['source']);before_gap=plane_gaps(contact,n,d);report['before_gaps']=before_gap
  R=align_normals(contact['normal'],n);pivot=np.mean(contact['points'],axis=0);T=np.eye(4);T[:3,:3]=R;T[:3,3]=pivot-R@pivot
  rotated=trimesh.transform_points(meshes[root].vertices,T);T[:3,3]+=n*(d-float(np.max(rotated@n)))
  points=[]
  for k in group:
   visible=current['xyz'][current['hit_owners']==observation.names.index(k)]
   if len(visible):points.append(visible[np.linspace(0,len(visible)-1,min(60,len(visible))).astype(int)])
  points=np.concatenate(points) if points else np.empty((0,3));original_uv=observation.project(points) if len(points) else np.empty((0,2));limit=.05*float(np.linalg.norm(meshes[root].extents[[0,2]]))
  tangents=np.array([[1.,0,0],[0,0,1.]])
  if abs(n[1])>1e-6:tangents[:,1]=-tangents@n/n[1]
  fitted=np.zeros(2)
  if len(points):
   moved=trimesh.transform_points(points,T)
   def residual(delta):return np.r_[(observation.project(moved+delta@tangents)-original_uv).ravel()/max(1,max(observation.size)),.05*delta/max(limit,1e-5)]
   fitted=least_squares(residual,[0.,0.],bounds=(-limit,limit),max_nfev=30).x
  options=[fitted,np.zeros(2),fitted*.5]
  best=None;rejected=[]
  for delta in options:
   trial={k:v.copy() for k,v in transforms.items()};candidate_T=T.copy();candidate_T[:3,3]+=delta@tangents
   for k in group:trial[k]=candidate_T@transforms[k]
   state.set(trial);candidate=state.placed()
   if any(np.any(candidate[k].bounds[0]<-half-1e-5) or np.any(candidate[k].bounds[1]>half+1e-5) for k in group):rejected.append('room_bounds');continue
   after_contact=contacts(candidate[root]);after_gap=plane_gaps(after_contact,n,d)
   if not after_contact['confident'] or not after_gap:rejected.append('contact_unobservable_after_motion');continue
   if max(abs(np.asarray(after_gap)))>=max(abs(np.asarray(before_gap)))-1e-5:rejected.append('contact_not_improved');continue
   if not events(state.inspect(plan,details=False))<=allowed:rejected.append('new_interference');continue
   measured=observation.measure(candidate);passed,reason=observation.guard(base,measured)
   if not passed:rejected.append(reason);continue
   score=max(abs(np.asarray(after_gap)))+float(np.linalg.norm(delta))*.01
   if best is None or score<best[0]:best=(score,trial,candidate,measured,after_contact,after_gap,candidate_T)
  report['rejected']=rejected
  if best:
   _,transforms,meshes,current,after_contact,after_gap,T=best;report.update(accepted=True,reason='multiple_contact_improved_with_layout_guard',after=after_contact,after_gaps=after_gap,group=sorted(group),transform=T.tolist())
  else:report['reason']='no_physically_and_visually_consistent_candidate'
  rows.append(report)
 state.set(transforms)
 for k,m in placed.items():
  faces=m.faces.copy();edge_lengths=m.edges_unique_length.copy();m.apply_transform(transforms[k]);assert np.array_equal(faces,m.faces) and np.allclose(edge_lengths,m.edges_unique_length,atol=1e-8,rtol=1e-8)
  objects[k]['position']=m.bounds.mean(0)[[0,2]].tolist();objects[k]['bottom_y']=float(m.bounds[1,1]);objects[k]['realized_dimensions']=m.extents.tolist();objects[k]['contact_pose_transform']=transforms[k].tolist()
 final=[]
 for k,obj in objects.items():
  c=contacts(placed[k]);entry=dict(id=k,contact=c)
  if obj.get('placement_spec',{}).get('basis')=='floor_contact':entry['floor_gaps']=plane_gaps(c,[0,1,0],half[1])
  final.append(entry)
 result=dict(version=1,method='shared_gravity_and_rigid_multicontact_support_graph',objects=rows,final=final,source_before=base['metrics'],source_after=current['metrics'],source_pixel_uncertainty=observation.uncertainty,camera_unchanged=True,room_unchanged=True,rigid_meshes=True,remaining_interference=list(map(list,events(state.inspect(plan,details=False)))),budget_exhausted=time.monotonic()>=deadline,unresolved_policy='retain image anchor and report uncertainty; no shape warp or forced furniture spreading')
 def finite(value):
  if isinstance(value,dict):return {k:finite(v) for k,v in value.items()}
  if isinstance(value,list):return [finite(v) for v in value]
  if isinstance(value,float) and not np.isfinite(value):return None
  return value
 result=finite(result)
 (folder/'multicontact_grounding.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
