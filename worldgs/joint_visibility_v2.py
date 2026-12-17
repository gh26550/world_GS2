"""Source-anchored block search on the support graph, evaluated as one scene."""
import json,time
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image

def pareto_improves(before,after):
 return bool(before and all(after[k]+1e-12>=v for k,v in before.items()) and sum(after.values())>sum(before.values())+1e-8)

def motion(center,delta,scale=1.,yaw=0.):
 matrix=trimesh.transformations.rotation_matrix(np.deg2rad(yaw),[0,1,0]);matrix[:3,:3]*=scale
 matrix[:3,3]=np.asarray(center)+delta-matrix[:3,:3]@np.asarray(center)
 return matrix

def repair(plan,placed,background,folder,budget_seconds=90):
 from .rigid_interference import descendants
 from .mesh_interference import CollisionState
 from .support_reassessment import SourceAgreement
 from .learned_scene import contact_height
 folder=Path(folder);objects={o['id']:o for o in plan['objects']};meshes=dict(background,**placed)
 agreement=SourceAgreement(plan,folder,meshes);before,_,_=agreement.score(meshes);best=before.copy()
 initial={k:m.copy() for k,m in placed.items()};total={k:np.eye(4) for k in placed};scales={k:1. for k in placed};angles={k:0. for k in placed}
 state=CollisionState(meshes);transforms={k:np.eye(4) for k in meshes}
 def events(rows):return {tuple(sorted([r['a'],r['b']])) for r in rows if r['correction_candidate']}
 allowed=events(state.inspect(plan,details=False));moves=[];rejected={};deadline=time.monotonic()+budget_seconds
 def reject(reason):rejected[reason]=rejected.get(reason,0)+1
 room=np.asarray(plan['room']['size']);limit=.02*min(room[[0,2]])
 for iteration in range(2):
  for root in sorted(best,key=best.get):
   if time.monotonic()>=deadline:break
   obj=objects[root];parent=obj.get('support','floor');group=descendants(objects,root)
   if any(objects[k].get('placement_spec',{}).get('numeric_locked') for k in group):continue
   if parent not in placed and (parent!='floor' or obj.get('placement_spec',{}).get('basis') in ('wall_contact','ceiling_contact','image_anchor')):continue
   center=meshes[root].bounds.mean(0);step=(min(np.linalg.norm(meshes[parent].extents[[0,2]])*.05,limit) if parent in placed else limit/2)/(iteration+1)
   options=[(np.asarray(d),1.,0.) for d in [[step,0,0],[-step,0,0],[0,0,step],[0,0,-step]]]
   if parent in placed:
    if not any(objects[k].get('size_locked') for k in group):
     options=[(np.zeros(3),s,0.) for s in [.8,.6,1.2]]+options
    options += [(np.zeros(3),1.,a) for a in [-15.,15.,-45.,45.]]
   for delta,scale,yaw in options:
    if time.monotonic()>=deadline:break
    if any(not .5<=scales[k]*scale<=1.5 for k in group):continue
    trial={k:v.copy() for k,v in transforms.items()};T=motion(center,delta,scale,yaw)
    for k in group:trial[k]=T@transforms[k]
    state.set(trial);candidate=state.placed()
    if parent in placed:
     try:level=contact_height(candidate[parent],candidate[root],target_height=meshes[root].bounds[1,1] if obj.get('support_observation') else None)
     except ValueError:reject('parent_contact');continue
     offset=level-candidate[root].bounds[1,1];vertical=np.eye(4);vertical[1,3]=offset
     for k in group:trial[k]=vertical@trial[k]
     state.set(trial);candidate=state.placed()
    elif any(np.linalg.norm(candidate[k].bounds.mean(0)-initial[k].bounds.mean(0))>limit for k in group):continue
    if any(np.any(candidate[k].bounds[0][[0,2]] < -room[[0,2]]/2) or np.any(candidate[k].bounds[1][[0,2]] > room[[0,2]]/2) for k in group):reject('room_bounds');continue
    new,_,_=agreement.score(candidate)
    if not pareto_improves(best,new):reject('global_visible_owner_regression_or_no_gain');continue
    if not events(state.inspect(plan,details=False))<=allowed:reject('new_interference');continue
    supported=True
    for k in group:
     p=objects[k].get('support','floor')
     if p not in placed:continue
     try:
      level=contact_height(candidate[p],candidate[k],target_height=candidate[k].bounds[1,1] if objects[k].get('support_observation') else None)
      if abs(level-candidate[k].bounds[1,1])>1e-5:supported=False
     except ValueError:supported=False
    if not supported:reject('descendant_support_contact');continue
    transforms=trial;meshes=candidate;best=new
    for k in group:scales[k]*=scale;angles[k]+=yaw
    moves.append(dict(root=root,group=sorted(group),scale=scale,yaw_degrees=yaw,translation=delta.tolist(),parent=parent));break
 state.set(transforms)
 for k,m in placed.items():
  m.apply_transform(transforms[k]);o=objects[k];o['position']=m.bounds.mean(0)[[0,2]].tolist();o['bottom_y']=float(m.bounds[1,1]);o['yaw']+=angles[k]
  o['dimensions']=(np.asarray(o['dimensions'])*scales[k]).tolist();o['realized_dimensions']=m.extents.tolist()
 report=dict(version=2,method='support_graph_blocks_global_visible_ownership',before_iou=before,after_iou=best,moves=moves,rejected=rejected,camera_fixed=True,anisotropic_deformation=False,shape_and_size_preserved=all(abs(s-1)<1e-12 for s in scales.values()),source_layout_guard='all observed full-resolution visible IoUs nondecreasing',remaining_interference=list(map(list,events(state.inspect(plan,details=False)))),budget_exhausted=time.monotonic()>=deadline,semantic_gate=False)
 (folder/'occlusion_repair.json').write_text(json.dumps(report,indent=2));return report
