"""Bounded rigid group search: source ownership improves without new contacts."""
import json,time
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image

def acceptable(before,after):
    a=np.asarray(list(before.values()));b=np.asarray([after[k] for k in before])
    return bool(len(a) and np.all(b+1e-12>=a) and b.mean()>a.mean()+1e-8)

def repair_legacy(plan,placed,background,folder,budget_seconds=60):
    from .rigid_interference import descendants
    from .mesh_interference import CollisionState
    from .front_alignment import source_mask
    from .mesh_scene import look_at
    from .learned_scene import contact_height
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    folder=Path(folder);objects={o['id']:o for o in plan['objects']}
    width,height=Image.open(folder/'source_front.png').size
    targets={k:source_mask(folder,o,(width,height)) for k,o in objects.items() if o.get('evidence')=='front'}
    K=np.asarray(plan['reference_intrinsics']);camera=plan['reference_camera'];pose=look_at(camera['eye'],camera['target'])
    yy,xx=np.indices((height,width));directions=(np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(K).T@pose[:3,:3].T).reshape(-1,3)
    origin=np.tile(pose[:3,3],(len(directions),1));names=list(background)+list(placed)
    def scores(meshes):
        parts=[meshes[n] for n in names];owner=np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts]);mesh=trimesh.util.concatenate(parts)
        locations,ids,faces=RayMeshIntersector(mesh).intersects_location(origin,directions,multiple_hits=False)
        valid=((locations-pose[:3,3])@pose[:3,:3])[:,2]>.03
        visible=np.full(height*width,-1,int);visible[ids[valid]]=owner[faces[valid]];visible=visible.reshape(height,width)
        return {k:float(((visible==names.index(k)) & t).sum()/max(1,((visible==names.index(k)) | t).sum())) for k,t in targets.items()}
    state=CollisionState(dict(background,**placed));transforms={k:np.eye(4) for k in state.meshes}
    current=state.placed();before=best=scores(current);initial_events=state.inspect(plan,details=False)
    def events(rows):return {tuple(sorted([r['a'],r['b']])) for r in rows if r['correction_candidate']}
    allowed=events(initial_events);moves=[];rejected={};deadline=time.monotonic()+budget_seconds
    def reject(reason):rejected[reason]=rejected.get(reason,0)+1
    w,h,d=plan['room']['size'];limit=.02*min(w,d)
    for step in [limit/2,limit/4]:
        for root in sorted(targets,key=best.get):
            if time.monotonic()>deadline:break
            obj=objects[root]
            # Wall/ceiling anchors stay fixed; descendants move with their support.
            if obj.get('support','floor')!='floor':continue
            if obj.get('placement_spec',{}).get('basis') in ('wall_contact','ceiling_contact'):continue
            group=descendants(objects,root)
            if any(objects[k].get('placement_spec',{}).get('numeric_locked') for k in group):continue
            for delta in [[step,0,0],[-step,0,0],[0,0,step],[0,0,-step]]:
                if time.monotonic()>deadline:break
                trial={k:v.copy() for k,v in transforms.items()}
                for k in group:trial[k][:3,3]+=delta
                if any(np.linalg.norm(trial[k][:3,3])>limit for k in group):continue
                state.set(trial);meshes=state.placed()
                if any(np.any(meshes[k].bounds[0][[0,2]]<[-w/2,-d/2]) or np.any(meshes[k].bounds[1][[0,2]]>[w/2,d/2]) for k in group):reject('room_bounds');continue
                after=scores(meshes)
                if not acceptable(best,after):reject('source_owner_not_improved_without_regression');continue
                if not events(state.inspect(plan,details=False))<=allowed:reject('new_surface_event');continue
                supported=True
                for k,o in objects.items():
                    parent=o.get('support','floor')
                    if parent not in placed:continue
                    try:
                        level=contact_height(meshes[parent],meshes[k],target_height=meshes[k].bounds[1,1] if o.get('support_observation') else None)
                        if abs(level-meshes[k].bounds[1,1])>1e-5:supported=False
                    except ValueError:supported=False
                if not supported:reject('support_contact');continue
                transforms=trial;current=meshes;best=after
                moves.append(dict(root=root,group=sorted(group),translation=delta));break
    for k,mesh in placed.items():
        mesh.apply_transform(transforms[k]);objects[k]['position']=mesh.bounds.mean(0)[[0,2]].tolist()
    report=dict(version=1,before_iou=before,after_iou=best,moves=moves,rejected=rejected,translation_limit=limit,
                source_layout_guard='every observed object IoU nondecreasing at original resolution',
                scale_rotation_shape_unchanged=True,unresolved=[k for k,v in best.items() if v<1],
                limitation='Bounded local search cannot guarantee correct hidden geometry or eliminate all intersections')
    (folder/'occlusion_repair.json').write_text(json.dumps(report,indent=2));return report


def repair(plan,placed,background,folder,budget_seconds=90):
    from .joint_visibility_v2 import repair as joint_repair
    return joint_repair(plan,placed,background,folder,budget_seconds)
