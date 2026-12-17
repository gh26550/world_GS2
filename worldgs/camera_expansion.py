"""Add novel collision-free views when confirmed teacher count is insufficient."""
import hashlib,json
import numpy as np
from scipy.stats import qmc
from .mesh_scene import look_at
from .geometry import intrinsics
from .room_cameras import safe_eye


def additional_count(accepted,target,attempted,cap=128):
    if accepted>=target:return 0
    rate=max(.1,(accepted-1)/max(1,attempted))
    return int(min(cap,max(32,np.ceil((target-accepted)/rate*1.15))))


def distinct_pose(pose,existing,min_distance=.15,min_degrees=8):
    eye=pose[:3,3];forward=pose[:3,2]
    return not any(np.linalg.norm(eye-old[:3,3])<min_distance and forward@old[:3,2]>np.cos(np.deg2rad(min_degrees)) for old in existing)


def expansion_candidates(layout,size,existing,round_id,count):
    room=layout['shapes'][0];shapes=layout['shapes'][1:]
    lo,hi=np.asarray(room['min']),np.asarray(room['max']);floor=hi[1]
    furniture=[c for c in layout['components'] if c.get('material')=='generated_asset']
    poses=[np.asarray(f['transform_matrix']) for f in existing];rows=[]
    targets=[(np.asarray(c['bounds']).mean(0),[c['name']],'object_quality') for c in furniture]
    for i,a in enumerate(furniture):
        for b in furniture[i+1:]:
            targets.append(((np.asarray(a['bounds']).mean(0)+np.asarray(b['bounds']).mean(0))/2,[a['name'],b['name']],'relation_quality'))
    targets.append(((lo+hi)/2,[],'context_expansion'))
    sampler=qmc.Halton(3,scramble=True,seed=7341+round_id)
    for j,u in enumerate(sampler.random(max(512,count*40))):
        eye=lo+.25+u*(hi-lo-.5)
        eye[1]=np.clip(floor-(.65+u[1]*1.7),lo[1]+.25,hi[1]-.25)
        if not safe_eye(eye,room,shapes,margin=.18):continue
        target,focus,kind=targets[j%len(targets)]
        if np.linalg.norm(target-eye)<.7:continue
        pose=look_at(eye,target)
        if not distinct_pose(pose,poses):continue
        fov=[60,65,70][j%3];K=intrinsics(size,fov).tolist()
        digest=hashlib.sha256(json.dumps([np.round(pose,6).tolist(),K]).encode()).hexdigest()[:12]
        name='expand_'+str(round_id).zfill(2)+'_'+digest
        rows.append(dict(id=name,file_path=name+'.png',target=kind,camera_kind=kind,
            focus_objects=focus,K=K,transform_matrix=pose.tolist(),split='view',
            height_above_floor=float(floor-eye[1]),expansion_round=round_id))
        poses.append(pose)
        if len(rows)>=count:break
    return rows
