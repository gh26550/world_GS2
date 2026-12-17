"""Bounded rigid correction using visible masks, before expensive references."""
import json
from pathlib import Path
import numpy as np
import trimesh
from threadpoolctl import threadpool_limits
from .front_alignment import source_mask,projection


def optimize_visible_pose(mesh,others,target,K,pose,room_size,locked=False):
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    center=mesh.bounds.mean(0);vertices=mesh.vertices-center
    h,w=target.shape;size=np.array([w,h]);other_rays=RayMeshIntersector(others)
    span=max(mesh.extents[[0,2]]);best=np.zeros(4)
    def candidate(values):
        transformed=mesh.copy();transformed.apply_translation(-center)
        transformed.apply_scale(np.exp(values[2]));transformed.apply_transform(trimesh.transformations.rotation_matrix(values[3],[0,1,0]))
        transformed.apply_translation([center[0]+values[0],room_size[1]/2-transformed.bounds[1,1],center[2]+values[1]])
        return transformed
    def evaluate(values):
        if abs(values[0])>span*.5 or abs(values[1])>span*.5 or abs(values[2])>np.log(1.3) or abs(values[3])>np.pi/2:return -1.
        if locked and abs(values[2])>1e-9:return -1.
        probe=candidate(values)
        if (probe.bounds[0]<-np.asarray(room_size)/2-.001).any() or (probe.bounds[1]>np.asarray(room_size)/2+.001).any():return -1.
        box,z=projection(probe.vertices,K,pose,size)
        if z.min()<=.03:return -1.
        yy,xx=np.where(target)
        lo=np.maximum(np.floor(np.minimum(box[:2]*size,[xx.min(),yy.min()]))-2,0).astype(int)
        hi=np.minimum(np.ceil(np.maximum(box[2:]*size,[xx.max()+1,yy.max()+1]))+2,size).astype(int)
        if (hi<=lo).any():return 0.
        gy,gx=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
        directions=np.stack([gx.ravel(),gy.ravel(),np.ones(gx.size)],-1)@np.linalg.inv(K).T@pose[:3,:3].T
        origins=np.tile(pose[:3,3],(len(directions),1))
        hits,ids,_=RayMeshIntersector(probe).intersects_location(origins,directions,multiple_hits=False)
        predicted=np.zeros(gx.size,bool)
        if len(ids):
            other_hits,other_ids,_=other_rays.intersects_location(origins[ids],directions[ids],multiple_hits=False)
            distance=np.full(len(ids),np.inf);distance[other_ids]=np.linalg.norm(other_hits-pose[:3,3],axis=1)
            predicted[ids]=np.linalg.norm(hits-pose[:3,3],axis=1)<=distance+1e-5
        goal=target[lo[1]:hi[1],lo[0]:hi[0]].ravel()
        return float(np.count_nonzero(predicted&goal)/max(1,np.count_nonzero(predicted|goal)))
    with threadpool_limits(limits=1):
        initial=evaluate(best);score=initial
        for fraction,angle in [(.15,30),(.08,15),(.04,7.5),(.02,3.75)]:
            for _ in range(2):
                changed=False
                for axis,step in enumerate([span*fraction,span*fraction,fraction*.7,np.deg2rad(angle)]):
                    if axis==2 and locked:continue
                    local=best.copy();local_score=score
                    for sign in [-1,1]:
                        trial=best.copy();trial[axis]+=sign*step;value=evaluate(trial)
                        if value>local_score+1e-6:local,local_score=trial,value
                    if local_score>score+1e-6:best,score=local,local_score;changed=True
                if not changed:break
    return candidate(best),dict(before_iou=initial,after_iou=score,translation_xz=best[:2].tolist(),uniform_scale=float(np.exp(best[2])),yaw_delta_degrees=float(np.rad2deg(best[3])))


def repair_scene(plan,folder,audit):
    folder=Path(folder);layout=json.loads((folder/'layout.json').read_text());components=layout['components']
    meshes=[trimesh.load(folder/'meshes'/(c['name']+'.glb'),force='mesh') for c in components]
    by_name={o['id']:o for o in plan['objects']};supported={o.get('support') for o in plan['objects']}
    K=np.asarray(plan['reference_intrinsics']);pose=np.asarray(plan['front_alignment']['camera_to_world']);reports=[]
    for row in sorted(audit['objects'],key=lambda x:x['silhouette_iou']):
        if row['silhouette_iou']>=.2:continue
        obj=by_name[row['id']]
        if obj.get('support','floor')!='floor' or obj['id'] in supported:continue
        index=next(i for i,c in enumerate(components) if c['name']==obj['id'])
        other=trimesh.util.concatenate([m for i,m in enumerate(meshes) if i!=index])
        target=source_mask(folder,obj,(int(K[0,2]*2+1),int(K[1,2]*2+1)))
        mesh,report=optimize_visible_pose(meshes[index],other,target,K,pose,plan['room']['size'],obj.get('size_locked',False))
        report['id']=obj['id'];reports.append(report)
        if report['after_iou']<=report['before_iou']+1e-6:continue
        meshes[index]=mesh;obj['position']=mesh.bounds.mean(0)[[0,2]].tolist();obj['yaw']+=report['yaw_delta_degrees'];obj['dimensions']=(np.asarray(obj['dimensions'])*report['uniform_scale']).tolist()
        obj['visible_pose_repair']=report;obj['realized_dimensions']=mesh.extents.tolist();mesh.export(folder/'assets'/obj['id']/'placed.glb')
        components[index].update(bounds=mesh.bounds.tolist(),faces=len(mesh.faces))
        for shape in layout['shapes']:
            if shape['name']==obj['id']:shape.update(min=mesh.bounds[0].tolist(),max=mesh.bounds[1].tolist())
    scene=trimesh.Scene();vertices=[];faces=[];owners=[];offset=0
    for i,(mesh,component) in enumerate(zip(meshes,components)):
        scene.add_geometry(mesh,geom_name=component['name'],node_name=component['name']);mesh.export(folder/'meshes'/(component['name']+'.glb'))
        vertices.append(mesh.vertices);faces.append(mesh.faces+offset);owners.append(np.full(len(mesh.faces),i,np.int32));offset+=len(mesh.vertices)
    combined=trimesh.Trimesh(np.concatenate(vertices),np.concatenate(faces),process=False);owner=np.concatenate(owners)
    scene.export(folder/'scene_mesh.glb');np.savez_compressed(folder/'mesh_geometry.npz',vertices=combined.vertices.astype(np.float32),faces=combined.faces.astype(np.int32),owners=owner)
    (folder/'layout.json').write_text(json.dumps(layout,indent=2));(folder/'planning/aligned_scene_plan.json').write_text(json.dumps(plan,indent=2));(folder/'visible_pose_repair.json').write_text(json.dumps(dict(objects=reports,threshold_unchanged=True),indent=2))
    assembly=json.loads((folder/'assembly.json').read_text());assembly['objects']=plan['objects'];assembly['visible_pose_repair']=reports;(folder/'assembly.json').write_text(json.dumps(assembly,indent=2))
    return combined,components,owner,layout['shapes']
