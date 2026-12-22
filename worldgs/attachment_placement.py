"""Source-constrained rigid/uniform mounting on actual architectural surfaces."""
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.optimize import least_squares


def plane_candidates(plan,parent):
    half=np.asarray(plan['room']['size'])/2
    if parent=='wall':return [(axis,side,float(side*half[axis])) for axis in (0,2) for side in (-1,1)]
    if parent=='ceiling':return [(1,-1,float(-half[1]))]
    return []


def contact_probe(mesh,background,axis,side,plane):
    extent=max(float(np.linalg.norm(mesh.extents)),1e-5);tol=max(1e-5,extent*1e-4)
    coordinate=mesh.bounds[1 if side>0 else 0,axis];gap=side*(plane-coordinate)
    points=np.asarray(mesh.vertices);face=points[side*(coordinate-points[:,axis])<=tol]
    if not len(face):return dict(verified=False,gap=float(gap),reason='no_mounting_contact_vertices')
    face=face[np.linspace(0,len(face)-1,min(64,len(face))).astype(int)]
    supports=[]
    for key,m in background.items():
        tangents=[a for a in range(3) if a!=axis]
        face_gap=min(abs(float(m.bounds[0,axis])-plane),abs(float(m.bounds[1,axis])-plane))
        if m.extents[axis]<max(float(np.min(m.extents[tangents]))*.2,tol*10) and face_gap<tol*10:supports.append(m)
    if not supports:return dict(verified=False,gap=float(gap),reason='no_actual_architecture_mesh_at_plane')
    parent=trimesh.util.concatenate(supports);origins=face.copy();origins[:,axis]-=side*max(.01,tol*10)
    directions=np.zeros_like(origins);directions[:,axis]=side
    hits,ids,_=parent.ray.intersects_location(origins,directions,multiple_hits=False)
    matched=abs(hits[:,axis]-plane)<=tol*10 if len(hits) else np.zeros(0,bool)
    coverage=len(set(ids[matched].tolist()))/len(face)
    tangents=[a for a in range(3) if a!=axis];spread=np.ptp(face[:,tangents],axis=0) if len(face)>1 else np.zeros(2)
    distributed=bool(len(face)>=3 and (spread>np.maximum(mesh.extents[tangents]*.01,1e-5)).all())
    return dict(verified=bool(abs(gap)<=tol and coverage>=.95 and distributed),gap=float(gap),tolerance=tol,contact_vertices=len(face),actual_surface_coverage=coverage,distributed_contact=distributed,
                reason='measured_architecture_contact' if abs(gap)<=tol and coverage>=.95 and distributed else 'contact_not_sufficiently_observed')


def refine(plan,placed,background,folder):
    from .front_alignment import projection
    from .multicontact_grounding import Observation,align_normals
    folder=Path(folder);meshes=dict(background,**placed);objects={o['id']:o for o in plan['objects']}
    wanted=[o for o in plan['objects'] if o.get('support_observation',{}).get('selected',{}).get('state') in ('attached','hanging') and o.get('support_observation',{}).get('selected',{}).get('parent_object') in ('wall','ceiling')]
    records=[]
    if not wanted:
        (folder/'attachment_placement.json').write_text(json.dumps(dict(version=1,objects=[]),indent=2));return []
    observation=Observation(plan,folder,list(meshes));baseline=observation.measure(meshes);current=baseline
    for obj in wanted:
        key=obj['id'];parent=obj['support_observation']['selected']['parent_object'];mesh=placed[key];center=mesh.bounds.mean(0);target=np.asarray(obj['source_box']);size=np.asarray(observation.size);K=observation.K;pose=observation.pose
        camera_ray=np.r_[((target[:2]+target[2:])/2)*size,1.]@np.linalg.inv(K).T@pose[:3,:3].T;eye=pose[:3,3]
        local=np.asarray(mesh.vertices)-center;_,_,vh=np.linalg.svd(local[::max(1,len(local)//2000)],full_matrices=False);thin=vh[-1]
        candidates=[];rejected=[]
        for axis,side,plane in plane_candidates(plan,parent):
            for orientation in (-1,1):
                normal=np.zeros(3);normal[axis]=side
                if axis in (0,2):
                    source=thin.copy()*orientation;source[1]=0
                    if np.linalg.norm(source)<1e-8:continue
                    angle=np.arctan2(normal[0],normal[2])-np.arctan2(source[0],source[2]);R=trimesh.transformations.rotation_matrix(angle,[0,1,0])[:3,:3]
                else:R=align_normals(thin*orientation,normal)
                vertices=local@R.T
                tangents=[a for a in range(3) if a!=axis]
                def transform(parameters):
                    scale=float(np.exp(parameters[0]));v=vertices*scale;outer=float(np.max(v[:,axis]) if side>0 else np.min(v[:,axis]))
                    if abs(camera_ray[axis])<1e-8:return None
                    depth=(plane-outer-eye[axis])/camera_ray[axis]
                    if depth<=0:return None
                    target_center=eye+camera_ray*depth
                    target_center[tangents]+=parameters[1:]
                    T=np.eye(4);T[:3,:3]=R*scale;T[:3,3]=target_center-T[:3,:3]@center
                    return T
                sample=mesh.vertices[::max(1,len(mesh.vertices)//1800)]
                def error(value):
                    T=transform(value)
                    if T is None:return np.full(4,1e3)
                    box,_=projection(trimesh.transform_points(sample,T),K,pose,size)
                    return (box-target)*np.tile(size,2)
                locked=obj.get('size_locked') or obj.get('placement_spec',{}).get('numeric_locked')
                outer=float(np.max(vertices[:,axis]) if side>0 else np.min(vertices[:,axis]))
                denominator=center[axis]-eye[axis]+outer
                homothety=(plane-eye[axis])/denominator if abs(denominator)>1e-8 else 1.
                scale0=1. if locked else float(np.clip(homothety,.3,1.8))
                initial=np.array([np.log(scale0),0.,0.]);T0=transform(initial)
                if T0 is None:continue
                expected_center=eye+(center-eye)*scale0
                current_center=trimesh.transform_points(center[None],T0)[0]
                initial[1:]=expected_center[tangents]-current_center[tangents]
                bound=np.asarray(plan['room']['size'])[tangents]
                initial[1:]=np.clip(initial[1:],-bound,bound)
                lower=np.r_[(-1e-10 if locked else np.log(.3)),-bound];upper=np.r_[(1e-10 if locked else np.log(1.8)),bound]
                fitted=least_squares(error,np.clip(initial,lower+1e-11,upper-1e-11),bounds=(lower,upper),max_nfev=50).x
                for parameters in [initial,fitted]:
                    T=transform(parameters)
                    if T is None:continue
                    trial=mesh.copy().apply_transform(T);half=np.asarray(plan['room']['size'])/2
                    if (trial.bounds[0]<-half-1e-5).any() or (trial.bounds[1]>half+1e-5).any():continue
                    probe=contact_probe(trial,background,axis,side,plane)
                    if not probe['verified']:rejected.append(probe);continue
                    candidates.append((float(np.linalg.norm(error(parameters))),T,trial,axis,side,plane,float(parameters[0]),probe))
        best=None
        for score,T,trial,axis,side,plane,scale,probe in sorted(candidates,key=lambda x:x[0]):
            trial_meshes=dict(meshes);trial_meshes[key]=trial;measurement=observation.measure(trial_meshes);allowed,reason=observation.guard(baseline,measurement)
            if not allowed:rejected.append(dict(reason='source_layout_guard:'+reason));continue
            best=(score,T,trial,axis,side,plane,scale,probe,measurement);break
        if best is None:
            obj['physical_attachment']=dict(verified=False,parent=parent,reason='no_actual_surface_candidate_preserved_source_layout')
            records.append(dict(id=key,**obj['physical_attachment'],rejected=rejected));continue
        score,T,trial,axis,side,plane,scale,probe,current=best;placed[key].vertices=trial.vertices;meshes[key]=placed[key]
        obj['position']=trial.bounds.mean(0)[[0,2]].tolist();obj['bottom_y']=float(trial.bounds[1,1]);obj['dimensions']=(np.asarray(obj['dimensions'])*np.exp(scale)).tolist();obj['realized_dimensions']=trial.extents.tolist()
        obj['physical_attachment']=dict(verified=True,parent=parent,axis=axis,side=side,plane=plane,transform=T.tolist(),uniform_scale=float(np.exp(scale)),contact=probe,source_layout_guard=True,method='actual_architecture_contact_rigid_uniform_source_projection')
        obj['support_observation']['resolution_status']='verified_attachment';obj['support_observation']['contact_targets']=[parent]
        records.append(dict(id=key,**obj['physical_attachment'],rejected=rejected))
    (folder/'attachment_placement.json').write_text(json.dumps(dict(version=1,objects=records,source_camera_fixed=True,anisotropic_deformation=False,semantic_gate=False),indent=2));return records


def audit(plan,placed,background,folder):
    from .learned_scene import contact_height
    half=np.asarray(plan['room']['size'])/2;rows=[]
    for obj in plan['objects']:
        key=obj['id'];mesh=placed[key];obs=obj.get('support_observation',{});parent=obj.get('support','floor');attachment=obj.get('physical_attachment',{});basis=obj.get('placement_spec',{}).get('basis');row=dict(id=key,declared_parent=obs.get('selected',{}).get('parent_object'),plan_support=parent,decision=obs.get('decision'),geometry_verified=False)
        if attachment.get('verified'):
            check=contact_probe(mesh,background,attachment['axis'],attachment['side'],attachment['plane']);row.update(geometry_verified=check['verified'],verification='measured_attachment',contact=check)
        elif parent in placed:
            try:
                level=contact_height(placed[parent],mesh,target_height=mesh.bounds[1,1]);gap=level-mesh.bounds[1,1];row.update(geometry_verified=bool(abs(gap)<=max(1e-4,np.linalg.norm(mesh.extents)*.005)),verification='actual_parent_basal_rays',gap=float(gap))
            except ValueError as error:row.update(verification='unresolved_support_geometry',reason=str(error))
        elif basis=='floor_contact':
            gap=float(half[1]-mesh.bounds[1,1]);row.update(geometry_verified=bool(abs(gap)<=1e-4),verification='actual_mesh_floor_boundary',gap=gap)
        else:row.update(verification='unresolved_image_anchor',reason=attachment.get('reason','No established physical support or attachment'))
        rows.append(row)
    expected=plan.get('relation_transport',{}).get('expected_ids',[o['id'] for o in plan['objects']])
    aliases=plan.get('image_hierarchy',{}).get('aliases',{});by_id={row['id']:row for row in rows}
    missing=[key for key in expected if aliases.get(key,key) not in by_id]
    if missing or len(by_id)!=len(plan['objects']):raise RuntimeError('Relation placement handoff lost or duplicated object IDs: '+str(missing))
    rows=[dict(by_id[aliases.get(key,key)],id=key,reconstruction_unit=aliases.get(key,key)) for key in expected]
    report=dict(version=1,objects=rows,object_count=len(rows),mesh_units=len(plan['objects']),transport=plan.get('relation_transport',{}),coverage=plan.get('relation_coverage',{}),verified=sum(x['geometry_verified'] for x in rows),unresolved=[x['id'] for x in rows if not x['geometry_verified']],all_objects_accounted=True,dynamic_stability_certified=False)
    (Path(folder)/'relation_placement_audit.json').write_text(json.dumps(report,indent=2));return report
