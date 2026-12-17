"""Fix unobservable room extents without changing source-image projection."""
import copy,json
from pathlib import Path
import numpy as np

def rebase(plan,meshes,folder):
    from .layout_observability import policy,CAMERA_HEIGHT,FRONT_OFFSET
    from .semantic_plan import resolve_supports
    from .front_alignment import projection
    calibration=plan.get('joint_room_calibration',{})
    if not calibration.get('active'):return None
    folder=Path(folder);old=np.asarray(plan['room']['size'],float);prior=np.asarray(calibration['original_size'],float)
    old_pose=np.asarray(plan['front_alignment']['camera_to_world'],float);K=np.asarray(plan['reference_intrinsics']);size=np.array(plan['reference_image_size']);eye=old_pose[:3,3]
    observed={(p['axis'],p['side']) for p in calibration.get('planes',[])};left=(0,-1) in observed;right=(0,1) in observed;back=(2,1) in observed
    resolve_supports(plan)
    numeric=bool(plan['room'].get('window',{}).get('numeric_locked')) or any(o.get('size_locked') or o.get('placement_spec',{}).get('numeric_locked') for o in plan['objects'])
    camera_height=float(old[1]/2-eye[1]);scale=1. if numeric else CAMERA_HEIGHT/max(.05,camera_height)
    ceiling=bool(calibration.get('ceiling_points_camera')) or any(o.get('placement_spec',{}).get('basis')=='ceiling_contact' for o in plan['objects'])
    resolve_supports(plan);old_points=[];bounds=[]
    for obj,mesh in zip(plan['objects'],meshes):
        angle=np.deg2rad(obj['yaw']);R=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        world=mesh.vertices@R.T+[obj['position'][0],obj['bottom_y']-mesh.bounds[1,1],obj['position'][1]]
        old_points.append(world[::max(1,len(world)//128)]);bounds.append(np.array([world.min(0),world.max(0)]))
    # Observed openings are enclosure evidence too; a room must not clip them.
    opening_sources=[];opening_points=[];path=folder/'planning/visible_grounding.json'
    if path.exists() and plan.get('architecture_inventory'):
        from .image_openings import project_opening
        rows=json.loads(path.read_text()).get('detections',[]);windows=[r for r in rows if r.get('label','').lower() in ('window','windows')]
        if not windows:windows=[r for r in rows if r.get('label','').lower()=='window frame']
        for row in windows:
            opening=project_opening(row['box'],K,old_pose,old);(u0,y0),(u1,y1)=opening['bounds'];points=np.zeros((4,3));points[:,opening['axis']]=opening['side']*old[opening['axis']]/2;points[:,opening['horizontal']]=[u0,u1,u1,u0];points[:,1]=[y0,y0,y1,y1]
            opening_points.append(points);bounds.append(np.array([points.min(0),points.max(0)]));opening_sources.append(row)
    # Without image-based openings the legacy aperture is actual geometry.
    legacy=copy.deepcopy(plan['room'].get('window'))
    if legacy and not opening_sources:
        # Preserve the legacy aperture's metric minimums and clearance rules.
        scale=1.
        from .window_geometry import window_bounds
        lo,hi=window_bounds(plan['room']);bounds.append(np.array([lo,hi]))
    bounds.append(np.array([eye,eye]));lo=np.min([b[0] for b in bounds],axis=0);hi=np.max([b[1] for b in bounds],axis=0)
    target=prior.copy();target[0]=old[0]*scale if left and right else prior[0];target[1]=old[1]*scale if ceiling else prior[1]
    front=max(FRONT_OFFSET,scale*(eye[2]-lo[2])+.004)
    target[2]=scale*(old[2]/2-eye[2])+front if back else max(prior[2],scale*(hi[2]-eye[2])+front+.004)
    # Expansion is allowed only when observed geometry cannot fit the prior,
    # never to improve a centering/spread score or to move furniture.
    feasibility=[]
    clearance=.12001 if legacy and not opening_sources else .004
    if not (left and right):
        needed=scale*(hi[0]+old[0]/2)+clearance if left else scale*(old[0]/2-lo[0])+clearance if right else 2*max(abs(scale*(lo[0]-eye[0])),abs(scale*(hi[0]-eye[0])))+2*clearance
        if needed>target[0]:feasibility.append(dict(axis='width',prior=float(target[0]),minimum_enclosure=float(needed)));target[0]=max(target[0],needed)
    if not ceiling:
        needed=scale*(old[1]/2-lo[1])+clearance
        if needed>target[1]:feasibility.append(dict(axis='height',prior=float(target[1]),minimum_enclosure=float(needed)));target[1]=max(target[1],needed)
    dx=(scale*old[0]-target[0])/2 if left and not right else (target[0]-scale*old[0])/2 if right and not left else 0. if left and right else -scale*eye[0]
    dy=target[1]/2-scale*old[1]/2;dz=target[2]/2-scale*old[2]/2 if back else -target[2]/2+front-scale*eye[2];translation=np.array([dx,dy,dz])
    pose=old_pose.copy();pose[:3,3]=eye*scale+translation
    plan['room']['size']=target.tolist();plan['front_alignment']['camera_to_world']=pose.tolist();plan['reference_camera']=dict(eye=pose[:3,3].tolist(),target=(pose[:3,3]+pose[:3,2]).tolist())
    for obj,mesh in zip(plan['objects'],meshes):
        mesh.apply_scale(scale);obj['dimensions']=(np.asarray(obj['dimensions'])*scale).tolist();obj['position']=(np.asarray(obj['position'])*scale+translation[[0,2]]).tolist()
        if 'mount_bottom_height' in obj:obj['mount_bottom_height']*=scale
        spec=obj.get('placement_spec',{})
        if spec.get('basis')=='absolute_height':spec['value']*=scale
        obj['source_preserving_common_scale']=float(scale)
    if opening_sources:
        from .image_openings import project_opening
        openings=[dict(project_opening(row['box'],K,pose,target),kind='window',source_box=row['box']) for row in opening_sources]
        plan['room']['openings']=openings
        # The old field only represents a back-wall aperture. Keep the real
        # source-derived opening contract, rather than resizing a fake prior.
        if legacy:plan['room']['window_prior_before_rebase']=legacy;plan['room'].pop('window',None)
    elif legacy:
        legacy.update(x=float(scale*legacy['x']+dx),width=float(scale*legacy['width']),height=float(scale*legacy['height']),sill=float(scale*legacy['sill']));plan['room']['window']=legacy
    resolve_supports(plan)
    error=0.;distance_error=0.
    for obj,mesh,before in zip(plan['objects'],meshes,old_points):
        angle=np.deg2rad(obj['yaw']);R=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        after=mesh.vertices[::max(1,len(mesh.vertices)//128)]@R.T+[obj['position'][0],obj['bottom_y']-mesh.bounds[1,1],obj['position'][1]]
        distance_error=max(distance_error,float(abs(after-(before*scale+translation)).max()))
        old_cam=(before-eye)@old_pose[:3,:3];new_cam=(after-pose[:3,3])@pose[:3,:3];valid=(old_cam[:,2]>.05)&(new_cam[:,2]>.05)
        if valid.any():
            a=old_cam[valid]@K.T;b=new_cam[valid]@K.T;error=max(error,float(abs(a[:,:2]/a[:,2:]-b[:,:2]/b[:,2:]).max()))
    if error>1e-4 or distance_error>1e-6:raise RuntimeError('Common-frame correction altered source projection or relative geometry')
    report=dict(version=1,method='common similarity rebase with conditionally observed enclosure',before_size=old.tolist(),after_size=target.tolist(),prior_size=prior.tolist(),common_scale=float(scale),translation=translation.tolist(),camera_height_prior=CAMERA_HEIGHT,camera_height_after=float(target[1]/2-pose[1,3]),metric_locked=bool(numeric),scale_basis='legacy_aperture_units' if legacy and not opening_sources else 'explicit_metric' if numeric else 'camera_height_prior',ceiling_attachment_or_plane_preserved=bool(ceiling),front_offset_prior=FRONT_OFFSET,front_offset_effective=float(front),source_projection_max_error_pixels=error,relative_geometry_max_error=distance_error,objects_preserved=True,occupancy_target=False,centering_target=False,feasibility_expansions=feasibility,uncertainty=policy(calibration),limitations=['Unseen boundaries remain priors, not measured truth','Does not repair pre-existing object collisions or mesh shape','Visible image composition, including legitimate one-sided layouts, is preserved'])
    plan['observability_rebase']=report;plan['front_alignment']['observability_rebase']=report
    plan['front_alignment']['joint_room_layout'].update(room_size=target.tolist(),camera_x=float(pose[0,3]),source_projection_preserved=True,common_frame_scale=float(scale),observability=policy(calibration))
    (folder/'joint_room_layout.json').write_text(json.dumps(plan['front_alignment']['joint_room_layout'],indent=2));(folder/'observability_rebase.json').write_text(json.dumps(report,indent=2));(folder/'front_alignment.json').write_text(json.dumps(plan['front_alignment'],indent=2))
    return report
