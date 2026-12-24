from .scene_relations import load_reconstruction_plan
"""Fit actual reconstructed meshes to their source image before GS teaching.

Research-inspired reprojection/pointmap alignment, not a reproduction of the
WorldMesh or SAM3D test-time optimizer. Geometry is not deformed to fit boxes.
"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from .geometry import intrinsics
from .mesh_scene import look_at


def crop_region(box, size):
    size=np.array(size)
    lo=np.floor(np.asarray(box[:2])*size).astype(int)
    hi=np.ceil(np.asarray(box[2:])*size).astype(int)
    margin=np.maximum(2,np.rint((hi-lo)*.06).astype(int))
    return np.maximum(lo-margin,0),np.minimum(hi+margin,size)


def source_mask(folder, obj, size):
    """Undo the exact padded crop, not the detector's rectangular mask."""
    full=folder/'assets'/obj['id']/'full_scene_mask.png'
    if full.is_file():
        record=full.parent/'segmentation.json'
        if record.is_file():
            expected=json.loads(record.read_text()).get('full_scene_mask_sha256')
            if expected and hashlib.sha256(full.read_bytes()).hexdigest()!=expected:raise ValueError('Full scene mask changed after handoff: '+obj['id'])
        mask=np.asarray(Image.open(full).convert('L'))>127
        if mask.shape!=(size[1],size[0]):raise ValueError('Full scene mask/image dimensions differ: '+obj['id'])
        return mask
    mask=Image.open(folder/'assets'/obj['id']/'mask.png').convert('L')
    lo,hi=crop_region(obj['source_box'],size)
    mask=mask.crop((32,32,mask.width-32,mask.height-32)).resize(tuple(hi-lo),Image.Resampling.NEAREST)
    result=np.zeros((size[1],size[0]),bool)
    result[lo[1]:hi[1],lo[0]:hi[0]]=np.asarray(mask)>127
    return result


def projection(vertices, K, pose, size):
    camera=(np.asarray(vertices)-pose[:3,3])@pose[:3,:3]
    uvh=camera@K.T
    uv=uvh[:,:2]/np.maximum(camera[:,2:],.03)
    return np.r_[uv.min(0),uv.max(0)]/np.tile(size,2),camera[:,2]


def box_iou(a,b):
    a,b=np.clip(a,0,1),np.clip(b,0,1)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(1e-9,np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter))


def estimate_floor(points, valid, excluded):
    """Robust horizontal-plane prior from unmasked lower-image points."""
    h,w=valid.shape
    y,x=np.indices((h,w))
    select=valid&~excluded&(y>h*.68)&np.isfinite(points).all(-1)
    cloud=points[select]
    if len(cloud)<100:
        return None
    rng=np.random.default_rng(0)
    cloud=cloud[rng.choice(len(cloud),min(3000,len(cloud)),replace=False)]
    best=None
    tolerance=max(.006,float(np.median(cloud[:,2]))*.015)
    for _ in range(160):
        tri=cloud[rng.choice(len(cloud),3,replace=False)]
        n=np.cross(tri[1]-tri[0],tri[2]-tri[0])
        n/=max(np.linalg.norm(n),1e-9)
        if n[1]<0:n=-n
        if n[1]<.9:continue
        d=-float(tri[0]@n)
        inlier=np.abs(cloud@n+d)<tolerance
        if best is None or inlier.sum()>best[0].sum():best=(inlier,n,d)
    if best is None or best[0].mean()<.25:return None
    subset=cloud[best[0]]
    _,_,vh=np.linalg.svd(subset-subset.mean(0),full_matrices=False)
    n=vh[-1]
    if n[1]<0:n=-n
    d=-float(subset.mean(0)@n)
    if abs(d)<.02:return None
    return dict(normal=n.tolist(),distance=abs(d),inlier_fraction=float(best[0].mean()),
                pitch=float(-np.arctan2(n[2],n[1])))


def fit_front(plan, meshes, folder, *, max_nfev=180):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _fit_front(plan, meshes, folder, max_nfev=max_nfev)


def source_observability(mask,identity):
    from .reconstruction_preflight import mask_stats
    info=mask_stats(mask)
    if not info['valid']:raise ValueError('Degenerate source segmentation: '+identity+'; inspect reconstruction_preflight.json')
    info.update(shape_observable=info['pixels']>=30,mode='box_and_shape' if info['pixels']>=30 else 'image_center_with_shape_prior',independent_depth_estimate=info['pixels']>30)
    return info

def _fit_front(plan, meshes, folder, *, max_nfev=180):
    """Uniform scales, x/z, yaw and camera intrinsics/extrinsics jointly fit."""
    folder=Path(folder)
    with Image.open(folder/'source_front.png') as opened:
        image=opened.convert('RGB')
    size=np.array(image.size,float)
    w,h,l=plan['room']['size']
    calibration=plan.get('joint_room_calibration',{});joint=bool(calibration.get('active'));room_prior_size=np.array([w,h,l])
    original_objects=copy.deepcopy(plan['objects'])
    observed=[(i,o) for i,o in enumerate(plan['objects']) if o.get('evidence')=='front' and o.get('support','floor')=='floor']
    if not observed:raise ValueError('Front fit requires image-grounded meshes')
    targets=[];masks=[];samples=[];observability=[]
    for i,obj in observed:
        mask=source_mask(folder,obj,image.size)
        yy,xx=np.where(mask)
        observability.append(source_observability(mask,obj['id']))
        target=np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1],float)/np.tile(size,2)
        # The parent mask is visible-only: an accessory can hide its support
        # edge. Include only child basal image columns, not a lamp shade.
        support_evidence=[]
        for child in plan['objects']:
            if child.get('support')!=obj['id'] or child.get('evidence')!='front':continue
            cmask=source_mask(folder,child,image.size);cy,cx=np.where(cmask)
            if not len(cx):continue
            basal=cy>=np.quantile(cy,.9)
            left=float(cx[basal].min()/size[0]);right=float((cx[basal].max()+1)/size[0])
            target[0]=min(target[0],left);target[2]=max(target[2],right)
            support_evidence.append(dict(child=child['id'],basal_image_columns=[left,right]))
        obj['support_projection_constraints']=support_evidence
        targets.append(target)
        masks.append(mask)
        vertices=meshes[i].vertices
        ids=np.linspace(0,len(vertices)-1,min(1800,len(vertices))).astype(int)
        samples.append(vertices[ids])
    geometry=np.load(folder/'front_pointmap.npz') if (folder/'front_pointmap.npz').exists() else None
    fov=75.;floor=None;depths=[None]*len(observed);depth_log_sigmas=[None]*len(observed)
    if geometry is not None:
        normalized=geometry['intrinsics']
        fov=float(np.rad2deg(2*np.arctan(.5/normalized[0,0])))
        valid=geometry['mask']>.5
        floor=estimate_floor(geometry['points'],valid,np.logical_or.reduce(masks))
        if floor:
            for j,mask in enumerate(masks):
                d=geometry['depth'][mask&valid]
                if len(d)>30:
                    d=d[np.isfinite(d)&(d>0)]
                    if len(d)>30:
                        depths[j]=float(np.median(d)/floor['distance']*1.3)
                        logs=np.log(d);mad=1.4826*float(np.median(abs(logs-np.median(logs))))
                        depth_log_sigmas[j]=max(.15,mad)

    fov=float(np.clip(fov,38,100))
    pitch=float(np.clip(floor['pitch'] if floor else 0.,-.25,.25))
    initial=[fov,h/2-1.3,-l/2+.35,pitch]
    lower=[max(35,fov-12),-h/2+.35,-l/2+.15,-.35]
    upper=[min(110,fov+12),h/2-.65,-.15,.35]
    for j,(i,obj) in enumerate(observed):
        initial.extend([*obj['position'],0.,0.])
        lower.extend([-w/2+.1,-l/2+.1,np.log(.3),-np.pi])
        upper.extend([w/2-.1,l/2-.1,np.log(1.8),np.pi])
        if obj.get('size_locked'):
            lower[-2],upper[-2]=-1e-7,1e-7
        if not observability[j]['shape_observable']:
            lower[-2:]=[-1e-7,-1e-7];upper[-2:]=[1e-7,1e-7]
    room_start=len(initial)
    if joint:
        initial.extend([*np.log([w,h,l]),calibration['initial_yaw'],calibration['initial_camera_x']])
        lower.extend([*np.log(np.maximum(np.array([w,h,l])*.625,.5)),-np.pi/4,-w*.8])
        upper.extend([*np.log(np.minimum(np.array([w,h,l])*1.6,30)),np.pi/4,w*.8])
        lower[2]=-l*.8+.05;upper[2]=l*.5-.1
        for j in range(len(observed)):
            lower[4+4*j]=-w*.8;upper[4+4*j]=w*.8
            lower[5+4*j]=-l*.8;upper[5+4*j]=l*.8
    def room_size(values):return np.exp(values[room_start:room_start+3]) if joint else np.array([w,h,l])
    margin=np.minimum(1e-5,(np.asarray(upper)-lower)*.1)
    initial=np.clip(initial,np.asarray(lower)+margin,np.asarray(upper)-margin)
    def camera(values):
        f,cy,cz,angle=values[:4]
        yaw=float(values[room_start+3]) if joint else 0.;cx=float(values[room_start+4]) if joint else 0.
        from .room_calibration import camera_pose
        pose=camera_pose([cx,cy,cz],angle,yaw)
        return intrinsics(image.width,float(f)),pose
    mesh_extents=np.asarray([m.extents for m in meshes])
    mesh_bottoms=np.asarray([m.bounds[1,1] for m in meshes])
    observed_index={o['id']:j for j,(_,o) in enumerate(observed)}
    def context(values):
        Kc,Pc=camera(values)
        heights={other['id']:mesh_extents[k,1]*np.exp(values[4+n*4+2]) for n,(k,other) in enumerate(observed)}
        candidate_plan=plan
        if joint:
            candidate_objects=[]
            for original in plan['objects']:
                copy_obj=dict(original);n=observed_index.get(original['id'])
                if n is not None:copy_obj['position']=values[4+4*n:6+4*n].tolist()
                candidate_objects.append(copy_obj)
            candidate_plan=dict(plan,room=dict(plan['room'],size=room_size(values).tolist()),objects=candidate_objects,reference_intrinsics=Kc.tolist(),front_alignment=dict(camera_to_world=Pc.tolist()))
        return Kc,Pc,heights,candidate_plan,{o['id']:o for o in candidate_plan['objects']}
    def points(j,values,prepared=None):
        i,obj=observed[j]
        x,z,scale,yaw=values[4+j*4:8+j*4]
        v=samples[j]*np.exp(scale)
        a=np.deg2rad(obj['yaw'])+yaw
        R=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        v=v@R.T
        # Ground contact is exact, mesh shape/aspect ratio stays unchanged.
        top=mesh_bottoms[i]*np.exp(scale)
        from .placement_constraints import bottom_y
        _,_,heights,candidate_plan,candidate_objects=context(values) if prepared is None else prepared
        candidate_obj=candidate_objects[obj['id']]
        return v+np.array([x,bottom_y(candidate_plan,candidate_obj,heights)-top,z])
    from .semantic_plan import object_bounds
    base_projected={}
    for obj in plan['objects']:
        lo,hi=object_bounds(obj,h)
        base_projected[obj['id']]=(np.asarray(obj['position']), (hi-lo)[[0,2]]/2)
    def residual(values):
        prepared=context(values)
        K,pose=prepared[:2]
        w,h,l=room_size(values)
        residuals=[(values[0]-fov)/30,(values[1]-(h/2-1.3))/.6,(values[3]-pitch)/.3]
        for j,(i,obj) in enumerate(observed):
            v=points(j,values,prepared)
            box,z=projection(v,K,pose,size)
            target=targets[j]
            error=box-target
            # A truncated observed silhouette gives a one-sided constraint.
            for edge in (0,1):
                if target[edge]<.012:error[edge]=max(0,error[edge])
            for edge in (2,3):
                if target[edge]>.988:error[edge]=min(0,error[edge])
            if not observability[j]['shape_observable']:
                # A few visible pixels locate the observation but do not
                # measure complete shape, scale or orientation.
                error=np.r_[(box[:2]+box[2:]-target[:2]-target[2:])/2,[0.,0.]]
            residuals.extend(error*12)
            residuals.append(max(0,.15-float(z.min()))*12)
            excess=np.maximum(np.abs(v[:,[0,2]])-np.array([w,l])/2+.04,0).max(0)
            residuals.extend(excess*5)
            residuals.append(values[6+j*4]*.12)
            residuals.append(values[7+j*4]*.15)
            if depths[j] is not None:
                # Robust region depth, same camera gauge as the floor evidence.
                # Compare like statistics (median to median), not a mesh front
                # quantile to an image-region median.
                camera_height=max(.05,h/2-values[1])
                expected=depths[j]*camera_height/1.3
                residuals.append(np.log(max(float(np.median(z)),.05)/max(expected,.05))*.5/depth_log_sigmas[j])
        if joint:
            from .room_calibration import geometric_residuals
            residuals.extend(geometric_residuals(calibration,np.array([w,h,l]),K,pose))
            residuals.extend((np.log(np.array([w,h,l])/room_prior_size)*.15).tolist())
            logs=np.array([values[6+4*j] for j,(_,o) in enumerate(observed) if not o.get('size_locked') and observability[j]['shape_observable']])
            if len(logs):residuals.extend(((logs-logs.mean())*.8).tolist())
            residuals.extend((np.maximum(abs(pose[:3,3])-np.array([w,h,l])/2+.05,0)*5).tolist())
        projected = dict(base_projected)
        for j, (i, obj) in enumerate(observed):
            x, z, logscale, yaw = values[4+j*4:8+j*4]
            angle = np.deg2rad(obj['yaw']) + yaw
            extent = mesh_extents[i] * np.exp(logscale)
            half = np.array([abs(np.cos(angle))*extent[0]+abs(np.sin(angle))*extent[2],
                             abs(np.sin(angle))*extent[0]+abs(np.cos(angle))*extent[2]])/2
            projected[obj['id']] = (np.array([x,z]),half)
        for relation in plan.get('relations', []):
            if relation['relation'] == 'next_to':
                ac, ah = projected[relation['subject']]
                bc, bh = projected[relation['object']]
                gap = np.maximum(np.abs(ac-bc)-ah-bh,0)
                residuals.append(max(0.,float(np.linalg.norm(gap))-.65)*10)
        return np.asarray(residuals)
    before=np.linalg.norm(residual(initial))
    from .alignment_solver import solve,sparsity
    from .room_calibration import geometric_residuals
    K0,P0=camera(initial)
    geometric_count=len(geometric_residuals(calibration,room_size(initial),K0,P0)) if joint else 0
    pattern=sparsity(plan,observed,joint,room_start,depths,geometric_count,shape_observable=[row['shape_observable'] for row in observability])
    fingerprint=json.dumps(dict(initial=np.asarray(initial).tolist(),lower=lower,upper=upper,
        objects=original_objects,targets=[v.tolist() for v in targets],depths=depths,depth_log_sigmas=depth_log_sigmas,
        calibration=calibration,extents=mesh_extents.tolist(),bottoms=mesh_bottoms.tolist(),
        samples_sha256=hashlib.sha256(b''.join(v.tobytes() for v in samples)).hexdigest(),
        source_sha256=hashlib.sha256((folder/'source_front.png').read_bytes()).hexdigest(),max_nfev=max_nfev),sort_keys=True)
    solved,yaw_trials,solver_metrics=solve(residual,initial,lower,upper,pattern,observed,plan,points,camera,targets,size,folder,max_nfev,fingerprint)
    def constrain_to_room(values):
        constrained = np.array(values, copy=True)
        w,h,l=room_size(constrained)
        if joint:
            constrained[room_start+4]=np.clip(constrained[room_start+4],-w/2+.05,w/2-.05)
            constrained[1]=np.clip(constrained[1],-h/2+.1,h/2-.1);constrained[2]=np.clip(constrained[2],-l/2+.1,l/2-.1)
        for j, (i, obj) in enumerate(observed):
            start = 4 + 4*j
            x, z, logscale, yaw = constrained[start:start+4]
            width, height, length = meshes[i].extents
            angle = np.deg2rad(obj['yaw']) + yaw
            c, s = abs(np.cos(angle)), abs(np.sin(angle))
            footprint = np.array([c*width+s*length, s*width+c*length])
            available = np.array([w, l])-.008
            from .placement_constraints import bottom_y
            heights={other['id']:meshes[k].extents[1]*np.exp(constrained[4+n*4+2]) for n,(k,other) in enumerate(observed)}
            candidate_plan=plan
            if joint:
                Kc,Pc=camera(constrained)
                candidate_plan=dict(plan,room=dict(plan['room'],size=[w,h,l]),reference_intrinsics=Kc.tolist(),front_alignment=dict(camera_to_world=Pc.tolist()))
            candidate_obj=dict(obj,position=[float(x),float(z)])
            vertical_room=h-.004 if obj['placement_spec']['basis']=='ceiling_contact' else h/2+bottom_y(candidate_plan,candidate_obj,heights)-.004
            max_scale = min(*(available/footprint), vertical_room/height)
            scale = min(np.exp(logscale), max_scale)
            if scale < np.exp(lower[start+2])-1e-7:
                raise ValueError('Mesh cannot fit inside the room at the permitted scale: '+obj['id'])
            extent = np.maximum((available-footprint*scale)/2, 0.)
            x, z = np.clip([x, z], -extent, extent)
            constrained[start:start+4] = [x, z, np.log(scale), yaw]
        return constrained

    values=constrain_to_room(solved.x)
    silhouette_refinement=None
    if (folder/'generic_silhouette_fit.json').exists():
        from .silhouette_fit import refine
        values = constrain_to_room(values)
        values,silhouette_refinement=refine(values,lower,upper,meshes,observed,masks,camera,residual,image.width,constrain=constrain_to_room)
    values=constrain_to_room(values)
    K,pose=camera(values)
    if joint:
        from .room_calibration import resize_room
        resize_room(plan,room_size(values))
    after_objective=float(np.linalg.norm(residual(values)))
    fitted_boxes=[projection(points(j,values),K,pose,size)[0] for j in range(len(observed))]
    rows=[]
    oldK=intrinsics(image.width)
    oldpose=np.eye(4)
    for j,(i,obj) in enumerate(observed):
        old=copy.deepcopy(meshes[i])
        old.apply_transform(__import__('trimesh').transformations.rotation_matrix(np.deg2rad(obj['yaw']),[0,1,0]))
        from .placement_constraints import bottom_y
        old.apply_translation([obj['position'][0],bottom_y(plan,obj)-old.bounds[1,1],obj['position'][1]])
        oldbox,_=projection(old.vertices,oldK,oldpose,size)
        x,z,scale,yaw=values[4+j*4:8+j*4]
        meshes[i].apply_scale(np.exp(scale))
        obj['dimensions']=meshes[i].extents.tolist()
        obj['position']=[float(x),float(z)]
        obj['yaw']=float(obj['yaw']+np.rad2deg(yaw))
        obj['front_fit_uniform_scale']=float(np.exp(scale))
        box=fitted_boxes[j]
        rows.append(dict(id=obj['id'],source_box=targets[j].tolist(),before_box=oldbox.tolist(),after_box=box.tolist(),
                         before_iou=box_iou(oldbox,targets[j]),after_iou=box_iou(box,targets[j]),source_observability=observability[j]))
    report=dict(alignment_solver=solver_metrics,silhouette_refinement=silhouette_refinement,yaw_multistart=yaw_trials,method='robust front reprojection with optional MoGe camera/depth/floor priors',
        reference='source segmentation, not independent 3D ground truth',floor=floor,depth_consistency='camera-height-gauge robust log median depth v1',
        objective_before=float(before),objective_after=after_objective,
        optimized_fov=float(values[0]),camera_to_world=pose.tolist(),objects=rows,
        mean_box_iou_before=float(np.mean([r['before_iou'] for r in rows])),
        mean_box_iou_after=float(np.mean([r['after_iou'] for r in rows])),
        source_sha256=hashlib.sha256((folder/'source_front.png').read_bytes()).hexdigest(),
        limitations=['box fit is not full silhouette or texture matching','occluded geometry is inferred','metric scale depends on camera-height prior'])
    if joint:
        report['joint_room_layout']=dict(room_size=plan['room']['size'],initial_size=calibration['estimated_size'],camera_yaw=float(values[room_start+3]),camera_x=float(values[room_start+4]),shared_scale=float(np.exp(np.mean([values[6+4*j] for j in range(len(observed))]))),plane_evidence=bool(calibration.get('planes')),occupancy_regularizer=False)
        (folder/'joint_room_layout.json').write_text(json.dumps(report['joint_room_layout'],indent=2))
    plan['reference_camera']=dict(eye=pose[:3,3].tolist(),target=(pose[:3,3]+pose[:3,2]).tolist())
    plan['reference_intrinsics']=K.tolist()
    plan['reference_image_size']=list(image.size)
    w,h,l=plan['room']['size']
    # Completion views have known scaffold camera directions. Place inferred
    # furniture along those walls, instead of silently returning it to +z.
    placement=[]
    for i,obj in enumerate(plan['objects']):
        if obj.get('evidence')!='inferred' or obj.get('support','floor')!='floor':continue
        provenance=json.loads((folder/'assets'/obj['id']/'source.json').read_text())
        name=Path(provenance['source_image']).stem
        if name not in ('yaw_090','yaw_180','yaw_270'):continue
        yaw=int(name.split('_')[1]);angle=np.deg2rad(yaw)
        forward=np.array([np.sin(angle),np.cos(angle)])
        right=np.array([np.cos(angle),-np.sin(angle)])
        distance=(w if yaw in (90,270) else l)/2-meshes[i].extents[2]/2-.08
        box=provenance['source_box']
        offset=((box[0]+box[2])/2-.5)*2*np.tan(np.deg2rad(75)/2)*distance
        center=forward*distance+right*offset
        extent=np.array([meshes[i].extents[2],meshes[i].extents[0]]) if yaw in (90,270) else meshes[i].extents[[0,2]]
        bound=np.array([w,l])/2-extent/2-.04
        center=np.clip(center,-bound,bound)
        placement.append(dict(id=obj['id'],before=obj['position'],after=center.tolist(),source_yaw=yaw))
        obj['position']=center.tolist();obj['yaw']=yaw
    report['inferred_view_placement']=placement
    original={o['id']:o for o in original_objects}
    from .semantic_plan import resolve_supports
    by_name={o['id']:(i,o) for i,o in enumerate(plan['objects'])}
    for obj in resolve_supports(plan):
        parent=obj.get('support','floor')
        if parent=='floor':continue
        _,base=by_name[parent];old=original[parent]
        ratio=float(np.median(np.asarray(base['dimensions'])/old['dimensions']))
        angle=np.deg2rad(base['yaw']-old['yaw'])
        R=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
        offset=np.asarray(original[obj['id']]['position'])-old['position']
        obj['position']=(np.asarray(base['position'])+R@offset*ratio).tolist()
        obj['yaw']+=base['yaw']-old['yaw']
        if not obj.get('size_locked'):
            index,_=by_name[obj['id']]
            meshes[index].apply_scale(ratio)
            obj['dimensions']=meshes[index].extents.tolist()
    report['camera_bound_warning']=[name for j,name in enumerate(('fov','eye_y','eye_z','pitch'))
        if min(values[j]-lower[j],upper[j]-values[j])<.01]
    plan['front_alignment']=report
    (folder/'front_alignment.json').write_text(json.dumps(report,indent=2))
    if joint:
        from .observation_rebase import rebase
        rebase(plan,meshes,folder)
    return plan


def audit_front(folder):
    """Actual z-buffered silhouette overlap, distinct from fitted box overlap."""
    import trimesh
    from .mesh_scene import MeshRenderer
    folder=Path(folder)
    meta=json.loads((folder/'scene.json').read_text())
    layout=json.loads((folder/'layout.json').read_text())
    geometry=np.load(folder/'mesh_geometry.npz')
    mesh=trimesh.Trimesh(geometry['vertices'],geometry['faces'],process=False)
    owners=geometry['owners']
    pose=np.asarray(meta['frames'][0]['transform_matrix'])
    hit=MeshRenderer(mesh,layout['components'],owners).render(np.asarray(meta['frames'][0].get('K',meta['K'])),pose,meta['size'])
    visible=hit['faces']>=0
    owner_image=np.full(visible.shape,-1,int)
    owner_image[visible]=owners[hit['faces'][visible]]
    plan=load_reconstruction_plan(folder)
    names={c['name']:i for i,c in enumerate(layout['components'])}
    rows=[]
    for obj in plan['objects']:
        if obj.get('evidence')!='front':continue
        target=source_mask(folder,obj,(meta['size'],meta['size']))
        predicted=owner_image==names[obj['id']]
        union=(target|predicted).sum();intersection=(target&predicted).sum()
        rows.append(dict(id=obj['id'],silhouette_iou=float(intersection/max(1,union)),
                         target_recall=float(intersection/max(1,target.sum())),
                         predicted_precision=float(intersection/max(1,predicted.sum()))))
    report=dict(reconstruction_aliases=plan.get('image_hierarchy',{}).get('aliases',{}),comparison_unit='reconstruction_unit',reference='source-image visible segmentation; no independent geometry ground truth',objects=rows,
                mean_silhouette_iou=float(np.mean([r['silhouette_iou'] for r in rows])),
                image_size=meta['size'],source_sha256=hashlib.sha256((folder/'source_front.png').read_bytes()).hexdigest())
    report['criterion']='mean silhouette IoU >=0.4 and each observed object >=0.2; initial engineering gate, not a research benchmark'
    report['passed']=bool(rows) and report['mean_silhouette_iou']>=.4 and all(r['silhouette_iou']>=.2 for r in rows)
    report['projection_fingerprint']=projection_fingerprint(meta)
    (folder/'front_silhouette_audit.json').write_text(json.dumps(report,indent=2))
    return report


def projection_fingerprint(meta):
    record=dict(K=meta['frames'][0].get('K',meta['K']),camera=meta['frames'][0]['transform_matrix'],mesh_digest=meta['mesh_digest'])
    return hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()


def validate_front_audit(folder, meta):
    if not meta.get('front_alignment'):return
    folder=Path(folder)
    audit=json.loads((folder/'front_silhouette_audit.json').read_text())
    if not audit.get('passed'):
        raise ValueError('Front alignment quality gate failed; do not train GS on this teacher')
    if audit.get('projection_fingerprint')!=projection_fingerprint(meta):
        raise ValueError('Front alignment audit is stale for this camera/mesh')
    if audit.get('source_sha256')!=hashlib.sha256((folder/'source_front.png').read_bytes()).hexdigest():
        raise ValueError('Front source image changed after alignment audit')


def ensure_front_geometry(folder):
    from .learned_scene import backend_paths, backend_environment, run_worker
    folder=Path(folder)
    output=folder/'front_pointmap.npz'
    source_hash=hashlib.sha256((folder/'source_front.png').read_bytes()).hexdigest()
    manifest=folder/'front_pointmap_source.json'
    import os
    model=os.environ.get('WORLDGS_DEPTH_MODEL','depth-anything/DA3-LARGE')
    depth=folder/'front_depth_da3.npy'
    cached=json.loads(manifest.read_text()) if manifest.exists() else {}
    if output.exists() and depth.exists() and cached.get('source_sha256')==source_hash and cached.get('model')==model and cached.get('depth_sha256')==hashlib.sha256(depth.read_bytes()).hexdigest() and cached.get('pointmap_sha256')==hashlib.sha256(output.read_bytes()).hexdigest():return
    from .local_depth_worker import run
    run(dict(image=str(folder/'source_front.png'),output=str(depth),pointmap=str(output)))
    manifest.write_text(json.dumps(dict(source_sha256=source_hash,model=model,depth_sha256=hashlib.sha256(depth.read_bytes()).hexdigest(),pointmap_sha256=hashlib.sha256(output.read_bytes()).hexdigest()),indent=2))



def refit_scene(path, output):
    """Clone source inputs only; never overwrite previous GS/reference results."""
    import shutil
    from .learned_scene import generate_learned_scene
    source=Path(path).resolve();target=Path(output).resolve()
    if source==target or source in target.parents or target in source.parents:
        raise ValueError('Refit output must be a separate sibling run')
    if target.exists() and any(target.iterdir()):raise FileExistsError('Use an empty output directory')
    config=json.loads((source/'request.json').read_text())
    if config.get('mode')!='image-room':raise ValueError('refit-front needs an image-room source run')
    target.mkdir(parents=True,exist_ok=True)
    for name in ('assets','planning','materials','room_images'):
        shutil.copytree(source/name,target/name)
    for name in ('source_front.png','image_room_provenance.json'):
        shutil.copy2(source/name,target/name)
    config['geometry_pipeline_version']=14
    if config.get('front_image_sha256'):
        # The supplied original may have been a JPEG or a non-square image.
        # This replay uses the saved canonical PNG, not the now-unneeded file.
        config['front_image_sha256']=hashlib.sha256((target/'source_front.png').read_bytes()).hexdigest()
    (target/'request.json').write_text(json.dumps(config,indent=2))
    options={key:config[key] for key in ('prompt','size','views','seed','room_size','planner_model')}
    if config.get('front_image_sha256'):
        options['front_image']=str(target/'source_front.png')
    return generate_learned_scene(output=target,resume=True,image_room=True,**options)
