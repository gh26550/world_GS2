"""Resumable prompt -> LLM graph -> learned meshes -> physical RGB-D -> GS."""
import gc
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime,timezone
import numpy as np
from PIL import Image
import trimesh
from .semantic_plan import plan_with_llm,validate_plan,repair_layout,resolve_supports,normalize_size_locks


def prepare_reconstruction_inputs(plan,folder,job,root,segment,environment):
    from .reconstruction_preflight import apply_result
    folder=Path(folder);worker=Path(__file__).with_name('asset_worker.py')
    run_worker([segment,worker,'preflight',folder/'asset_job.json','--root',root],folder/'logs/reconstruction_preflight.log',backend_environment(segment,environment))
    report=json.loads((folder/'reconstruction_preflight.json').read_text())
    job=apply_result(plan,job,report)
    (folder/'planning/scene_plan.json').write_text(json.dumps(plan,indent=2))
    (folder/'asset_job.json').write_text(json.dumps(job,indent=2))
    return job


def backend_paths():
    base=Path(os.environ.get('WORLDGS_LOCAL_BACKEND',str(Path(__file__).resolve().parent.parent/'backends/runtime')))
    root=Path(os.environ.get('WORLDGS_SAM3D_ROOT',base/'sam-3d-objects'))
    envs=Path.home()/'miniforge/envs'
    segment=Path(os.environ.get('WORLDGS_SAM3_PYTHON',envs/'worldmesh-sam3/bin/python'))
    reconstruct=Path(os.environ.get('WORLDGS_SAM3D_PYTHON',envs/'worldmesh-sam3d-objects/bin/python'))
    candidates=sorted((Path.home()/'software').glob('blender-*/blender'))
    blender=Path(os.environ.get('WORLDGS_BLENDER',shutil.which('blender') or (str(candidates[-1]) if candidates else '')))
    required=[root/'checkpoints/hf/pipeline.yaml',segment,reconstruct,blender]
    if any(not p.is_file() for p in required):
        raise FileNotFoundError('Missing generation backends: '+', '.join(str(p) for p in required if not p.is_file()))
    return root,segment,reconstruct,blender


def run_worker(command,log,environment=None,cwd=None):
    print('Running backend; log: '+str(log),flush=True)
    if log.exists():
        index=1
        while log.with_name(f'{log.stem}.attempt_{index:02d}.log').exists():
            index+=1
        shutil.copyfile(log,log.with_name(f'{log.stem}.attempt_{index:02d}.log'))
    with open(log,'w') as stream:
        with subprocess.Popen([str(x) for x in command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1,env=environment,cwd=cwd) as process:
            for line in process.stdout:
                stream.write(line)
                if any(marker in line for marker in ('Segmented ','Reconstructed ','Physical reference ',
                    'Sampling sparse structure:','Sampling sparse latent:','Postprocessing mesh with option')):
                    print(line.strip(),flush=True)
                    stream.flush()
            code=process.wait()
    if code:
        raise RuntimeError(f'Backend failed (exit {code}); inspect {log}. No placeholder mesh was substituted.')


def backend_environment(python,base=None):
    environment=(base or os.environ).copy()
    prefix=Path(python).parent.parent
    cu13=sorted(prefix.glob('lib/python*/site-packages/nvidia/cu13/lib'))
    others=sorted(prefix.glob('lib/python*/site-packages/nvidia/*/lib'))
    paths=cu13+[p for p in others if p not in cu13]+[prefix/'lib']
    environment['LD_LIBRARY_PATH']=':'.join(map(str,paths))+(':'+environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else '')
    environment['CONDA_PREFIX']=str(prefix)
    return environment


def usable_image(path):
    return path.exists() and np.asarray(Image.open(path)).mean()>1.


def configured_front_camera(layout,spec):
    from .mesh_scene import look_at
    eye,target=np.asarray(spec['eye'],float),np.asarray(spec['target'],float)
    if eye.shape!=(3,) or target.shape!=(3,) or not np.isfinite([eye,target]).all() or np.linalg.norm(eye-target)<.1:
        raise ValueError('Invalid reference camera')
    lo,hi=np.asarray(layout[0]['min']),np.asarray(layout[0]['max'])
    if not ((eye>lo+.08)&(eye<hi-.08)).all() or any(
        ((eye>np.asarray(s['min'])-.05)&(eye<np.asarray(s['max'])+.05)).all() for s in layout[1:]):
        raise ValueError('Reference camera is outside room or inside furniture')
    return look_at(eye,target)


def learned_cameras(layout,views):
    from .mesh_scene import teacher_camera_set,look_at
    from .room import pose_at
    cameras=teacher_camera_set(layout,views)
    lo,hi=np.asarray(layout[0]['min']),np.asarray(layout[0]['max'])
    center=(lo+hi)/2
    size=hi-lo
    def safe(eye):
        return ((eye>lo+.08)&(eye<hi-.08)).all() and not any(
            ((eye>np.asarray(s['min'])-.08)&(eye<np.asarray(s['max'])+.08)).all() for s in layout[1:])
    # Close translated views keep small accessories resolved in the references.
    for shape in layout[1:]:
        a,b=np.asarray(shape['min']),np.asarray(shape['max'])
        target=(a+b)/2
        radius=max(.55,float(np.linalg.norm(b-a))*.9)
        for angle in range(0,360,60):
            radians=np.deg2rad(angle)
            eye=target+radius*np.array([np.sin(radians),-.45,np.cos(radians)])
            if safe(eye):
                cameras.append((f'object_detail_{shape["name"]}_{angle}',look_at(eye,target)))
    # Diagonally grazing room edges were missing from the colour-initialized
    # seed cloud. Explicit corner views and vertical translated views observe
    # those surfaces directly instead of hallucinating/filling their geometry.
    for x in (-1,1):
        for y in (-1,1):
            for z in (-1,1):
                target=center+np.array([x,y,z])*(size/2-.05)
                cameras.append((f'structure_corner_{x}_{y}_{z}',look_at(center,target)))
    for ix,x in enumerate((-.3,0,.3)):
        for iz,z in enumerate((-.3,0,.3)):
            for pitch,height in [(90,.22),(-90,-.22)]:
                eye=center+size*np.array([x,height,z])
                if safe(eye):
                    cameras.append((f'structure_grid_{ix}_{iz}_{pitch}',pose_at(0,pitch,eye)))
    return cameras


def generate_images(plan,folder,seed,retry_ids=None):
    """Furniture RGB is always grounded in the generated room photographs."""
    missing=[o['id'] for o in plan['objects']
             if not (folder/'assets'/o['id']/'reference_asset.png').is_file()]
    if missing:
        raise ValueError('Missing room-grounded crops: '+', '.join(missing))
    for name in ('floor','walls','ceiling'):
        if not usable_image(folder/'materials'/f'{name}.png'):
            raise ValueError('Invalid source-room material crop: '+name)


def assemble(plan,folder,*,front_fit=False):
    from .mesh_scene import build_components
    from .placement_constraints import capture
    capture(plan)
    if front_fit:
        from .room_calibration import prepare as prepare_room_calibration
        prepare_room_calibration(plan,folder)
    w,h,l=plan['room']['size']
    room=dict(name='room',kind='room',min=[-w/2,-h/2,-l/2],max=[w/2,h/2,l/2])
    _,parts,components,_=build_components([room],Image.new('RGB',(64,64),'ivory'))
    from .window_geometry import add_window
    if not (front_fit and plan.get('architecture_inventory')):
        add_window(plan['room'],parts,components)
    geometries=list(parts)
    scene=trimesh.Scene()
    for i,part in enumerate(parts):
        scene.add_geometry(part,geom_name=components[i]['name'],node_name=components[i]['name'])
    layout=[room]
    normalized=[]
    scene_meshes = None
    if front_fit and any((folder/'assets'/o['id']/'reconstruction_pose.json').exists()
                         for o in plan['objects']):
        from .sam_scene_pose import initialize
        scene_meshes = initialize(plan, folder)
    for obj in plan['objects']:
        source=folder/'assets'/obj['id']/'generated.glb'
        mesh=trimesh.load(source,force='mesh',process=False)
        if len(mesh.faces)<100 or not np.isfinite(mesh.vertices).all():
            raise ValueError('Invalid generated mesh: '+obj['id'])
        mesh.update_faces(mesh.nondegenerate_faces())
        # SAM3D GLB is y-up, front +z. Rotate x by pi into camera-style y-down,
        # front -z. Fit uniformly inside the planned envelope (no anisotropic warp).
        if scene_meshes is None:
            mesh.apply_transform(np.diag([1.,-1.,-1.,1.]))
        else:
            mesh = scene_meshes[obj['id']].copy()
        extent=mesh.extents
        if (extent<1e-4).any():
            raise ValueError('Generated object is degenerate: '+obj['id'])
        # Dimensions from language are uncertain priors. A robust uniform scale
        # preserves generated aspect ratio; placement is solved again afterward.
        scale=float(min(np.median(np.asarray(obj['dimensions'])/extent),(h-.15)/extent[1]))
        if scene_meshes is not None:scale=1.
        mesh.apply_scale(scale)
        if re.search(r'\b(rug|carpet|mat)\b',obj['label'],re.I):
            mesh.apply_scale([1,.012/mesh.extents[1],1])
            obj['floor_covering_thickness']=.012
        if obj.get('size_locked') and (np.abs(mesh.extents/np.asarray(obj['dimensions'])-1)>.15).any():
            raise ValueError('Generated shape cannot meet explicit dimensions without distortion: '+obj['id'])
        center=(mesh.bounds[0]+mesh.bounds[1])/2
        mesh.apply_translation(-center)
        obj['planned_dimensions']=obj['dimensions']
        obj['dimensions']=mesh.extents.tolist()
        obj['geometry_dimensions_kind']='measured_mesh'
        obj['uniform_scale']=scale
        normalized.append(mesh)
    # A reconstructed bed/table can have a very different depth from the text
    # prior. Do not reject/pack its AABB before fitting the observed image.
    if not front_fit:
        plan=repair_layout(plan)
        validate_plan(plan)
    if front_fit:
        from .front_alignment import fit_front
        # fit_front evaluates floor furniture at h/2. Assembly and collision
        # evaluation must use the identical support plane after pose fitting.
        resolve_supports(plan)
        fit_front(plan,normalized,folder)
        plan['image_layout_stage']='mesh_reprojection_complete'
        resolve_supports(plan)
        if plan.get('joint_room_calibration',{}).get('active'):
            w,h,l=plan['room']['size'];room.update(min=[-w/2,-h/2,-l/2],max=[w/2,h/2,l/2])
            _,parts,components,_=build_components([room],Image.new('RGB',(64,64),'ivory'))
            if not plan.get('architecture_inventory'):add_window(plan['room'],parts,components)
            geometries=list(parts);scene=trimesh.Scene();layout=[room]
            for mesh,component in zip(parts,components):scene.add_geometry(mesh,geom_name=component['name'],node_name=component['name'])

        # Revalidate placement after image fitting, which changes positions,
        # headings and scale independently of the initial placement solver.
        from .semantic_plan import object_bounds
        candidates=[]
        for i,a in enumerate(plan['objects']):
            lo,hi=object_bounds(a,h)
            for b in plan['objects'][:i]:
                blo,bhi=object_bounds(b,h)
                if (np.minimum(hi,bhi)-np.maximum(lo,blo)>.02).all():
                    candidates.append([a['id'],b['id']])
        plan['front_alignment']['aabb_overlap_candidates']=candidates
        from .mesh_interference import record as record_interference,world_meshes
        static={part['name']:mesh for part,mesh in zip(components,geometries)}
        record_interference(folder,'after_front_fit',plan,world_meshes(plan,normalized),static)
        plan['front_alignment']['collision_status']='Always inspected; rigid correction runs after support placement'
        plan['front_alignment']['interference_report']='interference/after_front_fit.json'
        (folder/'front_alignment.json').write_text(json.dumps(plan['front_alignment'],indent=2))
        # Supported children have inherited their parent's rigid/scale transform,
        # but have not yet been settled onto its actual surface. Their complete
        # AABB need not fit the parent (e.g. a lamp shade overhanging its base).
        # Keep schema, room, camera and prompt checks here; the following stage
        # checks actual basal coverage/flatness and retains unresolved evidence.
        validate_plan(plan,check_overlap=False,check_support_footprint=False,defer_supported_placement=True)
    normalized={o['id']:m for o,m in zip(plan['objects'],normalized)}
    placed={}
    contacts=[]
    for obj in resolve_supports(plan):
        mesh=normalized[obj['id']]
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(obj['yaw']),[0,1,0]))
        x,z=obj['position']
        mesh.apply_translation([x,obj['bottom_y']-mesh.bounds[1,1],z])
        parent=obj.get('support','floor')
        if parent!='floor':
            try:
                bottom,shift=settle_supported_accessory(placed[parent],mesh,target_height=mesh.bounds[1,1] if obj.get('support_observation') else None)
                obj['support_adjustment_xz']=shift.tolist()
                obj['position']=(np.asarray(obj['position'])+shift).tolist()
                if front_fit and obj.get('evidence')=='front':
                    mesh,bottom,fit_report=fit_supported_accessory(placed[parent],mesh,obj,plan,folder=folder)
                    obj['accessory_front_fit']=fit_report
                    obj['yaw']+=fit_report.get('yaw_delta_degrees',0.)
                    obj['dimensions']=(np.asarray(obj['dimensions'])*fit_report.get('scale',1.)).tolist()
                    obj['position']=mesh.bounds.mean(0)[[0,2]].tolist()
            except ValueError as exc:
                mesh.export(folder/'assets'/obj['id']/'unsupported.glb')
                (folder/'support_failure.json').write_text(json.dumps(dict(object=obj['id'],support=parent,reason=str(exc),parent_bounds=placed[parent].bounds.tolist(),child_bounds=mesh.bounds.tolist()),indent=2))
                if not obj.get('support_observation') or obj.get('placement_spec',{}).get('numeric_locked'):
                    raise ValueError(f"Support placement failed for {obj['id']} on {parent}: {exc}") from exc
                from .support_evidence import mark_geometry_unresolved
                bottom=mark_geometry_unresolved(plan,obj,mesh,str(exc));shift=np.zeros(2)
                print('Unresolved image support hypothesis: '+obj['id']+' on '+parent+'; retained at image anchor, not certified supported',flush=True)
            mesh.apply_translation([0,bottom-mesh.bounds[1,1],0])
            contacts.append(dict(object=obj['id'],support=parent,bottom_y=bottom,adjustment_xz=shift.tolist(),physical_support_verified=obj.get('support_observation',{}).get('resolution_status')!='unresolved_geometry'))
        placed[obj['id']]=mesh
        mesh.export(folder/'assets'/obj['id']/'placed.glb')
        actual=mesh.bounds.tolist()
        components.append(dict(name=obj['id'],group=obj['id'],material='generated_asset',faces=len(mesh.faces),bounds=actual))
        geometries.append(mesh)
        layout.append(dict(name=obj['id'],label=obj['label'],kind='generated_asset',min=actual[0],max=actual[1]))
        scene.add_geometry(mesh,geom_name=obj['id'],node_name=obj['id'])
        obj['realized_dimensions']=mesh.extents.tolist()
    if front_fit:
        from .mesh_interference import record as record_interference
        from .rigid_interference import refine as refine_interference
        static={part['name']:mesh for part,mesh in zip(components,geometries) if part['name'] not in placed}
        record_interference(folder,'after_support_placement',plan,placed,static)
        correction=refine_interference(plan,placed,static,folder)
        plan['front_alignment']['rigid_interference']=correction
        for obj in plan['objects']:placed[obj['id']].export(folder/'assets'/obj['id']/'placed.glb')
        for part,mesh in zip(components,geometries):part['bounds']=mesh.bounds.tolist()
        for shape in layout:
            if shape['name'] in placed:shape.update(min=placed[shape['name']].bounds[0].tolist(),max=placed[shape['name']].bounds[1].tolist())
        (folder/'front_alignment.json').write_text(json.dumps(plan['front_alignment'],indent=2))
    if front_fit:
        from .image_openings import integrate_image_openings
        integrate_image_openings(plan,folder,geometries,components)
        scene=trimesh.Scene()
        for geometry,component in zip(geometries,components):
            scene.add_geometry(geometry,geom_name=component['name'],node_name=component['name'])
    if front_fit:
        static={part['name']:mesh for part,mesh in zip(components,geometries) if part['name'] not in placed}
        from .support_reassessment import reassess
        reassess(plan,placed,static,folder)
        from .occlusion_repair import repair as repair_occlusion
        plan['front_alignment']['occlusion_repair']=repair_occlusion(plan,placed,static,folder)
        from .multicontact_grounding import refine as refine_contacts
        plan['front_alignment']['multicontact_grounding']=refine_contacts(plan,placed,static,folder)
        from .attachment_placement import refine as refine_attachments,audit as audit_relations
        plan['front_alignment']['attachment_placement']=refine_attachments(plan,placed,static,folder)
        plan['front_alignment']['relation_placement']=audit_relations(plan,placed,static,folder)
        scene=trimesh.Scene()
        for geometry,component in zip(geometries,components):
            scene.add_geometry(geometry,geom_name=component['name'],node_name=component['name'])
        (folder/'front_alignment.json').write_text(json.dumps(plan['front_alignment'],indent=2))
        for obj in plan['objects']:placed[obj['id']].export(folder/'assets'/obj['id']/'placed.glb')
        for part,mesh in zip(components,geometries):part['bounds']=mesh.bounds.tolist()
        for shape in layout:
            if shape['name'] in placed:shape.update(min=placed[shape['name']].bounds[0].tolist(),max=placed[shape['name']].bounds[1].tolist())
        final_bounds=[]
        half=np.asarray(plan['room']['size'])/2
        for identity,actual_mesh in placed.items():
            overflow=np.maximum(-half-actual_mesh.bounds[0],0)+np.maximum(actual_mesh.bounds[1]-half,0)
            final_bounds.append(dict(id=identity,bounds=actual_mesh.bounds.tolist(),overflow_axes=overflow.tolist(),inside_room=bool((overflow<=1e-5).all())))
        (folder/'settled_mesh_bounds.json').write_text(json.dumps(dict(stage='actual_mesh_after_support_and_joint_placement',objects=final_bounds,unresolved=[row['id'] for row in final_bounds if not row['inside_room']],room_changed_to_pass=False,semantic_gate=False),indent=2))
        record_interference(folder,'before_export',plan,placed,static)
    if front_fit:
        (folder/'planning/aligned_scene_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    (folder/'meshes').mkdir(exist_ok=True)
    for mesh,part in zip(geometries,components):
        mesh.export(folder/'meshes'/f'{part["name"]}.glb')
    scene.export(folder/'scene_mesh.glb')
    # Concatenation intentionally drops UV materials here: this array is only
    # for intersections, IDs and seed attachment. GLB retains per-object UVs.
    vertices,faces,owners=[],[],[]
    offset=0
    for i,mesh in enumerate(geometries):
        vertices.append(mesh.vertices)
        faces.append(mesh.faces+offset)
        owners.append(np.full(len(mesh.faces),i,np.int32))
        offset+=len(mesh.vertices)
    combined=trimesh.Trimesh(np.concatenate(vertices),np.concatenate(faces),process=False)
    owners=np.concatenate(owners)
    if front_fit:
        from .scene_mask_audit import audit_mesh
        audit_mesh(plan,folder,combined,components,owners)
    np.savez_compressed(folder/'mesh_geometry.npz',vertices=combined.vertices.astype(np.float32),faces=combined.faces.astype(np.int32),owners=owners)
    (folder/'layout.json').write_text(json.dumps(dict(shapes=layout,components=components),indent=2))
    (folder/'assembly.json').write_text(json.dumps(dict(objects=plan['objects'],source='SAM3D generated UV-textured objects plus image-grounded architectural openings',
        placeholder_fallback=False,support_contacts=contacts,support_contacts_stage='before_rigid_interference_correction',interference_reports=['interference/after_front_fit.json','interference/after_support_placement.json','interference/before_export.json']),indent=2))
    return combined,components,owners,layout


def accessory_mask_error(mesh,box,target,target_mask,K,pose,size):
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    low=np.maximum(np.floor(np.minimum(box[:2],target[:2])*size)-2,0).astype(int)
    high=np.minimum(np.ceil(np.maximum(box[2:],target[2:])*size)+2,size).astype(int)
    yy,xx=np.mgrid[low[1]:high[1],low[0]:high[0]]
    direction=np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)],-1)@np.linalg.inv(K).T@pose[:3,:3].T
    _,ray_ids,_=RayMeshIntersector(mesh).intersects_location(np.tile(pose[:3,3],(len(direction),1)),direction,multiple_hits=False)
    pred=np.zeros(xx.size,bool);pred[ray_ids]=True
    goal=target_mask[low[1]:high[1],low[0]:high[0]].ravel()
    return 1-float(np.count_nonzero(pred&goal)/max(1,np.count_nonzero(pred|goal)))


def fit_supported_accessory(parent,child,obj,plan,folder=None):
    # Tiny projection/ray batches become much slower with nested BLAS pools.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _fit_supported_accessory(parent,child,obj,plan,folder)


def _fit_supported_accessory(parent,child,obj,plan,folder=None):
    """Search image reprojection subject to actual parent-surface support.

    Only supported children are adjusted. Camera and parent remain fixed;
    every selected candidate passes the same basal coverage/flatness checks.
    """
    from .front_alignment import projection,box_iou
    K=np.asarray(plan['reference_intrinsics']);pose=np.asarray(plan['front_alignment']['camera_to_world'])
    from .reference_frame import reference_image_size
    size=reference_image_size(plan,folder)
    target=np.asarray(obj['source_box']);target_mask=None
    if folder is not None:
        from .front_alignment import source_mask
        target_mask=source_mask(Path(folder),obj,tuple(size.astype(int)))
    width=np.maximum(target[2:]-target[:2],1/size)
    center=child.bounds.mean(0);vertices=np.asarray(child.vertices)-center
    sample=vertices[np.linspace(0,len(vertices)-1,min(600,len(vertices))).astype(int)]
    support_level=child.bounds[1,1] if obj.get('support_observation') else parent.bounds[0,1]
    contact_target=support_level if obj.get('support_observation') else None
    candidates=[]
    xs=np.unique(np.r_[center[0],np.linspace(parent.bounds[0,0],parent.bounds[1,0],25)])
    zs=np.unique(np.r_[center[2],np.linspace(parent.bounds[0,2],parent.bounds[1,2],25)])
    scales=[1.] if obj.get('size_locked') else [.6,.8,1.,1.2,1.4]
    for yaw in [0.,-np.pi/4,np.pi/4,-np.pi/2,np.pi/2,np.pi]:
        R=trimesh.transformations.rotation_matrix(yaw,[0,1,0])[:3,:3]
        for scale in scales:
            local=sample@R.T*scale
            for x in xs:
                for z in zs:
                    xyz=local+[x,support_level-local[:,1].max(),z]
                    box,_=projection(xyz,K,pose,size)
                    score=float(np.sum(((box-target)/np.tile(width,2))**2)+.02*np.log(scale)**2)
                    candidates.append((score,float(x),float(z),scale,yaw))
    candidates.sort(key=lambda v:v[0]);best=None
    before=projection(child.vertices,K,pose,size)[0]
    valid_candidates=0
    for score,x,z,scale,yaw in candidates:
        probe=child.copy();probe.apply_translation(-center)
        probe.apply_scale(scale);probe.apply_transform(trimesh.transformations.rotation_matrix(yaw,[0,1,0]))
        probe.apply_translation([x,support_level-probe.bounds[1,1],z])
        try:height=contact_height(parent,probe,target_height=contact_target)
        except ValueError:continue
        valid_candidates+=1
        probe.apply_translation([0,height-probe.bounds[1,1],0])
        box,_=projection(probe.vertices,K,pose,size)
        actual=float(np.sum(((box-target)/np.tile(width,2))**2))
        if target_mask is not None:
            actual=accessory_mask_error(probe,box,target,target_mask,K,pose,size)
        if best is None or actual<best[0]:best=(actual,probe,height,scale,yaw,box)
        if valid_candidates>=128:break
    if best is None:
        return child,contact_height(parent,child,target_height=contact_target),dict(status='no_better_supported_candidate',before_box_iou=box_iou(before,target))
    _,probe,height,scale,yaw,box=best
    initial=float(np.sum(((before-target)/np.tile(width,2))**2))
    if target_mask is not None:
        initial=accessory_mask_error(child,before,target,target_mask,K,pose,size)
    if best[0]>=initial:
        return child,contact_height(parent,child,target_height=contact_target),dict(status='original_supported_pose_retained',before_box_iou=box_iou(before,target))
    return probe,height,dict(status='source_constrained_support_fit',before_box_iou=box_iou(before,target),after_box_iou=box_iou(box,target),scale=scale,yaw_delta_degrees=float(np.rad2deg(yaw)),translation_xz=(probe.bounds.mean(0)-center)[[0,2]].tolist())


def settle_supported_accessory(parent,child,*,target_height=None):
    """Find the nearest supported placement on the declared parent only.

    No resizing or parent change. Search stays within half the parent's
    footprint; all candidates must pass the actual basal support test.
    """
    try:return contact_height(parent,child,target_height=target_height),np.zeros(2)
    except ValueError as original:
        vertices=np.asarray(child.vertices);band=max(float(child.extents[1])*.08,1e-5)
        basal=vertices[vertices[:,1]>=child.bounds[1,1]-band][:,[0,2]]
        center=basal.mean(0) if len(basal) else child.bounds.mean(0)[[0,2]]
        # Search on the actual parent, even when the initial child is outside it.
        candidates=[np.array([x,z])-center for x in np.linspace(parent.bounds[0,0],parent.bounds[1,0],17)
                    for z in np.linspace(parent.bounds[0,2],parent.bounds[1,2],17)]
        candidates.sort(key=lambda v:float(v@v))
        for shift in candidates:
            probe=child.copy();probe.apply_translation([shift[0],0,shift[1]])
            try:height=contact_height(parent,probe,target_height=target_height)
            except ValueError:continue
            child.apply_translation([shift[0],0,shift[1]])
            return height,shift
        raise ValueError('No supported placement within parent-local search: '+str(original)) from original


def contact_height(parent,child,*,target_height=None):
    """Validate the basal contact footprint, not an overhanging shade/armrest.

    Scene coordinates use +Y downward. Probe near the lowest part of the
    accessory, and retain strict coverage and surface-flatness checks.
    """
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    from scipy.spatial import ConvexHull
    lo,hi=child.bounds
    vertices=np.asarray(child.vertices)
    band=max(float(hi[1]-lo[1])*.08,1e-5)
    basal=vertices[vertices[:,1]>=hi[1]-band][:,[0,2]]
    basal=np.unique(basal,axis=0)
    if len(basal)<3:raise ValueError('Accessory has no measurable basal contact footprint')
    try:
        hull=ConvexHull(basal)
        center=basal[hull.vertices].mean(0)
        boundary=basal[hull.vertices]
        # Slightly inset probes avoid ambiguous triangle-edge ray hits.
        probes=np.vstack([center,center+(boundary-center)*.9])
        if len(probes)>65:probes=probes[np.linspace(0,len(probes)-1,65).astype(int)]
    except Exception as exc:
        raise ValueError('Accessory basal footprint is degenerate') from exc
    origins=np.column_stack([probes[:,0],np.full(len(probes),parent.bounds[0,1]-.1),probes[:,1]])
    directions=np.tile([0.,1.,0.],(len(origins),1))
    hits,ids,triangles=parent.ray.intersects_location(origins,directions,multiple_hits=target_height is not None)
    if target_height is not None:
        upper=parent.face_normals[triangles,1]<-1e-5
        if upper.any():hits,ids=hits[upper],ids[upper]
        selected=[]
        for ray in np.unique(ids):
            choices=np.flatnonzero(ids==ray);selected.append(choices[np.argmin(abs(hits[choices,1]-target_height))])
        hits,ids=hits[selected],ids[selected]
    coverage=len(np.unique(ids))/len(origins)
    if coverage<.95:
        raise ValueError(f'Accessory basal footprint is not supported by actual mesh: coverage={coverage:.3f}, probes={len(origins)}')
    if np.ptp(hits[:,1])>.035:
        raise ValueError(f'Support surface is not sufficiently flat: height_range={np.ptp(hits[:,1]):.4f}m')
    return float(hits[:,1].min())


def generate_learned_scene(prompt,output,size,views,seed,room_size=None,resume=False,planner_model=None,*,image_room=False,front_image=None):
    if size<64 or size%8 or views<8:
        raise ValueError('size >=64 divisible by8; views>=8')
    root,segment,reconstruct,blender=backend_paths()
    folder=Path(output).resolve()
    config=dict(prompt=prompt,size=size,views=views,seed=seed,room_size=list(room_size) if room_size else None,planner_model=planner_model)
    if image_room:
        from .image_room import image_digest
        config.update(mode='image-room',geometry_pipeline_version=21,reconstruction_policy=os.environ.get('WORLDGS_RECONSTRUCTION_POLICY','legacy'),front_image_sha256=image_digest(front_image) if front_image else None)
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/'request.json'
    if any(folder.iterdir()):
        if not resume or not manifest.exists() or json.loads(manifest.read_text())!=config:
            raise FileExistsError('Use a new output directory, or --resume with the identical request')
    manifest.write_text(json.dumps(config,indent=2))
    (folder/'logs').mkdir(exist_ok=True)
    def status(stage,**details):
        record=dict(stage=stage,success=None,updated_at=datetime.now(timezone.utc).isoformat())
        record.update(details)
        (folder/'status.json').write_text(json.dumps(record,indent=2))
        print('WorldGS stage: '+stage,flush=True)
    try:
        status('planning')
        if image_room:
            status('whole_room_image_and_completion')
            from .image_room import prepare_image_room
            prepare_image_room(prompt,folder,size,seed,room_size,planner_model,front_image)
        plan_file=folder/'planning/scene_plan.json'
        if plan_file.exists():
            plan=normalize_size_locks(json.loads(plan_file.read_text()),prompt)
            plan_file.write_text(json.dumps(plan,indent=2,ensure_ascii=False),encoding='utf-8')
            if image_room:
                from .image_plan_stage import validate_image_plan
                validate_image_plan(plan)
            else:validate_plan(plan)
        else:
            options=dict(model_id=planner_model) if planner_model else {}
            plan=plan_with_llm(prompt,folder/'planning',room_size,**options)
        if image_room:
            status('source_relation_and_reconstruction_units')
            from .scene_relations import prepare as prepare_relations
            from .image_room import VISION_MODEL
            prepare_relations(plan,folder,planner_model or VISION_MODEL)
            plan_file.write_text(json.dumps(plan,indent=2),encoding='utf-8')
        status('scene_image_crops' if image_room else 'object_images',objects=len(plan['objects']))
        generate_images(plan,folder,seed)
        job=dict(seed=seed,objects=[dict(id=o['id'],label=o['label'],folder=str(folder/'assets'/o['id']),instance_of=o.get('asset_instance_of'),support=o.get('support','floor')) for o in plan['objects']])
        (folder/'asset_job.json').write_text(json.dumps(job,indent=2))
        worker=Path(__file__).with_name('asset_worker.py')
        environment=os.environ.copy()
        environment.update(ATTN_BACKEND='sdpa',SPARSE_ATTN_BACKEND='sdpa',WORLDMESH_LOW_VRAM='1',XFORMERS_DISABLED='1')
        if any(not (folder/'assets'/o['id']/'segmentation.json').exists() or (image_room and json.loads((folder/'assets'/o['id']/'segmentation.json').read_text()).get('instance_selection_version') != (7 if o.get('source_mask') else 6)) for o in plan['objects']):
            status('segmentation')
            for attempt in range(7):
                try:
                    run_worker([segment,worker,'segment',folder/'asset_job.json','--root',root],folder/'logs/segment.log',backend_environment(segment,environment))
                    break
                except RuntimeError:
                    if image_room:
                        # Preserve scene-image identity. Never silently replace
                        # a failed crop with a separately generated object.
                        raise
                    match=re.search(r'Could not isolate ([a-z][a-z0-9_]*):',(folder/'logs/segment.log').read_text())
                    if match is None or attempt==6:
                        raise
                    status('retry_object_images',object=match.group(1),attempt=attempt+1)
                    generate_images(plan,folder,seed,retry_ids={match.group(1)})
        if image_room:
            status('mask_scene_repair')
            run_worker([segment,worker,'repair_masks',folder/'asset_job.json','--root',root],folder/'logs/mask_repair.log',backend_environment(segment,environment))
            from .scene_mask_audit import audit_masks
            audit_masks(job['objects'])
        if image_room:
            job=prepare_reconstruction_inputs(plan,folder,job,root,segment,environment)
        if image_room and plan.get('visible_inventory'):
            from .visible_inventory import audit_assets
            audit_assets(plan,folder)
        from .mask_handoff import asset_inputs_current
        if any(not asset_inputs_current(folder/'assets'/o['id'],seed,require_pose=image_room) for o in plan['objects']):
            status('mesh_generation')
            run_worker([reconstruct,worker,'reconstruct',folder/'asset_job.json','--root',root],folder/'logs/reconstruct.log',backend_environment(reconstruct,environment),cwd=root)
        if image_room:
            from .image_room import retry_flat_assets
            def rebuild_asset(asset_id):
                retry_job = folder/'asset_retry_job.json'
                retry_job.write_text(json.dumps(dict(seed=seed, objects=[
                    entry for entry in job['objects'] if entry['id'] == asset_id
                ])))
                for action, executable in [('segment', segment), ('reconstruct', reconstruct)]:
                    run_worker([executable,worker,action,retry_job,'--root',root],
                               folder/'logs'/f'{asset_id}_{action}_retry.log',
                               backend_environment(executable,environment),cwd=root)
            retry_flat_assets(plan,folder,seed,rebuild_asset)
        if image_room and os.environ.get('WORLDGS_SOURCE_SILHOUETTE_FIT')=='1':
            import hashlib
            for obj in plan['objects']:
                asset=folder/'assets'/obj['id'];segmentation=json.loads((asset/'segmentation.json').read_text())
                for field,name in [('mask_sha256','mask.png'),('image_sha256','image.png')]:
                    if segmentation.get(field)!=hashlib.sha256((asset/name).read_bytes()).hexdigest():
                        raise ValueError('Unverified or modified segmentation input: '+obj['id']+'/'+name+'. Do not use manually corrected assets as generalization evidence.')
        if image_room and plan.get('visible_inventory'):
            from .visible_inventory import audit_assets
            audit_assets(plan,folder,require_mesh=True)
        status('assembly')
        if image_room:
            status('front_geometry_and_alignment')
            from .front_alignment import ensure_front_geometry
            ensure_front_geometry(folder)
            if os.environ.get('WORLDGS_SOURCE_SILHOUETTE_FIT')=='1':
                (folder/'generic_silhouette_fit.json').write_text(json.dumps(dict(enabled=True,method='occlusion-aware rigid source silhouette fit')))
        if image_room:
            from .mesh_mask_feedback import assemble_with_feedback
            mesh,components,owners,layout=assemble_with_feedback(plan,folder,job,root,segment,reconstruct,environment)
        else:
            mesh,components,owners,layout=assemble(plan,folder,front_fit=False)
        if image_room:
            from .front_alignment import audit_front
            from .teacher_geometry import mesh_digest
            preview=dict(size=size,K=plan['reference_intrinsics'],frames=[dict(target='front',K=plan['reference_intrinsics'],transform_matrix=plan['front_alignment']['camera_to_world'])],mesh_digest=mesh_digest(mesh.vertices,mesh.faces),front_alignment='front_alignment.json')
            (folder/'scene.json').write_text(json.dumps(preview,indent=2))
            precheck=audit_front(folder)
            if not precheck['passed'] and os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')!='reference_first_v1':
                status('visible_pose_repair')
                from .silhouette_repair import repair_scene
                mesh,components,owners,layout=repair_scene(plan,folder,precheck)
                preview['mesh_digest']=mesh_digest(mesh.vertices,mesh.faces)
                (folder/'scene.json').write_text(json.dumps(preview,indent=2))
                precheck=audit_front(folder)
            (folder/'source_alignment_precheck.json').write_text(json.dumps(precheck,indent=2))
            if os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')=='reference_first_v1':
                assessment=dict(policy='reference_first_v1',role='diagnostic_only',automatic_gate_repair=False,source_view_mean_iou=precheck['mean_silhouette_iou'],source_view_objects=precheck['objects'],limitations=['Source-view agreement does not establish correct room scale or hidden geometry','No semantic correctness or photorealism is certified'])
                (folder/'geometry_assessment.json').write_text(json.dumps(assessment,indent=2))
            if not precheck['passed'] and os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')!='reference_first_v1':
                failed=[o['id'] for o in precheck['objects'] if o['silhouette_iou']<.2]
                raise ValueError('Front silhouette still inconsistent after bounded visible-pose correction: '+str(failed)+'. References were not rendered.')

        if image_room and plan.get('architecture_inventory'):
            from .visible_inventory import audit_scene_elements
            audit_scene_elements(plan,components,folder,raise_on_missing=os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')!='reference_first_v1')
        from .geometry import intrinsics
        cameras=learned_cameras(layout,views)
        if plan.get('reference_camera'):
            cameras[0]=('front',configured_front_camera(layout,plan['reference_camera']))
        frames=[]
        for i,(target,pose) in enumerate(cameras):
            prefix='heldout' if i%5==2 and not target.startswith('structure_') else 'view'
            index=sum(f['split']==prefix for f in frames)
            frames.append(dict(file_path=f'{prefix}_{index:03d}.png',split=prefix,target=target,transform_matrix=pose.tolist()))
        from .reference_coverage import protect_training_coverage
        for frame in frames:
            frame['K']=plan['reference_intrinsics'] if frame['target']=='front' and plan.get('reference_intrinsics') else intrinsics(size).tolist()
        coverage=protect_training_coverage(mesh,components,owners,frames,size)
        (folder/'reference_coverage.json').write_text(json.dumps(coverage,indent=2))
        render_job=dict(folder=str(folder),size=size,K=intrinsics(size).tolist(),frames=frames,plan=plan)
        (folder/'render_job.json').write_text(json.dumps(render_job,indent=2))
        if image_room and (os.environ.get('WORLDGS_SOURCE_SILHOUETTE_FIT')=='1' or os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')=='reference_first_v1'):
            from .front_alignment import audit_front
            from .teacher_geometry import mesh_digest
            preview_meta=dict(size=size,K=render_job['K'],frames=frames,mesh_digest=mesh_digest(mesh.vertices,mesh.faces))
            (folder/'scene.json').write_text(json.dumps(preview_meta,indent=2))
            precheck=audit_front(folder)
            (folder/'source_alignment_precheck.json').write_text(json.dumps(precheck,indent=2))
            if os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')=='reference_first_v1':
                assessment=dict(policy='reference_first_v1',role='diagnostic_only',automatic_gate_repair=False,source_view_mean_iou=precheck['mean_silhouette_iou'],source_view_objects=precheck['objects'],limitations=['Source-view agreement does not establish correct room scale or hidden geometry','No semantic correctness or photorealism is certified'])
                (folder/'geometry_assessment.json').write_text(json.dumps(assessment,indent=2))
            if not precheck['passed'] and os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')!='reference_first_v1':
                raise ValueError('Source silhouette gate failed before expensive reference rendering')
            # This route trains on later camera photographs, not temporary
            # Cycles renders. Export geometry now; avoid rendering it twice.
            preview_meta.update(mode='image_room_mesh_v12',prompt=prompt,seed=seed,demo=False,
                generation_source='image_room_provenance.json',input_image='source_front.png',diagnostics_only=os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')=='reference_first_v1',
                front_alignment='front_alignment.json',room_size_prior=plan['room']['size'],
                reference_source='Geometry preparation only; RGB teachers are not collected yet')
            (folder/'scene.json').write_text(json.dumps(preview_meta,indent=2))
            status('references_ready',success=True,geometry_only=True)
            return preview_meta
        status('physical_references',cameras=len(frames))
        run_worker([blender,'-b','--python',Path(__file__).with_name('physical_render.py'),'--',folder/'render_job.json'],folder/'logs/render.log')
        from .learned_references import save_references
        status('reference_validation')
        result=save_references(folder,prompt,seed,size,mesh,components,owners,render_job)
        if image_room:
            result.update(mode='image_room_mesh_v12',generation_source='image_room_provenance.json',
                          input_image='source_front.png',proposal_images_are_training_targets=False)
            result['front_alignment']='front_alignment.json'
            (folder/'scene.json').write_text(json.dumps(result,indent=2))
            from .front_alignment import audit_front
            audit=audit_front(folder)
            if not audit['passed'] and os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')!='reference_first_v1':
                raise ValueError('Front alignment silhouette gate failed; inspect front_silhouette_audit.json before GS training')
        (folder/'status.json').write_text(json.dumps(dict(stage='references_ready',success=True),indent=2))
        return result
    except Exception as error:
        (folder/'status.json').write_text(json.dumps(dict(stage='failed',success=False,error=str(error)),indent=2))
        raise
