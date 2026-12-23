"""Prompt -> whole-room reference -> fixed mesh -> camera teachers -> RGB-only GS."""
import json,shutil,time,os
from pathlib import Path
import numpy as np
from PIL import Image
from .common import save,digest,fingerprint
from .policy import POLICY,geometric_support
from .review import update

def run(args):
    from worldgs.local_room import create_local_proxy,load_proxy
    from worldgs.mesh_scene import MeshRenderer
    from worldgs.object_cameras import object_camera_plan
    from worldgs.appearance_geometry import depth_condition
    from worldgs.render_utils import boundaries
    from worldgs.local_runtime import LocalRuntime
    from .sampling import sample
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    request=dict(schema=4,flow_policy='target_camera_v1',proposal_only=getattr(args,'proposal_only',False),teacher_conditioning=getattr(args,'teacher_conditioning','target_camera'),visible_inventory_version=3,scene_contract_version=1,placement_contract_version=1,reference_frame_contract_version=1,architecture_contract_version=1,prompt_authority_policy='original_prompt_only_v1',interference_pipeline_version=2,placement_method=os.environ.get('WORLDGS_PLACEMENT_METHOD','joint_v1'),placement_search_seconds=float(os.environ.get('WORLDGS_RIGID_INTERFERENCE_SECONDS','30')),placement_trial_version=1,support_evidence_version=2,scene_relation_version=2,relation_transport_version=1,attachment_placement_version=1,room_layout_calibration_version=3,mask_scene_audit_version=1,mask_scene_repair_version=2,adaptive_surface_version=2,multicontact_version=1,support_reassessment_version=1,front_image=str(Path(args.front_image).resolve()) if args.front_image else None,prompt=args.prompt,seed=args.seed,size=args.size,teachers=args.teachers,camera_budget=args.camera_budget,
      source=str(Path(args.source).resolve()) if args.source else None,reuse_teachers=str(Path(args.reuse_teachers).resolve()) if args.reuse_teachers else None,steps=args.steps,max_points=args.max_points,spacing=args.spacing,
      sigma_factor=args.sigma_factor,opacity=args.opacity,teacher_steps=args.teacher_steps,teacher_denoise=args.teacher_denoise,policy=POLICY)
    marker=out/'request.json'
    if marker.exists():
        if not args.resume or json.loads(marker.read_text())!=request:raise ValueError('Use empty output or identical --resume request')
    elif any(out.iterdir()):raise ValueError('Output must be empty on a fresh run')
    save(marker,request);save(out/'status.json',dict(stage='mesh_generation'))
    os.environ['WORLDGS_RECONSTRUCTION_POLICY']='reference_first_v1'
    if args.source:src=Path(args.source).resolve()
    else:
        from .preflight import check
        check()
        src=create_local_proxy(args.prompt,out,size=args.size,views=16,seed=args.seed,resume=args.resume,planner_model=args.planner_model,front_image=args.front_image)
    if src==out or out in src.parents or src in out.parents:raise ValueError('Mesh source and output must be independent sibling directories')
    original=json.loads((src/'scene.json').read_text());size=int(original['size'])
    if size!=args.size:raise ValueError('Source image size differs; specify --size matching source')
    mesh,layout,owners=load_proxy(src);renderer=MeshRenderer(mesh,layout['components'],owners)
    snapshot=dict(source=str(src),mesh_sha256=digest(src/'scene_mesh.glb'),reference_sha256=digest(src/'source_front.png'),
      source_scene_sha256=digest(src/'scene.json'),prompt_origin=original.get('prompt'),requested_prompt=args.prompt)
    sp=out/'source_snapshot.json'
    if sp.exists() and json.loads(sp.read_text())!=snapshot:raise ValueError('Source changed since preparation')
    save(sp,snapshot)
    for name in ['scene_mesh.glb','mesh_geometry.npz','layout.json','source_front.png']:
        dest=out/name
        if not dest.exists():shutil.copy2(src/name,dest)
        elif digest(src/name)!=digest(dest):raise ValueError('Copied source artifact changed: '+name)
    for name in ['meshes','planning']:
        if not (out/name).exists():shutil.copytree(src/name,out/name)
    camera_file=out/'cameras.json'
    if camera_file.exists():cameras=json.loads(camera_file.read_text())
    else:
        camera_diagnostics={}
        proposals=object_camera_plan(layout,size,max(args.camera_budget,args.teachers-1),diagnostics=camera_diagnostics);cameras=[];seen=set()
        save(out/'camera_planning.json',camera_diagnostics)
        print('Camera planning: '+json.dumps(camera_diagnostics),flush=True)
        # No semantic/depth-agreement/focus-silhouette gate. Keep only physical camera safety from the planner.
        for f in proposals:
            key=fingerprint(dict(K=f['K'],pose=f['transform_matrix']))
            if key not in seen:seen.add(key);cameras.append(f)
        if len(cameras)<args.teachers-1:
            from worldgs.camera_expansion import expansion_candidates
            extra=expansion_candidates(layout,size,cameras,1,(args.teachers-len(cameras))*3)
            for f in extra:
                key=fingerprint(dict(K=f['K'],pose=f['transform_matrix']))
                if key not in seen:seen.add(key);cameras.append(f)
        save(camera_file,cameras)
    initial=dict(original['frames'][0]);initial['id']='initial_reference'
    frames=json.loads((out/'dataset.json').read_text())['frames'] if (out/'dataset.json').exists() else []
    def add_frame(f,image,guide,hit):
        name=f['id'];valid=geometric_support(hit);rgb=np.asarray(Image.open(image).convert('RGB'))
        valid &= np.isfinite(rgb).all(-1)
        if not valid.any():return False
        d=out/'teachers'/name;d.mkdir(parents=True,exist_ok=True)
        photo=d/'rgb.png'
        if image.resolve()!=photo.resolve():shutil.copy2(image,photo)
        np.save(d/'valid.npy',valid);Image.fromarray(np.uint8(valid)*255).save(d/'valid.png');np.save(d/'faces.npy',hit['faces'])
        f=dict(f,file_path=str(photo.relative_to(out)),mask_file=str((d/'valid.npy').relative_to(out)),face_file=str((d/'faces.npy').relative_to(out)),
          mask_preview=str((d/'valid.png').relative_to(out)),guide=str(guide.relative_to(out)),rgb_weight=1.,pixel_confidence=1.,sha256=digest(photo))
        frames.append(f);save(out/'dataset.json',dict(width=size,height=size,seed=args.seed,frames=frames,policy=POLICY));update(out);return True
    if not frames:
        d=out/'teachers/initial_reference';d.mkdir(parents=True,exist_ok=True)
        hit=renderer.render(np.array(initial['K']),np.array(initial['transform_matrix']),size);Image.fromarray(hit['rgb']).save(d/'guide.png')
        if not add_frame(initial,out/'source_front.png',d/'guide.png',hit):raise ValueError('Initial camera has no finite mesh rays')
    # Initialise surface samples before costly image generation; immutable thereafter.
    if not (out/'initial_gaussians.npz').exists():
        fixed,colors,report=sample(mesh,owners,args.spacing,args.max_points,args.seed,args.sigma_factor,args.opacity)
        np.savez_compressed(out/'initial_gaussians.npz',**fixed,colors=colors);save(out/'sampling.json',report)
    if args.prepare_only:
        save(out/'status.json',dict(stage='prepared',candidates=len(cameras),teachers=len(frames),target=args.teachers));return
    raise RuntimeError('Independent-camera comparison is stored in experiments.independent_teachers; use run_local.py for normal generation')
