"""Prompt -> whole-room reference -> fixed mesh -> camera teachers -> RGB-only GS."""
import json,shutil,time,os
from pathlib import Path
import numpy as np
from PIL import Image
from worldgs3.common import save,digest,fingerprint
from worldgs3.policy import POLICY,geometric_support
from worldgs3.review import update

def run(args):
    from worldgs.local_room import create_local_proxy,load_proxy
    from worldgs.mesh_scene import MeshRenderer
    from worldgs.object_cameras import object_camera_plan
    from worldgs.appearance_geometry import depth_condition
    from worldgs.render_utils import boundaries
    from worldgs.local_runtime import LocalRuntime
    from worldgs3.sampling import sample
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
        from worldgs3.preflight import check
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
    if args.reuse_teachers:
        old=Path(args.reuse_teachers).resolve()
        if digest(old/'scene_mesh.glb')!=snapshot['mesh_sha256'] or digest(old/'source_front.png')!=snapshot['reference_sha256']:raise ValueError('Reused teachers must have identical mesh and initial reference')
        previous=json.loads((old/'experiment.json').read_text());lookup={f['id']:f for f in previous['cameras']};rows=json.loads((old/'assessment.json').read_text())['views'];existing={f['id'] for f in frames}
        for row in rows:
            if len(frames)>=args.teachers:break
            name=row['camera']
            if name in existing or name not in lookup:continue
            directory=old/'references'/name;photo=old/row['image']
            # Never relabel a mesh-only placeholder as a generated teacher.
            if not photo.exists() or not list(directory.glob('attempt_*.png')):continue
            f=lookup[name];hit=renderer.render(np.array(f['K']),np.array(f['transform_matrix']),size)
            d=out/'teachers'/name;d.mkdir(parents=True,exist_ok=True);Image.fromarray(hit['rgb']).save(d/'guide.png')
            if add_frame(f,photo,d/'guide.png',hit):existing.add(name)
        save(out/'reused_teachers.json',dict(source=str(old),count=len(frames)-1,old_masks_used=False,old_acceptance_gate_used=False))
    style_image=out/'source_front.png'
    if getattr(args,'teacher_conditioning','target_camera')=='target_camera':
        from worldgs.appearance_reference import appearance_atlas
        style_image=out/'source_material_atlas.png'
        appearance_atlas(Image.open(out/'source_front.png'),args.seed).save(style_image)
    existing={f['id'] for f in frames};skips=[];start=time.monotonic()
    if len(frames)<args.teachers:
      with LocalRuntime(out/'logs',image_model='base') as runtime:
        for frame in cameras:
            if len(frames)>=args.teachers:break
            if frame['id'] in existing:continue
            name=frame['id'];d=out/'teachers'/name;d.mkdir(parents=True,exist_ok=True)
            hit=renderer.render(np.array(frame['K']),np.array(frame['transform_matrix']),size)
            if not geometric_support(hit).any():skips.append(dict(camera=name,reason='No finite positive mesh-ray depth'));continue
            Image.fromarray(hit['rgb']).save(d/'guide.png');Image.fromarray(depth_condition(hit['depth'])).save(d/'depth.png');Image.fromarray(boundaries(hit,owners)).save(d/'boundary.png')
            save(out/'status.json',dict(stage='teacher_generation',camera=name,teachers=len(frames),target=args.teachers))
            text=('Render one photorealistic view of the SAME room. Image 1 fixes target camera, perspective, furniture positions, silhouettes and occlusions. '
              'Image 2 supplies material identity and lighting only; do not copy its camera. Match the depth and boundary guides. '
              'Replace simple floor and wall shading with realistic materials and illumination consistent with Image 2. Do not add, remove or move furniture. '+original.get('prompt',args.prompt))
            if getattr(args,'teacher_conditioning','target_camera')=='target_camera':
                from worldgs3.conditioning import target_camera_context
                plan_file=out/'planning/aligned_scene_plan.json'
                if not plan_file.exists():plan_file=out/'planning/image_room_plan.json'
                scene_plan=json.loads(plan_file.read_text()) if plan_file.exists() else {}
                text=target_camera_context(scene_plan,layout['components'],owners,hit['faces'])
            if getattr(args,'teacher_conditioning','target_camera')=='geometry_appearance':
                text=('The source photograph supplies appearance and room identity. The depth and boundary maps supply this camera and the fixed scene layout. Preserve the same objects, positions and occlusion. Material detail need not copy individual texture marks. Do not copy the source camera. '+original.get('prompt',args.prompt))
            runtime.generate(d/'guide.png',style_image,text,args.seed+100003+len(frames)*103,d/'rgb.png',size,
               kind='edit' if getattr(args,'teacher_conditioning','target_camera')=='geometry_appearance' else 'structure',depth_guide=d/'depth.png',edge_guide=d/'boundary.png',
               generation_options=dict(sampling_steps=args.teacher_steps,denoise=args.teacher_denoise,preserve_observed=False,conditioning='geometry_appearance_v1' if getattr(args,'teacher_conditioning','target_camera')=='geometry_appearance' else ('target_camera_v1' if getattr(args,'teacher_conditioning','target_camera')=='target_camera' else 'mesh_rgb_v1')))
            add_frame(frame,d/'rgb.png',d/'guide.png',hit)
            print(f'Teachers {len(frames)}/{args.teachers}: {name}; no appearance rejection',flush=True)
    save(out/'collection.json',dict(teachers=len(frames),target=args.teachers,seconds_this_invocation=time.monotonic()-start,skipped=skips,
      stop='target_reached' if len(frames)>=args.teachers else 'camera_pool_exhausted',semantic_validation='not used as training gate',source=snapshot))
    if len(frames)<args.teachers:raise RuntimeError('Not enough cameras with mesh-visible pixels; increase --camera-budget and use a new output. Existing teachers preserved.')
    # Runtime context has closed; image models do not compete with the GS trainer for VRAM.
    save(out/'status.json',dict(stage='appearance_proposals_ready',proposals=len(frames),not_training_observations=True))
    return
