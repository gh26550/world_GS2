"""Rebuild a source-image scaffold through the production mesh feedback path.

Unchanged source-image object reconstructions are reused. Changed mask/assembly
units are reconstructed by SAM3D. No new RGB, teachers or GS training.
"""
import argparse,hashlib,json,os,shutil,time
from pathlib import Path


def run(source,output,planner_model='Qwen/Qwen3.5-4B',reconstruct_all=False):
    from worldgs.scene_relations import prepare
    from worldgs.mask_handoff import export_original_masks,asset_inputs_current
    from worldgs.learned_scene import backend_paths,run_worker,backend_environment
    from worldgs.mesh_mask_feedback import assemble_with_feedback
    from worldgs.front_alignment import ensure_front_geometry,audit_front
    from worldgs.teacher_geometry import mesh_digest
    from worldgs.local_room import load_proxy
    from worldgs.mesh_scene import MeshRenderer
    import numpy as np
    from PIL import Image
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Use a new output for mesh reconstruction: '+str(output))
    start=time.monotonic();output.mkdir(parents=True)
    for name in ('assets','planning','materials','room_images'):
        shutil.copytree(source/name,output/name)
    for name in ('source_front.png','front_pointmap.npz','front_pointmap_source.json','front_depth_da3.npy'):
        if (source/name).exists():shutil.copy2(source/name,output/name)
    (output/'logs').mkdir()
    plan=json.loads((source/'planning/scene_plan.json').read_text())
    if (source/'room_calibration.json').exists():
        plan['room']['size']=json.loads((source/'room_calibration.json').read_text())['original_size']
    (output/'planning/input_scene_plan.json').write_text(json.dumps(plan,indent=2))
    prepare(plan,output,planner_model)
    (output/'planning/scene_plan.json').write_text(json.dumps(plan,indent=2))
    seed=json.loads((source/'asset_job.json').read_text())['seed']
    job=dict(seed=seed,objects=[dict(id=o['id'],label=o['label'],folder=str(output/'assets'/o['id'])) for o in plan['objects']])
    (output/'asset_job.json').write_text(json.dumps(job,indent=2))
    export_original_masks(job['objects'])
    if reconstruct_all:
        for obj in plan['objects']:(output/'assets'/obj['id']/'asset.json').unlink(missing_ok=True)
    backend,segment,reconstruct,_=backend_paths();worker=Path(__file__).resolve().parents[1]/'worldgs/asset_worker.py';env=os.environ.copy()
    run_worker([segment,worker,'repair_masks',output/'asset_job.json','--root',backend],output/'logs/mask_repair.log',backend_environment(segment,env))
    from worldgs.learned_scene import prepare_reconstruction_inputs
    job=prepare_reconstruction_inputs(plan,output,job,backend,segment,env)
    if any(not asset_inputs_current(output/'assets'/o['id'],seed,require_pose=True) for o in plan['objects']):
        run_worker([reconstruct,worker,'reconstruct',output/'asset_job.json','--root',backend],output/'logs/reconstruct.log',backend_environment(reconstruct,env),cwd=backend)
    ensure_front_geometry(output)
    mesh,components,owners,layout=assemble_with_feedback(plan,output,job,backend,segment,reconstruct,env)
    size=Image.open(output/'source_front.png').size[0];K=plan['reference_intrinsics'];pose=plan['front_alignment']['camera_to_world']
    (output/'scene.json').write_text(json.dumps(dict(size=size,K=K,frames=[dict(K=K,transform_matrix=pose)],mesh_digest=mesh_digest(mesh.vertices,mesh.faces))))
    audit_front(output)
    m,l,owner=load_proxy(output)
    Image.fromarray(MeshRenderer(m,l['components'],owner).render(np.asarray(K),np.asarray(pose),size)['rgb']).save(output/'front_mesh.png')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=dict(source=str(source),output=str(output),seed=seed,prompt=plan.get('original_prompt'),source_image_sha256=sha(output/'source_front.png'),initial_image_unchanged=sha(source/'source_front.png')==sha(output/'source_front.png'),seconds=time.monotonic()-start,reconstruct_all=reconstruct_all,unchanged_object_mesh_cache_allowed=not reconstruct_all,gs_training=False,teachers_generated=False,geometry_pipeline_version=20)
    (output/'mesh_rebuild_complete.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-scaffold',required=True);p.add_argument('--output',required=True)
    p.add_argument('--planner-model',default='Qwen/Qwen3.5-4B');p.add_argument('--reconstruct-all',action='store_true')
    a=p.parse_args();run(a.source_scaffold,a.output,a.planner_model,a.reconstruct_all)
