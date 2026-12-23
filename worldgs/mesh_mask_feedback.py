"""One bounded source-mask/mesh feedback round, shared by normal and mesh-only runs."""
import copy,json,hashlib
from pathlib import Path


def assemble_with_feedback(plan,folder,job,backend,segment,reconstruct,environment):
    from .learned_scene import assemble,run_worker,backend_environment
    folder=Path(folder);worker=Path(__file__).with_name('asset_worker.py')
    input_plan=copy.deepcopy(plan)
    result=assemble(plan,folder,front_fit=True)
    before=json.loads((folder/'source_mesh_consistency.json').read_text())
    (folder/'source_mesh_consistency.before_feedback.json').write_text(json.dumps(before,indent=2))
    def signatures():
        return {o['id']:hashlib.sha256((folder/'assets'/o['id']/'full_scene_mask.png').read_bytes()).hexdigest() for o in plan['objects']}
    original=signatures()
    run_worker([segment,worker,'repair_masks',folder/'asset_job.json','--root',backend],folder/'logs/mesh_mask_feedback.log',backend_environment(segment,environment))
    revised=signatures();changed=[key for key in original if original[key]!=revised[key]]
    if changed:
        from .learned_scene import prepare_reconstruction_inputs
        updated=prepare_reconstruction_inputs(input_plan,folder,job,backend,segment,environment)
        job.clear();job.update(updated)
        run_worker([reconstruct,worker,'reconstruct',folder/'asset_job.json','--root',backend],folder/'logs/mesh_mask_reconstruct.log',backend_environment(reconstruct,environment),cwd=backend)
        plan.clear();plan.update(input_plan)
        result=assemble(plan,folder,front_fit=True)
    after=json.loads((folder/'source_mesh_consistency.json').read_text())
    active={entry['id'] for entry in job['objects']}
    report=dict(version=1,rounds=1,changed_masks=changed,changed_units_reconstructed=[key for key in changed if key in active],
                before=before['objects'],after=after['objects'],
                policy='Original RGB and exclusive source pixels authoritative; mesh disagreement selects SAM seed locations only; no mesh-driven mask replacement',
                source_camera_shared=True,extra_generated_rgb=False,automatic_pass_threshold_relaxation=False)
    (folder/'mesh_mask_feedback.json').write_text(json.dumps(report,indent=2))
    return result
