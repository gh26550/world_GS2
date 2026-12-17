"""Verify a completed production run, separate from unit tests and image quality."""
import argparse,json
from pathlib import Path
import numpy as np
from worldgs3.observation_integrity import require_shared_observations
from worldgs.ply import read_gaussian_ply
from worldgs.prompt_authority import validate_authority

def verify(out,scaffold,prompt,teachers,steps):
    out,scaffold=Path(out),Path(scaffold)
    front=scaffold.with_name(scaffold.name.removesuffix('_scaffold')+'_front')
    request=json.loads((front/'source.request.json').read_text())
    if request.get('prompt')!=prompt:raise ValueError('Initial image received an altered prompt')
    plan=json.loads((scaffold/'planning/scene_plan.json').read_text())
    if plan.get('original_prompt')!=prompt:raise ValueError('Plan prompt differs from initial input')
    validate_authority(plan)
    support_transfer=None
    if plan.get('support_evidence_version')==1:
        assembly=json.loads((scaffold/'assembly.json').read_text());unknown=[]
        for obj in assembly['objects']:
            evidence=obj.get('support_observation',{});decision=evidence.get('decision');basis=obj.get('placement_spec',{}).get('basis')
            if evidence.get('mandatory') is not False:raise ValueError('Image support became an extra semantic requirement')
            if decision=='image_anchor':
                unknown.append(obj['id'])
                if basis=='floor_contact':raise ValueError('Unknown support silently changed to floor contact')
            if decision=='support_surface' and obj['support']!=evidence['selected']['parent_object']:raise ValueError('Supporting instance lost during assembly')
        support_transfer=dict(version=1,verified=True,unknown_support_objects=unknown,scope='data transfer only; hypotheses not certified')
    stages={}
    for name in ['after_front_fit','after_support_placement','before_export']:
        report=json.loads((scaffold/'interference'/(name+'.json')).read_text())
        if not report.get('inspection_always_on') or report.get('semantic_gate') is not False:raise ValueError('Independent interference inspection missing: '+name)
        stages[name]=report['non_support_candidates']
    correction=json.loads((scaffold/'interference/rigid_correction.json').read_text())
    if not correction.get('shape_and_size_preserved'):raise ValueError('Rigid correction altered shape')
    if correction.get('method') in ('joint_object_components_v1','research_support_distance_population_v1'):
        if correction['source_aggregate_after']+1e-12<correction['source_aggregate_before']:raise ValueError('Scene-level source image agreement worsened during joint correction')
        if correction['source_equal_object_after']+1e-12<correction['source_equal_object_before']:raise ValueError('Equal-object source agreement worsened during joint correction')
        if correction['objective_after']>correction['objective_before']+1e-12:raise ValueError('Joint objective worsened')
    elif any(correction['source_iou_after'][key]+1e-12<value for key,value in correction['source_iou_before'].items()):raise ValueError('Source image agreement worsened during rigid correction')
    integrity=require_shared_observations(out)
    if integrity['teachers']!=teachers:raise ValueError('Teacher count differs from run settings')
    train=json.loads((out/'training.json').read_text())
    if not train.get('complete') or train.get('steps')!=steps:raise ValueError('Training incomplete')
    if train.get('method')=='mesh_anchored_covariance_rgb_v2':
        if not train.get('mesh_anchors_unchanged'):raise ValueError('Mesh anchors changed')
        initial=np.load(out/'initial_gaussians.npz');final=np.load(out/'gaussians.npz')
        for key in ['means','quats','face_ids','component_ids','normals']:
            if not np.array_equal(initial[key],final[key]):raise ValueError('Anchor field changed: '+key)
        ratio=final['scales'][:,:2]/initial['scales'][:,:2]
        if ratio.min()<.5-1e-6 or ratio.max()>1.25+1e-6:raise ValueError('Covariance bound violated')
    elif not train.get('all_fixed_fields_unchanged'):raise ValueError('GS fixed geometry changed')
    fields,values=read_gaussian_ply(out/'scene_unity.ply')
    if not len(values) or not np.isfinite(values).all():raise ValueError('Invalid final Unity PLY')
    from .unity_export import convert_values,VERSION,camera_record
    sf,sv=read_gaussian_ply(out/'scene.ply')
    if sf!=fields or not np.array_equal(values,convert_values(sv,sf)):raise ValueError('Unity coordinate conversion mismatch')
    contract=json.loads((out/'coordinate_system.json').read_text())
    if contract['version']!=VERSION:raise ValueError('Unity coordinate contract mismatch')
    uc=json.loads((out/'cameras_unity.json').read_text())
    ds=json.loads((out/'dataset.json').read_text())
    if uc['cameras']!=[camera_record(f) for f in ds['frames']]:raise ValueError('Unity camera export mismatch')
    for name in ['source_front.png','scene_mesh.glb','front_render.png']:
        if not (out/name).is_file():raise ValueError('Output missing: '+name)
    return dict(passed=True,scope='prompt to final output integrity',initial_prompt_unmodified=True,additional_prompt_requirements=False,teachers=teachers,steps=steps,ply_vertices=len(values),visual_quality_pass=None,prompt_adherence_pass=None,interference_stage_counts=stages,unresolved_surface_events=stages['before_export'],rigid_shape_preserved=True,support_evidence_transfer=support_transfer)

def main():
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('scaffold');p.add_argument('--prompt',required=True);p.add_argument('--teachers',type=int,default=200);p.add_argument('--steps',type=int,default=4000);a=p.parse_args()
    try:report=verify(a.output,a.scaffold,a.prompt,a.teachers,a.steps)
    except (ValueError,KeyError,OSError) as error:report=dict(passed=False,error=str(error),scope='prompt to final output integrity')
    (Path(a.output)/'end_to_end.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
