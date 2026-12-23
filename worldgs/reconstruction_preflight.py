"""Source-evidence input repair before SAM3D; no room/category-specific rules."""
import copy,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image


def mask_stats(mask):
    y,x=np.where(mask)
    if not len(x):return dict(pixels=0,span=[0,0],valid=False)
    span=[int(x.max()-x.min()),int(y.max()-y.min())]
    return dict(pixels=int(len(x)),span=span,valid=min(span)>=2)


def iou(a,b):
    return float((a&b).sum()/max((a|b).sum(),1))


def box_iou(a,b):
    a,b=np.asarray(a),np.asarray(b);inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter,1))


def load_rows(job):
    try:from .mask_handoff import asset_inputs_current,read_effective_mask
    except ImportError:from mask_handoff import asset_inputs_current,read_effective_mask
    if not job.get('objects'):raise ValueError('No reconstruction objects supplied')
    rows=[]
    seen=set()
    for entry in job['objects']:
        if entry.get('instance_of'):
            if entry['instance_of'] not in seen:raise ValueError('Asset instance source must precede its instances: '+entry['id'])
            seen.add(entry['id']);continue
        seen.add(entry['id'])
        folder=Path(entry['folder']);base=folder.parent.parent
        planfile=base/'planning/scene_plan.json'
        plan=json.loads(planfile.read_text()) if planfile.exists() else {}
        obj=next((o for o in plan.get('objects',[]) if o['id']==entry['id']),{})
        rec=json.loads((folder/'source.json').read_text()) if (folder/'source.json').exists() else {}
        source=base/rec.get('source_image','')
        full=folder/'full_scene_mask.png';path=full if source.is_file() and full.exists() else folder/'mask.png'
        with Image.open(path) as im:mask=np.asarray(im.convert('L'))>127
        if source.is_file() and rec.get('source_mask'):
            image,verified=read_effective_mask(source,rec,base,folder)
            image.close()
            if not np.array_equal(mask,verified):raise ValueError('Effective/source mask mismatch: '+entry['id'])
        box=None
        if source.is_file() and rec.get('source_box') is not None:
            with Image.open(source) as image:box=(np.asarray(rec['source_box'])*np.tile(image.size,2)).tolist()
        observation=obj.get('support_observation',{});selected=observation.get('selected',{})
        parent=selected.get('parent_object',selected.get('parent'))
        if selected.get('confidence')!='observed' or parent=='unknown':parent=None
        locked=bool(obj.get('size_locked') or obj.get('mount_height_locked') or obj.get('placement_spec',{}).get('numeric_locked') or obj.get('placement_spec',{}).get('source')=='prompt')
        rows.append(dict(id=entry['id'],entry=entry,folder=folder,source=source,record=rec,mask=mask,box=box,parent=parent,state=selected.get('state'),locked=locked,cached=asset_inputs_current(folder,job['seed'],require_pose=source.is_file()),before=mask_stats(mask)))
    return rows


def duplicate_aliases(rows):
    parents={r['id']:r['id'] for r in rows};lookup={r['id']:r for r in rows};pairs=[]
    def root(key):
        while parents[key]!=key:key=parents[key]
        return key
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if a['locked'] or b['locked'] or not a['state'] or a['state']!=b['state'] or not a['parent'] or a['parent']!=b['parent'] or a['source'].resolve()!=b['source'].resolve():continue
            if a['box'] is None or b['box'] is None or a['mask'].shape!=b['mask'].shape:continue
            if not mask_stats(a['mask'])['valid'] or not mask_stats(b['mask'])['valid']:continue
            overlap=box_iou(a['box'],b['box']);similarity=iou(a['mask'],b['mask'])
            if overlap<.90 or similarity<.90:continue
            ra,rb=root(a['id']),root(b['id'])
            # Prefer an already certified reconstruction, otherwise source order.
            if lookup[rb]['cached'] and not lookup[ra]['cached']:ra,rb=rb,ra
            parents[rb]=ra
            pairs.append(dict(a=a['id'],b=b['id'],box_iou=overlap,mask_iou=similarity,shared_parent=a['parent']))
    return {key:root(key) for key in parents if root(key)!=key},pairs


def choose_candidate(row,candidates):
    box=row['box'];best=None;score=-1
    if box is None:return None
    for mask,confidence in candidates:
        mask=np.asarray(mask,bool)
        if mask.shape!=row['mask'].shape or not mask_stats(mask)['valid']:continue
        y,x=np.where(mask);bounds=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
        overlap=box_iou(bounds,box);inside=((x>=box[0])&(x<box[2])&(y>=box[1])&(y<box[3])).mean()
        if overlap<.50 or inside<.80:continue
        rank=overlap*float(confidence)
        if rank>score:best=(mask,float(confidence),overlap);score=rank
    return best


def repair(job,root,candidate_factory=None):
    """Audit every object; resegment only invalid masks. No dilation/box fill."""
    try:from .mask_handoff import file_sha,export_original_masks
    except ImportError:from mask_handoff import file_sha,export_original_masks
    base=Path(job['objects'][0]['folder']).parent.parent;directory=base/'reconstruction_preflight';directory.mkdir(exist_ok=True)
    rows=load_rows(job);invalid=[r for r in rows if not r['before']['valid']];repaired=[];unresolved=[];model=processor=None;states={}
    def infer(row):
        nonlocal model,processor
        if candidate_factory:return candidate_factory(row)
        if model is None:
            import sys
            sys.path.insert(0,str(Path(root).parent/'sam3'))
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            model=build_sam3_image_model(checkpoint_path=str(Path(root).parent/'sam3/checkpoints/sam3.pt'),device='cuda',eval_mode=True,enable_inst_interactivity=True)
            processor=Sam3Processor(model,device='cuda')
        import torch
        key=str(row['source'].resolve())
        with torch.inference_mode():
            if key not in states:
                with Image.open(row['source']) as image:states[key]=processor.set_image(image.convert('RGB'))
            masks,scores,_=model.predict_inst(states[key],box=np.asarray(row['box']),multimask_output=True)
        masks=masks.detach().cpu().numpy() if hasattr(masks,'detach') else np.asarray(masks)
        scores=scores.detach().cpu().numpy() if hasattr(scores,'detach') else np.asarray(scores)
        return list(zip(masks.reshape(-1,*row['mask'].shape)>0,scores.reshape(-1)))
    for row in invalid:
        if not row['source'].is_file() or row['box'] is None:
            unresolved.append(dict(id=row['id'],reason='Missing original-image box evidence'));continue
        checkpoint=Path(root).parent/'sam3/checkpoints/sam3.pt'
        request=dict(version=1,source_sha256=file_sha(row['source']),input_mask_sha256=hashlib.sha256(row['mask'].tobytes()).hexdigest(),box=row['box'],model_path=str(checkpoint.resolve()),model_stat=[checkpoint.stat().st_size,checkpoint.stat().st_mtime_ns] if checkpoint.exists() else None)
        certificate=directory/(row['id']+'_candidate.json');candidate_file=directory/(row['id']+'_candidate.png');proposal=None
        try:cached=json.loads(certificate.read_text()) if certificate.exists() else {}
        except (ValueError,OSError):cached={}
        if cached.get('request')==request and candidate_file.exists() and cached.get('mask_sha256')==file_sha(candidate_file):
            with Image.open(candidate_file) as image:proposal=choose_candidate(row,[(np.asarray(image)>127,cached['confidence'])])
        try:
            if proposal is None:proposal=choose_candidate(row,infer(row))
        except Exception as error:
            unresolved.append(dict(id=row['id'],reason=type(error).__name__+': '+str(error)));continue
        if proposal is None:
            unresolved.append(dict(id=row['id'],reason='No source-box-consistent, nondegenerate SAM mask'));continue
        mask,confidence,overlap=proposal;row['mask']=mask;row['candidate']=True
        Image.fromarray(np.uint8(mask)*255).save(candidate_file)
        temporary=certificate.with_suffix('.tmp.json');temporary.write_text(json.dumps(dict(request=request,confidence=confidence,mask_sha256=file_sha(candidate_file)),indent=2));temporary.replace(certificate)
        repaired.append(dict(id=row['id'],before=row['before'],after=mask_stats(mask),confidence=confidence,source_box_iou=overlap))
    aliases,pairs=duplicate_aliases(rows)
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if a['source'].resolve()!=b['source'].resolve() or a['box'] is None or b['box'] is None or a['mask'].shape!=b['mask'].shape:continue
            if box_iou(a['box'],b['box'])>=.90 and iou(a['mask'],b['mask'])>=.90 and (a['locked'] or b['locked'] or not a['state'] or a['state']!=b['state'] or not a['parent'] or a['parent']!=b['parent']):
                unresolved.append(dict(id=a['id']+'/'+b['id'],reason='Duplicate image region has explicit geometry constraints or missing/conflicting support evidence'))
    report=dict(version=1,objects=[dict(id=r['id'],before=r['before'],after=mask_stats(r['mask']),cached_before=r['cached']) for r in rows],aliases=aliases,duplicate_evidence=pairs,resegmented=repaired,unresolved=unresolved,passed=not unresolved,policy='Same source image, observed shared support, box IoU >=0.90 and mask IoU >=0.90; keep original observations as aliases. Independent masks are never filled or dilated.',cache_policy='Existing valid canonical inputs and generated meshes unchanged')
    plan_path=base/'planning/scene_plan.json'
    if plan_path.exists():report['previous_aliases']=json.loads(plan_path.read_text()).get('reconstruction_preflight_aliases',{})
    path=base/'reconstruction_preflight.json'
    if path.exists():
        history=directory/'audit_history';history.mkdir(exist_ok=True);data=path.read_bytes();(history/(hashlib.sha256(data).hexdigest()[:16]+'.json')).write_bytes(data)
    report['shared_instances']=[dict(id=e['id'],source=e['instance_of']) for e in job['objects'] if e.get('instance_of')]
    path.write_text(json.dumps(report,indent=2))
    if unresolved:raise ValueError('Reconstruction input repair unresolved: '+', '.join(r['id'] for r in unresolved)+'; inspect '+str(path))
    for row in rows:
        if not row.get('candidate') or row['id'] in aliases:continue
        folder=row['folder'];record=row['record'];effective=folder/'repaired_scene_mask.png'
        if not (folder/'original_scene_mask.png').exists():Image.fromarray(np.uint8(np.asarray(Image.open(folder/'full_scene_mask.png'))>127)*255).save(folder/'original_scene_mask.png')
        Image.fromarray(np.uint8(row['mask'])*255).save(effective)
        certificate=dict(version=2,original_source_mask_sha256=record.get('source_mask_sha256'),source_sha256=file_sha(row['source']),effective_sha256=file_sha(effective),group_inputs=record.get('source_mask_members'),event=dict(id=row['id'],method='source_box_sam_resegmentation',preflight=True))
        (folder/'mask_repair.json').write_text(json.dumps(certificate,indent=2));export_original_masks([row['entry']])
    return report


def apply_result(plan,job,report):
    if not report.get('passed'):raise ValueError('Unresolved reconstruction inputs cannot be applied')
    changes=report.get('aliases',{});hierarchy=plan.setdefault('image_hierarchy',{});aliases=hierarchy.setdefault('aliases',{o['id']:o['id'] for o in plan['objects']})
    if changes:
        hierarchy.setdefault('original_objects',copy.deepcopy(plan['objects']))
        for key,parent in changes.items():
            for old,root in list(aliases.items()):
                if root==key:aliases[old]=parent
            aliases[key]=parent
        def mapped(value):
            if isinstance(value,str):return aliases.get(value,value)
            if isinstance(value,list):return [mapped(x) for x in value]
            if isinstance(value,dict):return {k:mapped(v) for k,v in value.items()}
            return value
        for key in ['requirements','relations','schema_normalizations']:
            if key in plan:plan[key]=mapped(plan[key])
        plan['objects']=[o for o in plan['objects'] if o['id'] not in changes]
        for obj in plan['objects']:obj['support']=aliases.get(obj.get('support'),obj.get('support','floor'))
        groups={}
        for key,parent in aliases.items():groups.setdefault(parent,[]).append(key)
        hierarchy['groups']=groups
    plan.setdefault('reconstruction_preflight_aliases',{}).update(changes)
    plan['reconstruction_preflight_version']=1
    active={o['id'] for o in plan['objects']};job=dict(job,objects=[entry for entry in job['objects'] if entry['id'] in active])
    return job


def validate_inputs(job):
    rows=load_rows(job);bad=[dict(id=r['id'],**r['before']) for r in rows if not r['before']['valid']]
    base=Path(job['objects'][0]['folder']).parent.parent;path=base/'reconstruction_input_validation.json'
    path.write_text(json.dumps(dict(passed=not bad,checked=len(rows),invalid=bad,minimum_xy_span=2,shared_instances=[dict(id=e['id'],source=e['instance_of']) for e in job['objects'] if e.get('instance_of')]),indent=2))
    if bad:raise ValueError('SAM3D mask bounds invalid before model loading: '+', '.join(r['id'] for r in bad)+'; inspect '+str(path))
    return rows
