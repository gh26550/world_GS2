"""Local SAM retries with immutable originals and conservative evidence guards."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation,distance_transform_edt

def choose(original,candidates,others):
    shared=original & others
    band=binary_dilation(shared,iterations=3)
    core=original & ~band
    baseline=int(shared.sum());best=original;score=baseline
    for proposal in candidates:
        proposal=np.asarray(proposal,bool)
        if proposal.shape!=original.shape:continue
        # Editing is local to contested boundaries; retain all uncontested detail.
        trial=np.where(shared,proposal,original)
        if not trial.any() or not np.all(trial[core]):continue
        conflicts=int((trial & others).sum())
        changed=int((trial ^ original).sum())
        value=conflicts+.1*changed
        if value<score:best,score=trial,value
    return best

def repair(entries,root):
    from scene_mask_audit import collect,audit_masks
    from mask_handoff import file_sha
    try:
        from mask_ownership import prompt_points,joint_ownership
    except ModuleNotFoundError:
        from .mask_ownership import prompt_points,joint_ownership
    from mask_handoff import export_original_masks
    export_original_masks(entries)
    model=processor=None;reports=[]
    for source,rows in collect(entries).items():
        masks=[row[1] for row in rows];union=np.sum(masks,axis=0)
        try:from mask_repair_cache import completed as repair_completed,store as store_repair
        except ModuleNotFoundError:from .mask_repair_cache import completed as repair_completed,store as store_repair
        image=Image.open(source).convert('RGB');state=None;events=[];proposals=[]
        base=rows[0][3].parent.parent;projected={}
        feedback=base/'source_visible_ownership.npz';audit=base/'source_mesh_consistency.json'
        if feedback.exists() and audit.exists() and json.loads(audit.read_text()).get('source_sha256')==file_sha(source):
            with np.load(feedback) as data:visible=data['owners'];names=data['names'].tolist()
            if visible.shape==masks[0].shape:projected={name:visible==n for n,name in enumerate(names)}
        feedback_valid=bool(projected)
        if repair_completed(source,rows,feedback_valid):
            print('Reused completed source-mask repair: '+source.name,flush=True)
            continue
        for i,(identity,original,record,folder) in enumerate(rows):
            others=(union-original.astype(int))>0
            contested=original & others
            projection=projected.get(identity)
            mismatch=projection is not None and bool((original & ~projection).any())
            if not contested.any() and not mismatch:proposals.append([]);events.append(dict(id=identity,reason='no_shared_or_reprojection_disagreement'));continue
            if not record.get('source_mask'):
                proposals.append([]);events.append(dict(id=identity,changed=False,reason='original_mask_provenance_unavailable'));continue
            if model is None:
                import sys
                sys.path.insert(0,str(Path(root).parent/'sam3'))
                from sam3.model_builder import build_sam3_image_model
                from sam3.model.sam3_image_processor import Sam3Processor
                model=build_sam3_image_model(checkpoint_path=str(Path(root).parent/'sam3/checkpoints/sam3.pt'),device='cuda',eval_mode=True,enable_inst_interactivity=True)
                processor=Sam3Processor(model,device='cuda')
            if state is None:state=processor.set_image(image)
            points,labels=prompt_points(original,others,projection)
            if not points:
                proposals.append([]);events.append(dict(id=identity,reason='no_exclusive_positive_evidence'));continue
            ys,xs=np.where(original);box=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1])
            candidates=[]
            import torch
            with torch.inference_mode():
                for count in sorted(set([min(2,len(points)),len(points)])):
                    raw,_,_=model.predict_inst(state,point_coords=np.asarray(points[:count]),point_labels=np.asarray(labels[:count]),box=box,multimask_output=True)
                    if hasattr(raw,'detach'):raw=raw.detach().cpu().numpy()
                    candidates.extend((np.asarray(raw)>0).reshape(-1,*original.shape))
            proposals.append(candidates)
            events.append(dict(id=identity,positive_negative_points=points,point_labels=labels,reprojection_used=projection is not None))
        repairs,summary=joint_ownership(masks,proposals)
        for (identity,original,record,folder),repaired,event in zip(rows,repairs,events):
            changed=not np.array_equal(original,repaired)
            event.update(changed=changed,changed_pixels=int((repaired ^ original).sum()))
            if not changed:continue
            original_path=folder/'original_scene_mask.png'
            if not original_path.exists():Image.fromarray(original.astype('uint8')*255).save(original_path)
            effective=folder/'repaired_scene_mask.png';Image.fromarray(repaired.astype('uint8')*255).save(effective)
            certificate=dict(version=2,original_source_mask_sha256=record.get('source_mask_sha256'),source_sha256=file_sha(source),effective_sha256=file_sha(effective),group_inputs=record.get('source_mask_members'),event=event)
            (folder/'mask_repair.json').write_text(json.dumps(certificate,indent=2))
            from mask_handoff import export_original_masks
            export_original_masks([dict(id=identity,folder=str(folder))])
        path=rows[0][3].parent.parent/'planning'/('mask_repair_'+hashlib.sha256(source.read_bytes()).hexdigest()[:12]+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            archive=path.parent/'mask_repair_rounds';archive.mkdir(exist_ok=True);(archive/(str(len(list(archive.glob('*.json')))+1).zfill(3)+'.json')).write_text(path.read_text())
        path.write_text(json.dumps(dict(version=2,events=events,summary=summary,policy='simultaneous source ownership; uncertain pixels retained; reprojection only selects SAM seeds; no hidden completion'),indent=2));reports.append(str(path))
        # Persist hashes after export so identical resume does not carve masks again.
        refreshed=collect(entries).get(source,[])
        store_repair(source,refreshed,feedback_valid)
    audit_masks(entries)
    return reports
