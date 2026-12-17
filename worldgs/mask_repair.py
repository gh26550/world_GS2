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
    model=processor=None;reports=[]
    for source,rows in collect(entries).items():
        masks=[row[1] for row in rows];union=np.sum(masks,axis=0)
        image=Image.open(source).convert('RGB');state=None;events=[]
        for i,(identity,original,record,folder) in enumerate(rows):
            others=(union-original.astype(int))>0
            contested=original & others
            if not contested.any():continue
            if not record.get('source_mask'):
                events.append(dict(id=identity,changed=False,reason='original_mask_provenance_unavailable'));continue
            if model is None:
                import sys
                sys.path.insert(0,str(Path(root).parent/'sam3'))
                from sam3.model_builder import build_sam3_image_model
                from sam3.model.sam3_image_processor import Sam3Processor
                model=build_sam3_image_model(checkpoint_path=str(Path(root).parent/'sam3/checkpoints/sam3.pt'),device='cuda',eval_mode=True,enable_inst_interactivity=True)
                processor=Sam3Processor(model,device='cuda')
            if state is None:state=processor.set_image(image)
            positive=original & ~others
            if not positive.any():
                events.append(dict(id=identity,changed=False,reason='no_exclusive_positive_evidence'));continue
            y,x=np.unravel_index(distance_transform_edt(positive).argmax(),positive.shape)
            points=[[int(x),int(y)]];labels=[1]
            # Negative clicks are exclusively owned pixels, never guessed hidden shape.
            for j,other in enumerate(masks):
                negative=other & ~original
                if j!=i and negative.any() and binary_dilation(original,iterations=3)[negative].any():
                    yy,xx=np.unravel_index(distance_transform_edt(negative).argmax(),negative.shape)
                    points.append([int(xx),int(yy)]);labels.append(0)
            ys,xs=np.where(original);box=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1])
            candidates=[]
            import torch
            with torch.inference_mode():
                for count in sorted(set([min(2,len(points)),len(points)])):
                    raw,_,_=model.predict_inst(state,point_coords=np.asarray(points[:count]),point_labels=np.asarray(labels[:count]),box=box,multimask_output=True)
                    candidates.extend(np.asarray(raw)>0)
            repaired=choose(original,candidates,others);changed=not np.array_equal(original,repaired)
            event=dict(id=identity,changed=changed,shared_before=int(contested.sum()),shared_after=int((repaired & others).sum()),positive_negative_points=points,point_labels=labels)
            if changed:
                original_path=folder/'original_scene_mask.png'
                if not original_path.exists():Image.fromarray(original.astype('uint8')*255).save(original_path)
                effective=folder/'repaired_scene_mask.png';Image.fromarray(repaired.astype('uint8')*255).save(effective)
                certificate=dict(version=1,original_source_mask_sha256=record.get('source_mask_sha256'),source_sha256=file_sha(source),effective_sha256=file_sha(effective),event=event)
                (folder/'mask_repair.json').write_text(json.dumps(certificate,indent=2))
                # Re-export all crop/full inputs through the same validated handoff.
                from mask_handoff import export_original_masks
                export_original_masks([dict(id=identity,folder=str(folder))])
                union=union-original.astype(int)+repaired.astype(int);masks[i]=repaired
            events.append(event)
        path=rows[0][3].parent.parent/'planning'/('mask_repair_'+hashlib.sha256(source.read_bytes()).hexdigest()[:12]+'.json')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(dict(version=1,events=events,policy='local shared-boundary retries; original fallback; no semantic additions'),indent=2));reports.append(str(path))
    audit_masks(entries)
    return reports
