"""Isolated workers for the installed SAM3/SAM3D environments.

This file intentionally depends only on each backend's own environment. It is
launched by argument arrays, never a model-generated shell command.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def segment(job, root):
    from mask_handoff import export_original_masks
    handled=export_original_masks(job['objects'])
    remaining=[entry for entry in job['objects'] if entry['id'] not in handled]
    if not remaining:
        try:
            from scene_mask_audit import audit_masks
        except ModuleNotFoundError:
            from worldgs.scene_mask_audit import audit_masks
        audit_masks(job['objects'])
        return
    import torch
    sys.path.insert(0,str(root.parent/'sam3'))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(checkpoint_path=str(root.parent/'sam3/checkpoints/sam3.pt'),device='cuda',eval_mode=True,enable_inst_interactivity=True)
    processor = Sam3Processor(model,confidence_threshold=.35,device='cuda')
    from instance_segmentation import run as segment_instances
    handled.update(segment_instances(remaining,model))
    for entry in job['objects']:
        folder = Path(entry['folder'])
        if entry['id'] in handled:continue
        if (folder/'segmentation.json').exists():
            continue
        errors=[]
        candidates=sorted(folder.glob('candidate_*.png'))
        if re.search(r'bookcase|bookshelf',entry['label'],re.I):
            def aspect(path):
                with Image.open(path) as image:
                    return image.width/image.height
            candidates=sorted(candidates,key=aspect)
        supplied=folder/'reference_asset.png'
        if supplied.exists():
            candidates=[supplied]
        for candidate in candidates:
            image = Image.open(candidate).convert('RGB')
            target_box = None
            source_path = folder/'source.json'
            if candidate == supplied and source_path.exists():
                record = json.loads(source_path.read_text())
                scene_path = folder.parent.parent/record['source_image']
                with Image.open(scene_path) as original:
                    dims = np.asarray(original.size)
                box = np.asarray(record['source_box'])
                lo = np.floor(box[:2]*dims).astype(int)
                hi = np.ceil(box[2:]*dims).astype(int)
                pad = np.maximum(2,np.rint((hi-lo)*.06).astype(int))
                start = np.maximum(lo-pad,0)
                end = np.minimum(hi+pad,dims)
                factor = (np.asarray(image.size)-64)/(end-start)
                target_box = np.r_[32+(lo-start)*factor,32+(hi-start)*factor]
            prompts=[entry['label']]
            if re.search(r'armchair',entry['label'],re.I):prompts.append('chair')
            for text_prompt in prompts:
                with torch.inference_mode():
                    state = processor.set_image(image)
                    state = processor.set_text_prompt(prompt=text_prompt,state=state)
                masks=state.get('masks')
                if masks is not None and len(masks):break
            if target_box is not None:
                x0,y0,x1,y1 = target_box
                with torch.inference_mode():
                    state = processor.set_image(image)
                    state = processor.add_geometric_prompt(
                        [(x0+x1)/2/image.width,(y0+y1)/2/image.height,
                         (x1-x0)/image.width,(y1-y0)/image.height],True,state)
            masks = state.get('masks')
            if (masks is None or not len(masks)) and candidate==supplied:
                # source_crop adds a known 32px white margin around a detected object.
                # Use the detected crop extent, never a fabricated foreground mask.
                with torch.inference_mode():
                    state=processor.set_image(image)
                    state=processor.add_geometric_prompt([.5,.5,(image.width-64)/image.width,(image.height-64)/image.height],True,state)
                masks=state.get('masks');text_prompt='detected source-crop box'
            if masks is None or not len(masks):
                errors.append(candidate.name+': object not detected')
                continue
            scores = state['scores'].detach().cpu().numpy().reshape(-1)
            masks = masks.detach().cpu().numpy().reshape(-1,image.height,image.width) > .5
            ranking = scores.copy()
            diagnostics = []
            for index, proposal in enumerate(masks):
                yy,xx = np.where(proposal)
                overlap = 0.
                if len(xx) and target_box is not None:
                    predicted = np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])
                    intersection = np.maximum(np.minimum(predicted[2:],target_box[2:])-
                                              np.maximum(predicted[:2],target_box[:2]),0).prod()
                    union = np.prod(predicted[2:]-predicted[:2])+np.prod(target_box[2:]-target_box[:2])-intersection
                    overlap = float(intersection/max(union,1))
                    ranking[index] = overlap
                diagnostics.append(dict(score=float(scores[index]),target_box_iou=overlap))
            order = np.argsort(ranking)[::-1]
            if target_box is not None and ranking[order[0]] < .35:
                errors.append(candidate.name+': no mask matches target instance box')
                continue
            mask = masks[order[0]]
            y,x = np.where(mask)
            if not len(x) or mask.mean() < .02 or mask.mean() > .88 or x.min()<3 or y.min()<3 or x.max()>image.width-4 or y.max()>image.height-4:
                errors.append(candidate.name+': tiny, oversized or cropped object')
                continue
            extra = [m for m in masks[order[1:]] if (m & ~mask).sum() > mask.sum()*.3]
            image.save(folder/'image.png')
            Image.fromarray(np.uint8(mask)*255).save(folder/'mask.png')
            rgba = np.dstack([np.asarray(image),np.uint8(mask)*255])
            Image.fromarray(rgba).save(folder/'object.png')
            (folder/'segmentation.json').write_text(json.dumps(dict(candidate=candidate.name,label=entry['label'],
                confidence=float(scores[order[0]]),foreground_fraction=float(mask.mean()),
                target_box=target_box.tolist() if target_box is not None else None,mask_candidates=diagnostics,instance_selection_version=2,segmentation_prompt=text_prompt,detected_instances=len(masks),unselected_instances_masked_out=len(extra),backend='SAM3',
                mask_sha256=hashlib.sha256((folder/'mask.png').read_bytes()).hexdigest(),
                image_sha256=hashlib.sha256((folder/'image.png').read_bytes()).hexdigest()),indent=2))
            print('Segmented '+entry['id'],flush=True)
            break
        else:
            raise RuntimeError('Could not isolate '+entry['id']+': '+'; '.join(errors))


    try:
        from scene_mask_audit import audit_masks
    except ModuleNotFoundError:
        from worldgs.scene_mask_audit import audit_masks
    audit_masks(job['objects'])

def reconstruct(job, root):
    from reconstruction_preflight import validate_inputs
    validate_inputs(job)
    os.environ.setdefault('CONDA_PREFIX',sys.prefix)
    os.environ['LIDRA_SKIP_INIT']='true'
    os.environ.setdefault('ATTN_BACKEND','sdpa')
    os.environ.setdefault('SPARSE_ATTN_BACKEND','sdpa')
    os.environ.setdefault('WORLDMESH_LOW_VRAM','1')
    os.environ['XFORMERS_DISABLED']='1'
    sys.path.insert(0,str(root))
    sys.path.insert(0,str(root/'notebook'))
    os.chdir(root)
    from inference import Inference
    import torch
    (Path(job['objects'][0]['folder']).parent/'backend_runtime.json').write_text(json.dumps(dict(
        python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,source_root=str(root),
        attention='sdpa; DINO xformers disabled',low_vram=True),indent=2))
    inference = Inference(str(root/'checkpoints/hf/pipeline.yaml'),compile=False)
    entries={entry['id']:entry for entry in job['objects']}
    for entry in job['objects']:
        folder = Path(entry['folder'])
        from mask_handoff import reconstruction_signature
        input_signature=reconstruction_signature(folder,job['seed'])
        if (folder/'asset.json').exists() and (folder/'generated.glb').exists() and json.loads((folder/'asset.json').read_text()).get('input_signature')==input_signature:
            source = folder/'source.json'
            pose = folder/'reconstruction_pose.json'
            if not source.exists() or (pose.exists() and
                    json.loads(pose.read_text()).get('input_coordinates') == 'full_scene_image'):
                continue
        if entry.get('instance_of'):
            source_id=entry['instance_of']
            if source_id not in entries or source_id==entry['id']:
                raise ValueError('Unknown or self-referencing asset instance: '+str(source_id))
            source=Path(entries[source_id]['folder'])
            if not (source/'generated.glb').exists():
                raise ValueError('Asset instance source must precede its instances: '+source_id)
            shutil.copyfile(source/'generated.glb',folder/'generated.glb')
            metadata=json.loads((source/'asset.json').read_text())
            metadata.update(id=entry['id'],instance_of=source_id)
            (folder/'asset.json').write_text(json.dumps(metadata,indent=2))
            print('Reconstructed '+entry['id']+' (instance of '+source_id+')',flush=True)
            continue
        image = np.asarray(Image.open(folder/'image.png').convert('RGB'))
        mask = np.asarray(Image.open(folder/'mask.png')) > 127
        source_file = folder/'source.json'
        source_record = json.loads(source_file.read_text()) if source_file.exists() else {}
        scene_file = folder.parent.parent/source_record.get('source_image','')
        if scene_file.is_file() and (folder/'full_scene_mask.png').exists():
            from mask_handoff import read_effective_mask
            if source_record.get('source_mask'):
                original,mask=read_effective_mask(scene_file,source_record,folder.parent.parent,folder)
                if not np.array_equal(mask,np.asarray(Image.open(folder/'full_scene_mask.png'))>127):raise ValueError('Segmentation altered original mask: '+entry['id'])
            else:
                original=Image.open(scene_file).convert('RGB')
                mask=np.asarray(Image.open(folder/'full_scene_mask.png'))>127
            image=np.asarray(original)
            if mask.shape!=image.shape[:2]:raise ValueError('Full scene RGB/mask coordinates differ: '+entry['id'])
        elif scene_file.is_file() and source_record.get('source_box') is not None:
            # Compatibility for legacy assets without a full-scene mask.
            with Image.open(scene_file) as original:
                full_image=np.asarray(original.convert('RGB'));width,height=original.size
            box=np.asarray(source_record['source_box'])
            lo=np.floor(box[:2]*[width,height]).astype(int);hi=np.ceil(box[2:]*[width,height]).astype(int)
            pad=np.maximum(2,np.rint((hi-lo)*.06).astype(int));lo=np.maximum(lo-pad,0);hi=np.minimum(hi+pad,[width,height])
            inner=mask[32:-32,32:-32]
            if not inner.size:raise ValueError('Invalid source crop mask: '+entry['id'])
            restored=np.asarray(Image.fromarray(np.uint8(inner)*255).resize(tuple(hi-lo),Image.Resampling.NEAREST))>127
            full_mask=np.zeros((height,width),bool);full_mask[lo[1]:hi[1],lo[0]:hi[0]]=restored
            image,mask=full_image,full_mask
        print('Reconstructing '+entry['id'],flush=True)
        rgba = inference.merge_mask_to_rgba(image,mask)
        with torch.inference_mode():
            result = inference._pipeline.run(rgba,None,seed=job['seed'],stage1_only=False,
                with_mesh_postprocess=True,with_texture_baking=True,with_layout_postprocess=False,
                use_vertex_color=False,pointmap=None)
        pose_record = {}
        for key in ('rotation','translation','scale'):
            value = result.get(key)
            if value is not None:
                if hasattr(value,'detach'):
                    value = value.detach().cpu().numpy()
                pose_record[key] = np.asarray(value).tolist()
        pose_record.update(input_coordinates='full_scene_image' if scene_file.is_file() else 'asset_crop',
                           source_image=source_record.get('source_image'),
                           source_box=source_record.get('source_box'))
        (folder/'reconstruction_pose.json').write_text(json.dumps(pose_record,indent=2))
        mesh = result.get('glb')
        if mesh is None or len(mesh.faces)<100 or not np.isfinite(mesh.vertices).all():
            raise RuntimeError('SAM3D did not return a valid mesh for '+entry['id'])
        extent=np.ptp(np.asarray(mesh.vertices),axis=0)
        label=entry.get('label',entry.get('prompt',entry['id'].rsplit('_',1)[0])).lower()
        if any(word in label for word in ('bed','sofa','armchair')):
            # Diagnostic plausibility guard, not a universal geometry metric.
            thickness_ratio=float(extent.min()/max(extent.max(),1e-8))
            if thickness_ratio<.03:
                (folder/'mesh_quality_failure.json').write_text(json.dumps(dict(
                    label=label,extents=extent.tolist(),thickness_ratio=thickness_ratio,
                    reason='Volumetric furniture reconstructed as a near-planar surface'),indent=2))
                raise RuntimeError('Near-planar furniture mesh: '+entry['id']+'. Check the source mask before collecting teachers.')
        mesh.export(folder/'generated.glb')
        (folder/'asset.json').write_text(json.dumps(dict(id=entry['id'],backend='SAM3D',
            vertices=len(mesh.vertices),triangles=len(mesh.faces),bounds=mesh.bounds.tolist(),
            canonical_coordinates='SAM3D GLB y-up; converted at assembly',
            visual_kind=mesh.visual.kind,seed=job['seed'],input_signature=input_signature),indent=2))
        del result,mesh
        torch.cuda.empty_cache()
        print('Reconstructed '+entry['id'],flush=True)


def repair_masks(job,root):
    from mask_repair import repair
    repair(job['objects'],root)

def preflight(job,root):
    from reconstruction_preflight import repair
    repair(job,root)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['segment','repair_masks','preflight','reconstruct'])
    parser.add_argument('job')
    parser.add_argument('--root',required=True)
    args=parser.parse_args()
    job=json.loads(Path(args.job).read_text())
    globals()[args.stage](job,Path(args.root).resolve())
