"""Full-image instance assignment with automatic point-prompt retries."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment


def concept_queries(label):
    aliases={'armchair':['armchair','upholstered chair','chair'],
             'nightstand':['nightstand','bedside table'],
             'desk':['desk','writing desk','table'],
             'bookshelf':['bookshelf','bookcase'], 'sofa':['sofa','couch']}
    return aliases.get(label.strip().lower(),[label])


def semantic_overlap(mask,concepts):
    return max(((mask & other).sum()/max(1,(mask | other).sum())
                for other in concepts),default=0.)


def run(entries, model):
    groups = {}
    for entry in entries:
        folder = Path(entry['folder'])
        source = folder/'source.json'
        if source.exists():
            record = json.loads(source.read_text())
            image = folder.parent.parent/record['source_image']
            groups.setdefault(image, []).append((entry, record))
    handled = set()
    from sam3.model.sam3_image_processor import Sam3Processor
    processor = Sam3Processor(model,device="cuda")
    predictor = model.inst_interactive_predictor
    if predictor is None:
        raise RuntimeError('SAM3 instance interactivity must be enabled')
    for source, objects in groups.items():
        image = Image.open(source).convert('RGB')
        width, height = image.size
        boxes = [np.asarray(record['source_box'])*[width,height,width,height]
                 for _,record in objects]
        rectangles = []
        for box in boxes:
            x0,y0,x1,y1 = np.rint(box).astype(int)
            mask = np.zeros((height,width),bool)
            mask[max(y0,0):min(y1,height),max(x0,0):min(x1,width)] = True
            rectangles.append(mask)
        state = processor.set_image(image)
        candidates, evidence = [], []
        # Text concepts provide independent semantic evidence. A box alone can
        # select a headboard instead of a bed, despite a high SAM point score.
        concepts={}
        for entry,_ in objects:
            label=entry.get('label',entry.get('prompt',entry['id'].rsplit('_',1)[0]))
            if label in concepts:continue
            concept=[]
            for query in concept_queries(label):
                processor.reset_all_prompts(state)
                response=processor.set_text_prompt(query,state)
                raw=response.get('masks')
                if raw is not None:
                    raw=raw.detach().cpu().numpy().reshape(-1,height,width)>.5
                    concept.extend(mask for mask in raw if mask.sum()>=16)
                print(f'Semantic masks: {label}, query={query}, count={len(concept)}',flush=True)
                if concept:break
            # Revisit small/weakly detected objects at crop scale; map every
            # returned mask back to original scene coordinates before assignment.
            for obj_index,(other,_) in enumerate(objects):
                if other.get('label',other.get('prompt',''))!=label:continue
                b=boxes[obj_index];area=np.prod(b[2:]-b[:2])/(width*height)
                if concept and area>=.12:continue
                pad=np.maximum((b[2:]-b[:2])*.25,12);lo=np.maximum(np.floor(b[:2]-pad).astype(int),0);hi=np.minimum(np.ceil(b[2:]+pad).astype(int),[width,height])
                patch=image.crop((*lo,*hi));scale=768/max(patch.size);patch=patch.resize((max(1,round(patch.width*scale)),max(1,round(patch.height*scale))),Image.Resampling.LANCZOS)
                patch_state=processor.set_image(patch)
                for query in concept_queries(label):
                    processor.reset_all_prompts(patch_state);response=processor.set_text_prompt(query,patch_state);raw=response.get('masks')
                    if raw is None:continue
                    raw=raw.detach().cpu().numpy().reshape(-1,patch.height,patch.width)>.5
                    for candidate in raw:
                        restored=np.asarray(Image.fromarray(np.uint8(candidate)*255).resize(tuple(hi-lo),Image.Resampling.NEAREST))>127
                        full=np.zeros((height,width),bool);full[lo[1]:hi[1],lo[0]:hi[0]]=restored
                        if full.sum()>=16 and not any((full&m).sum()/max(1,(full|m).sum())>.95 for m in concept):concept.append(full)
                    if len(raw):break
            if not concept:
                raise RuntimeError('No semantic instance masks for '+label+'; refusing box-only reconstruction')
            concepts[label]=concept
            for mask in concept:
                candidates.append(mask)
                evidence.append(dict(origin='text:'+label,attempt=0,model_score=None,semantic_label=label))
        state=processor.set_image(image)
        # Repeated categories sometimes receive a union box (both beds) from
        # the detector. Ground distinct boxes in distinct text-supported masks
        # before deriving positive/negative prompts; box centres may be empty.
        from instance_assignment import assign
        box_refinement=[]
        by_label={}
        for i,(entry,_) in enumerate(objects):
            label=entry.get('label',entry.get('prompt',entry['id'].rsplit('_',1)[0]))
            by_label.setdefault(label,[]).append(i)
        for label,indices in by_label.items():
            if len(indices)<2:continue
            masks=concepts[label];anchor_quality=np.zeros((len(indices),len(masks)))
            for row,i in enumerate(indices):
                box=boxes[i]
                for j,mask in enumerate(masks):
                    y,x=np.where(mask);b=np.array([x.min(),y.min(),x.max()+1,y.max()+1])
                    intersection=np.maximum(np.minimum(box[2:],b[2:])-np.maximum(box[:2],b[:2]),0).prod()
                    area=np.prod(b[2:]-b[:2]);union=np.prod(box[2:]-box[:2])+area-intersection
                    anchor_quality[row,j]=.5*intersection/max(union,1)+.5*intersection/max(area,1)
            anchors,_=assign(anchor_quality,masks,min_quality=.45,max_overlap=.2)
            for row,i in enumerate(indices):
                mask=masks[anchors[row]];y,x=np.where(mask);new=np.array([x.min(),y.min(),x.max()+1,y.max()+1],dtype=float)
                box_refinement.append(dict(object=objects[i][0]['id'],old_box=boxes[i].tolist(),new_box=new.tolist(),semantic_candidate=int(anchors[row])))
                boxes[i]=new
        rectangles=[]
        for box in boxes:
            x0,y0,x1,y1=np.rint(box).astype(int);mask=np.zeros((height,width),bool)
            mask[max(0,y0):min(height,y1),max(0,x0):min(width,x1)]=True;rectangles.append(mask)
        prompts = []
        for i, box in enumerate(boxes):
            exclusive = rectangles[i].copy()
            for j, other in enumerate(rectangles):
                if i != j:
                    exclusive &= ~other
            if not exclusive.any():
                exclusive = rectangles[i]
            distance = distance_transform_edt(exclusive)
            positives = []
            for _ in range(3):
                if distance.max()<=0:break
                y,x = np.unravel_index(distance.argmax(),distance.shape)
                positives.append([int(x),int(y)])
                yy,xx = np.ogrid[:height,:width]
                distance[(xx-x)**2+(yy-y)**2 < max(4,min(width,height)*.06)**2] = 0
            negatives = []
            for j, other in enumerate(rectangles):
                region = other & ~rectangles[i]
                if j != i and region.any():
                    y,x = np.unravel_index(distance_transform_edt(region).argmax(),region.shape)
                    negatives.append([int(x),int(y)])
            prompts.append((positives, negatives))
            for attempt in range(min(3,len(positives))):
                positive=positives[:attempt+1]
                points = positive+negatives
                labels = [1]*len(positive)+[0]*len(negatives)
                masks, scores, _ = model.predict_inst(
                    state,
                    point_coords=np.asarray(points),point_labels=np.asarray(labels),
                    box=box,multimask_output=True)
                for mask, score in zip(masks,scores):
                    mask = mask > 0
                    if not mask.any():
                        continue
                    if any((mask & prior).sum()/max(1,(mask | prior).sum()) > .95
                           for prior in candidates):
                        continue
                    candidates.append(mask)
                    evidence.append(dict(origin=objects[i][0]['id'],attempt=attempt+1,
                                         model_score=float(score)))
        if len(candidates) < len(objects):
            raise RuntimeError('Too few distinct full-scene instance masks')
        quality = np.zeros((len(objects),len(candidates)))
        for i,box in enumerate(boxes):
            positives, negatives = prompts[i]
            for j,mask in enumerate(candidates):
                y,x = np.where(mask)
                predicted = np.array([x.min(),y.min(),x.max()+1,y.max()+1])
                intersection = np.maximum(np.minimum(box[2:],predicted[2:])-
                                          np.maximum(box[:2],predicted[:2]),0).prod()
                union = np.prod(box[2:]-box[:2])+np.prod(predicted[2:]-predicted[:2])-intersection
                pos = np.mean([mask[y,x] for x,y in positives])
                neg = np.mean([mask[y,x] for x,y in negatives]) if negatives else 0.
                label=objects[i][0].get('label',objects[i][0].get('prompt',objects[i][0]['id'].rsplit('_',1)[0]))
                semantic=semantic_overlap(mask,concepts[label])
                quality[i,j] = (.7*intersection/max(union,1)+.3*pos-.5*neg
                                if semantic>=.5 else -1.)
        from instance_assignment import assign
        audit=Path(objects[0][0]['folder']).parent/('mask_assignment_'+hashlib.sha256(str(source).encode()).hexdigest()[:12]+'.json')
        diagnostics=dict(source=str(source),objects=[entry['id'] for entry,_ in objects],quality=quality.tolist(),candidates=evidence,box_refinement=box_refinement)
        ids={entry['id']:i for i,(entry,_) in enumerate(objects)}
        related=[]
        for i,(entry,_) in enumerate(objects):
            parent=entry.get('support');seen={i}
            while parent in ids:
                j=ids[parent]
                if j in seen:raise ValueError('Cyclic mask hierarchy')
                seen.add(j);related.append((i,j));parent=objects[j][0].get('support')
        try:
            selected,solver=assign(quality,candidates,min_quality=.45,max_overlap=.2,related_objects=related)
        except RuntimeError as error:
            diagnostics.update(passed=False,error=str(error));audit.write_text(json.dumps(diagnostics,indent=2));raise
        diagnostics.update(passed=True,solver=solver);audit.write_text(json.dumps(diagnostics,indent=2))
        owned={i:candidates[selected[i]].copy() for i in selected}
        hierarchy=[]
        for child,parent in related:
            removed=int(np.count_nonzero(owned[parent]&owned[child]));owned[parent]&=~candidates[selected[child]]
            if not owned[parent].any():raise RuntimeError('Hierarchy removed entire parent mask: '+objects[parent][0]['id'])
            hierarchy.append(dict(parent=objects[parent][0]['id'],child=objects[child][0]['id'],pixels_owned_by_child=removed))
        diagnostics['hierarchy']=hierarchy;audit.write_text(json.dumps(diagnostics,indent=2))
        for i,(entry,record) in enumerate(objects):
            folder = Path(entry['folder'])
            mask = owned[i]
            box = np.asarray(record['source_box'])
            dims = np.array([width,height])
            lo = np.floor(box[:2]*dims).astype(int)
            hi = np.ceil(box[2:]*dims).astype(int)
            pad = np.maximum(2,np.rint((hi-lo)*.06).astype(int))
            lo,hi = np.maximum(lo-pad,0),np.minimum(hi+pad,dims)
            # Preserve the selected instance even if the planner's box was short.
            ys,xs=np.where(mask)
            lo=np.minimum(lo,[xs.min(),ys.min()])
            hi=np.maximum(hi,[xs.max()+1,ys.max()+1])
            crop = image.crop((*lo,*hi))
            crop.thumbnail((640,640))
            cropped_mask = Image.fromarray(np.uint8(mask)*255).crop((*lo,*hi)).resize(
                crop.size,Image.Resampling.NEAREST)
            crop = ImageOps.expand(crop,32,fill='white')
            cropped_mask = ImageOps.expand(cropped_mask,32,fill=0)
            crop.save(folder/'image.png')
            cropped_mask.save(folder/'mask.png')
            Image.fromarray(np.dstack([np.asarray(crop),np.asarray(cropped_mask)])).save(folder/'object.png')
            Image.fromarray(np.uint8(mask)*255).save(folder/'full_scene_mask.png')
            segmentation = dict(instance_selection_version=6,backend='SAM3 interactive full-image',
                hierarchy=hierarchy,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                assignment_score=float(quality[i,selected[i]]),
                prompts=dict(positive=prompts[i][0],negative=prompts[i][1]),
                selected_candidate=evidence[selected[i]],
                mask_sha256=hashlib.sha256((folder/'mask.png').read_bytes()).hexdigest(),
                image_sha256=hashlib.sha256((folder/'image.png').read_bytes()).hexdigest())
            previous = folder/'segmentation.json'
            old = json.loads(previous.read_text()) if previous.exists() else {}
            previous.write_text(json.dumps(segmentation,indent=2))
            if old.get('mask_sha256') != segmentation['mask_sha256']:
                (folder/'asset.json').unlink(missing_ok=True)
            handled.add(entry['id'])
            print('Joint instance mask: '+entry['id'],flush=True)
    return handled
