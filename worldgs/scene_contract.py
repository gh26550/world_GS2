"""Stable image evidence IDs and a bounded planner relation vocabulary."""
import hashlib,json,re
from .entity_inventory import canonical,overlap
RELATIONS=('against_wall','next_to','in_front_of','behind','left_of','on')

def relation_prefix(text):
    matches=list(re.finditer(r'"relation"\s*:',text))
    if not matches:return None
    tail=text[matches[-1].end():].lstrip()
    if not tail.strip():return '@await_quote'
    if tail.startswith('"') and '"' not in tail[1:] and '\\' not in tail:return tail[1:]
    return None

def permits_relation_token(prefix,token):
    if prefix=='@await_quote':
        tail=token.lstrip()
        if not tail:return True
        if not tail.startswith('"'):return False
        candidate=tail[1:]
    else:candidate=prefix+token
    if '"' in candidate:return candidate.split('"',1)[0] in RELATIONS
    return any(value.startswith(candidate) for value in RELATIONS)

def relation_logits_processor(tokenizer,prefix_length):
    import torch
    from transformers import LogitsProcessor
    class RelationVocabulary(LogitsProcessor):
        def __init__(self):self.cache={};self.tokens=None
        def __call__(self,input_ids,scores):
            text=tokenizer.decode(input_ids[0,prefix_length:],skip_special_tokens=True)
            prefix=relation_prefix(text)
            if prefix is None:return scores
            if self.tokens is None:self.tokens=[tokenizer.decode([i],skip_special_tokens=False) for i in range(scores.shape[-1])]
            if prefix not in self.cache:
                valid=[i for i,token in enumerate(self.tokens) if token and permits_relation_token(prefix,token)]
                if not valid:raise ValueError('No tokenizer continuation for relation enum: '+prefix)
                self.cache[prefix]=torch.tensor(valid,device=scores.device)
            masked=torch.full_like(scores,float('-inf'));ids=self.cache[prefix];masked[:,ids]=scores[:,ids];return masked
    return RelationVocabulary()

def label_family(label):
    name=canonical(label)
    if name in {'cabinet','side cabinet','sideboard','low sideboard','storage cabinet'}:return 'storage_furniture'
    if name in {'wall outlet','power outlet','electrical outlet'}:return 'outlet'
    return name

def identify_grounding(grounded):
    rows=grounded['detections'];clusters=[]
    for row in rows:
        cluster=None
        for group in clusters:
            old=group[0]
            if label_family(row['label'])!=label_family(old['label']):continue
            # Cross-name identity requires actual shared mask evidence, never labels alone.
            same=canonical(row['label'])==canonical(old['label'])
            if not same and not (row.get('mask_bits') and old.get('mask_bits')):continue
            iou,_,_,_=overlap(row,old)
            if iou>=.80:cluster=group;break
        if cluster is None:clusters.append([row])
        else:cluster.append(row)
    detections=[]
    for group in clusters:
        best=dict(max(group,key=lambda x:x['score']))
        aliases=sorted({label for x in group for label in x.get('aliases',[x['label']])})
        identity=json.dumps(dict(box=best['box'],mask=best.get('mask_bits'),family=label_family(best['label'])),sort_keys=True)
        best.update(detection_id='det_'+hashlib.sha256(identity.encode()).hexdigest()[:16],aliases=aliases)
        detections.append(best)
    items=[]
    for item in grounded['items']:
        refs=[dict(detection_id=d['detection_id'],box=d['box'],labels=d['aliases']) for d in detections if any(canonical(x)==canonical(item['label']) for x in d['aliases'])]
        items.append(dict(item,inventory_id='inv_'+hashlib.sha256(canonical(item['label']).encode()).hexdigest()[:12],instances=refs))
    return dict(grounded,detections=detections,items=items,identity_version=1)

def bind_evidence(plan,inventory):
    evidence={};categories={}
    for item in inventory:
        for instance in item.get('instances',[]):
            key=instance['detection_id'];evidence[key]=instance;categories.setdefault(key,[]).append(item['inventory_id'])
    used=set()
    for obj in plan['objects']:
        obj.pop('image_inventory_ids',None);obj.pop('image_evidence_box',None)
        key=obj.get('source_detection_id')
        if key in (None,'','null'):continue
        if key not in evidence:raise ValueError('Unknown source_detection_id for '+obj['id']+': '+str(key))
        if key in used:raise ValueError('Same image instance assigned twice: '+key)
        if not any(label_family(obj['label'])==label_family(label) for label in evidence[key]['labels']):
            # The detector ID owns its observed noun phrase. A planner may
            # generalize it, but must not turn a visible part into a whole item.
            tokens=canonical(obj['label']).split()
            refinements=[label for label in evidence[key]['labels'] if tokens and all(token in canonical(label).split() for token in tokens)]
            if not refinements:raise ValueError('Object label contradicts image evidence ID: '+obj['id'])
            observed=max(refinements,key=lambda label:len(canonical(label).split()))
            obj['image_label_refinement']=dict(planner_label=obj['label'],observed_label=observed,source_detection_id=key,policy='preserve specific image evidence; ID and mask unchanged')
            obj['label']=observed
        used.add(key);obj['image_inventory_ids']=categories[key];obj['image_evidence_box']=evidence[key]['box']
        # The original-image ID itself is verifiable provenance; do not ask
        # the model to separately invent a second copy of the same ledger.
        if plan.get('requirement_policy')=='original_prompt_only_v1':
            plan.setdefault('observations',[]).append(dict(kind='image_evidence',object_id=obj['id'],source_detection_id=key,mandatory=False))
            continue
        referenced={oid for entry in plan.get('requirements',[]) for oid in entry.get('object_ids',[])}
        if obj['id'] not in referenced:
            plan.setdefault('requirements',[]).append(dict(id='image_'+key,text='Image-visible '+obj['label'],object_ids=[obj['id']],kind='object',source='image_observation',source_detection_id=key))
    return plan

def evidence_covered(obj,item):
    return item.get('inventory_id') in obj.get('image_inventory_ids',[]) if item.get('inventory_id') else False
