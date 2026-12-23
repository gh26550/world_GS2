"""Bounded ID-only recovery; never drop objects or relax one-to-one evidence."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from .scene_contract import bind_evidence,label_family
from .entity_inventory import canonical


def compatible(label,observed):
    tokens=canonical(label).split()
    return label_family(label)==label_family(observed) or bool(tokens and all(t in canonical(observed).split() for t in tokens))


def bind_or_repair(plan,inventory,ask,output,max_attempts=2):
    """Commit only a fully valid binding. Geometry and object identities stay intact."""
    probe=copy.deepcopy(plan)
    try:
        bind_evidence(probe,inventory)
    except ValueError as error:
        if not str(error).startswith('Same image instance assigned twice:'):raise
    else:
        plan.clear();plan.update(probe);return plan
    counts=Counter(o.get('source_detection_id') for o in plan['objects'])
    targets=[o for o in plan['objects'] if o.get('source_detection_id') and counts[o['source_detection_id']]>1]
    target_ids={o['id'] for o in targets}
    locked={o.get('source_detection_id') for o in plan['objects'] if o['id'] not in target_ids}
    instances={row['detection_id']:row for item in inventory for row in item.get('instances',[])}
    allowed={o['id']:sorted(key for key,row in instances.items() if key not in locked and any(compatible(o['label'],label) for label in row['labels'])) for o in targets}
    context=[dict(id=o['id'],label=o['label'],description=o.get('description'),source_detection_id=o.get('source_detection_id'),source_box=instances.get(o.get('source_detection_id'),{}).get('box'),position=o.get('position',[o.get('x'),o.get('z')]),support=o.get('support')) for o in plan['objects']]
    payload=dict(target_ids=sorted(target_ids),allowed=allowed,instances={k:v for k,v in instances.items() if any(k in ids for ids in allowed.values())},scene_context=context)
    signature=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16]
    directory=Path(output)/'evidence_binding_repair'/signature;directory.mkdir(parents=True,exist_ok=True)
    (directory/'request.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    errors=[];replacements={};offset=len(list(directory.glob('response_*.txt')))
    for obj in targets:
        choices=[key for key in allowed[obj['id']] if key not in replacements.values()]
        candidates=[dict(index=i,**instances[key]) for i,key in enumerate(choices)]
        selected=None
        for attempt in range(max_attempts):
            request=dict(target=next(row for row in context if row['id']==obj['id']),candidates=candidates,scene_context=context,already_selected=replacements)
            messages=[dict(role='system',content='Choose the original-image instance for ONLY the target object. Boxes are source image pixels, y downward. Use its description, associated furniture and the boxes; do not use world z as image y. Candidates exclude already-used instances. Return exactly {"candidate_index":integer_or_null,"evidence":"short reason"}. Use null if ambiguous. This is ID binding only; do not change object count, position, geometry or support. Choose an index from the supplied list; never return a detection ID or other fields.'),dict(role='user',content=json.dumps(request,ensure_ascii=False)+('\nPrevious response error: '+errors[-1] if errors else ''))]
            raw=ask(messages,300)
            (directory/f'response_{offset:02d}.txt').write_text(raw)
            (directory/f'request_{offset:02d}.json').write_text(json.dumps(request,ensure_ascii=False,indent=2));offset+=1
            try:
                text=raw.strip()
                if text.startswith('```') and text.endswith('```'):text='\n'.join(text.splitlines()[1:-1])
                result=json.loads(text)
                if not isinstance(result,dict) or set(result)!={'candidate_index','evidence'}:raise ValueError('Expected candidate_index and evidence only')
                index=result['candidate_index']
                if index is None:raise ValueError('Ambiguous image identity for '+obj['id'])
                if type(index) is not int or not 0<=index<len(choices):raise ValueError('Unknown or out-of-range candidate index')
                if not isinstance(result['evidence'],str) or not result['evidence'].strip():raise ValueError('Image evidence reason required')
                selected=choices[index];break
            except (ValueError,KeyError,TypeError) as error:errors.append(str(error))
        if selected is None:
            (directory/'failure.json').write_text(json.dumps(dict(errors=errors,object_ids=sorted(target_ids),no_objects_removed=True,one_to_one_gate_preserved=True),indent=2))
            raise ValueError('Image evidence binding repair unresolved for '+obj['id']+': '+(errors[-1] if errors else 'No attempts'))
        replacements[obj['id']]=selected
    candidate=copy.deepcopy(plan)
    for obj in candidate['objects']:
        if obj['id'] in replacements:obj['source_detection_id']=replacements[obj['id']]
    bind_evidence(candidate,inventory)
    rows=[dict(object_id=key,source_detection_id=value) for key,value in replacements.items()]
    (directory/'accepted.json').write_text(json.dumps(dict(assignments=rows,one_to_one_verified=True,object_count_unchanged=True,geometry_unchanged=True,identity_is_model_inferred_not_ground_truth=True),indent=2))
    (directory/'failure.json').unlink(missing_ok=True)
    plan.clear();plan.update(candidate);return plan
