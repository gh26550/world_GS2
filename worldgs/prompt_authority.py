"""Only the immutable input prompt may introduce semantic requirements."""
import copy,hashlib,re
POLICY='original_prompt_only_v1'
MARKERS={'in_front_of':r'in front of|手前|正面','behind':r'behind|背後|後ろ','left_of':r'left of|左側|左に','next_to':r'next to|beside|adjacent to|隣','against_wall':r'against (?:the |a )?wall|壁沿い|壁際'}

def verified_relation(relation,prompt,objects):
    quote=relation.get('source_quote','')
    if not quote or quote not in prompt:return False
    pattern=MARKERS.get(relation.get('relation'))
    if not pattern or not re.search(pattern,quote,re.I):return False
    for key in ['subject','object']:
        value=relation.get(key)
        if value=='room':continue
        if value not in objects:return False
        words=re.findall(r'[a-z]+',objects[value].get('label','').lower())
        if not words or not re.search(r'\b'+re.escape(words[-1])+r's?\b',quote,re.I):return False
    return True

def apply(plan,prompt):
    digest=hashlib.sha256(prompt.encode()).hexdigest()
    if plan.get('requirement_policy')==POLICY:
        if plan.get('original_prompt_sha256')!=digest:raise ValueError('Original prompt changed after planning')
        return plan
    objects={o['id']:o for o in plan['objects']};relations=[];observations=plan.setdefault('observations',[])
    for rel in plan.get('relations',[]):
        if verified_relation(rel,prompt,objects):relations.append(dict(rel,source='original_prompt'))
        else:observations.append(dict(kind='inferred_relation',value=copy.deepcopy(rel),mandatory=False))
    plan['planner_requirement_annotations']=copy.deepcopy(plan.get('requirements',[]))
    for text in plan.get('unsupported',[]):observations.append(dict(kind='planner_capability_report',value=text,mandatory=False))
    plan.update(requirement_policy=POLICY,original_prompt=prompt,original_prompt_sha256=digest,requirements=[dict(id='input_prompt',text=prompt,object_ids=[],source='original_prompt')],relations=relations,unsupported=[])
    return plan

def validate_authority(plan):
    if plan.get('requirement_policy')!=POLICY:return
    prompt=plan['original_prompt']
    if hashlib.sha256(prompt.encode()).hexdigest()!=plan['original_prompt_sha256']:raise ValueError('Original prompt integrity mismatch')
    for row in plan['requirements']:
        if row.get('source')!='original_prompt' or not row.get('text') or row['text'] not in prompt:raise ValueError('Non-prompt semantic requirement was introduced')
    objects={o['id']:o for o in plan['objects']}
    for rel in plan.get('relations',[]):
        if not verified_relation(rel,prompt,objects):raise ValueError('Non-prompt mandatory relation was introduced')

def normalize_audit(audit,plan):
    if not isinstance(audit,dict) or any(not isinstance(audit.get(key),list) for key in ['missing','contradictions']):raise ValueError('Malformed semantic review')
    existing={o['id'] for o in plan['objects']};missing=[];false_missing=[]
    for item in audit['missing']:
        key=item.get('id') if isinstance(item,dict) else item if isinstance(item,str) else None
        (false_missing if key in existing else missing).append(item)
    return dict(missing=missing,contradictions=audit['contradictions'],rejected_existing_ids=false_missing,role='diagnostic_only',generation_gate=False,prompt_adherence_guaranteed=False)
