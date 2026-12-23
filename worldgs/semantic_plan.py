"""LLM scene graph with explicit requirements and geometric validation."""
import gc
import json
import os
import re
from pathlib import Path
import numpy as np

MODEL = 'Qwen/Qwen3.5-4B'
SYSTEM = '''You plan a single rectangular indoor 3D scene. Return ONLY JSON.
Do not drop any requested object just because it may be invisible in the front view.
Use this schema (all keys required):
{"style":"warm cream, natural oak, muted earth colors", "room":{"size":[8,3,8],"floor":"wood","walls":"plaster","ceiling":"plaster","window":null},
 "objects":[{"id":"sofa_00","label":"sofa","source_detection_id":null,"description":"English visual description of exactly ONE object, materials and colors", "support":"floor", "size":{"width":2.2,"height":1.0,"depth":0.9},"size_locked":false,"x":0,"z":2.8,"yaw":0}],
 "requirements":[{"id":"r0","text":"one sofa","object_ids":["sofa_00"],"kind":"object"}],
 "relations":[{"subject":"table_00","relation":"in_front_of","object":"sofa_00","frame":"object"}],
 "lighting":{"description":"warm diffuse ceiling light","power":1000,"color":[1,0.9,0.8]},
 "assumptions":[],"unsupported":[]}
Objects have separate IDs for EVERY instance; plural bookshelves means at least two unless a count is stated.
dimensions=[width,height,depth]. x and z are separate NUMBER fields, center on the floor. y points down, floor y=room height/2. Never return a position array.
The front camera at (0,0,0) looks toward +z. Object fronts normally face -z when yaw=0.
For in_front_of/behind use the reference object's heading (frame="object"); yaw=0 faces -z. frame="world" instead uses -z as front. left_of defaults to smaller world x. Other allowed relations: next_to, against_wall (object="room").
Put objects inside room bounds without bounding-box intersections. Do not place objects around the camera origin.
Each object also has support="floor" or another object's ID. Use support for books, vases and other tabletop accessories. Their x,z are world coordinates. Supported objects must fit entirely over their support. No cyclic support chains.
A closed book lying flat has height about 0.03m, width 0.2m and depth 0.28m; do not confuse height with the cover length. All size fields are meters.
Only the original input prompt defines scene requirements. Image observations and estimated coordinates are reconstruction data, not extra requirements. Do not add accessories just to satisfy a preferred style. Schema examples are format examples, not objects or materials to insert.
Only one rectangular room is implemented. One rectangular window on the back (+z) wall is supported: add room.window={"x":0,"width":1.7,"sill":0.8,"height":1.7}. It is architecture, NOT an object. Keep furniture clear of its opening. Other openings and multiple rooms must be listed in unsupported rather than faked. Mounted fixtures use support="floor" and mount_bottom_height for their BOTTOM height above the floor, not their top or ceiling anchor. For every mounted object, mount_bottom_height + size.height <= room.size[1]. A ceiling-hung fixture includes its cord in its full height; choose its bottom accordingly. Never set its bottom at the ceiling.
The unsupported list is only for unmet requirements explicitly stated in the original prompt. Do not list system examples, prohibitions or features mentioned only in the image observation. Use an empty list when all explicit requests are supported. Furniture height is its complete height above its support, including legs, not board thickness.
Use requirements to enumerate ALL requested object counts, appearance, room, lighting and relationships.
Use NAMED size fields width,height,depth. A tall bookshelf has height about 2.0 and depth about 0.35. Set size_locked=true ONLY if the user explicitly demands numerical dimensions.
Do not add unrequested large furniture. Share the room style, palette and material family across all object descriptions. Record inferred counts, positions and dimensions in assumptions.
Do not generate executable code. All descriptions must be in English even for Japanese input.'''


def complete_json_object(text):
    """Detect a closed top-level JSON object without guessing missing syntax."""
    start=text.find('{')
    if start<0:return False
    depth=0;quoted=False;escaped=False
    for ch in text[start:]:
        if quoted:
            if escaped:escaped=False
            elif ch=='\\':escaped=True
            elif ch=='"':quoted=False
        elif ch=='"':quoted=True
        elif ch=='{':depth+=1
        elif ch=='}':
            depth-=1
            if depth==0:return True
    return False


def extract_json(raw):
    start = raw.find('{')
    if start < 0:
        raise ValueError('Planner returned no JSON object')
    value, _ = json.JSONDecoder().raw_decode(raw[start:])
    if not isinstance(value, dict):
        raise ValueError('Expected a scene object')
    return value


def normalize_support_relations(plan):
    """Translate explicit on-relations into the supported contact schema."""
    objects={obj['id']:obj for obj in plan['objects']}
    remaining=[];changes=[]
    for rel in plan.get('relations',[]):
        if rel.get('relation')!='on':
            remaining.append(rel);continue
        subject,target=rel.get('subject'),rel.get('object')
        if subject not in objects or target not in objects or subject==target:
            raise ValueError('Invalid on-relation target: '+str(rel))
        obj=objects[subject];existing=obj.get('support')
        if existing not in (None,'floor',target):
            raise ValueError('Conflicting support and on-relation for '+subject)
        obj['support']=target
        changes.append(dict(subject=subject,previous_support=existing,support=target,source_relation='on',source_quote=rel.get('source_quote')))
    plan['relations']=remaining
    if changes:plan.setdefault('schema_normalizations',[]).extend(changes)
    return plan


def normalize_size_locks(plan,prompt):
    """Do not turn model-inferred example dimensions into user constraints."""
    units=r'\b(?:millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|mm|cm|inch(?:es)?|foot|feet|ft)\b|\d\s*m\b|メートル|センチ|ミリ|インチ'
    if not re.search(units,prompt,re.I):
        for obj in plan['objects']:
            if obj.get('size_locked'):
                obj['size_locked']=False
                plan['assumptions'].append('Dimensions of '+obj['id']+' are inferred; the prompt contains no explicit metric dimension.')
    return plan


def normalize_window(plan):
    """Convert a single wall window into the supported architectural schema."""
    windows = [obj for obj in plan['objects']
               if obj.get('label', '').strip().lower() == 'window'
               and obj.get('support') == 'wall']
    if len(windows) != 1:
        return
    window = windows[0]
    name = window['id']
    if any(name in (rel.get('subject'), rel.get('object')) for rel in plan['relations']):
        return
    if any(obj.get('support') == name for obj in plan['objects']):
        return
    room = plan['room']
    if not room.get('window'):
        width, height, _ = map(float, window['dimensions'])
        sill = float(window.get('sill', min(.8, room['size'][1] - height - .12)))
        limit = (room['size'][0] - width) / 2 - .13
        x = float(window['position'][0])
        if limit >= 0 and not window.get('position_locked'):
            x = float(np.clip(x, -limit, limit))
        room['window'] = dict(x=x, width=width,
                              height=height, sill=sill)
    room['window'].setdefault('description', window.get('description', 'window'))
    plan['objects'].remove(window)
    for requirement in plan['requirements']:
        if name in requirement['object_ids']:
            requirement['object_ids'].remove(name)
            requirement.setdefault('architecture', []).append('room.window')


def resolve_supports(plan):
    from .placement_constraints import resolve
    return resolve(plan)


def object_bounds(obj, height):
    width, dy, depth = np.asarray(obj['dimensions'],float)
    x,z = np.asarray(obj['position'],float)
    a = np.deg2rad(float(obj['yaw']))
    extent = np.array([abs(np.cos(a))*width+abs(np.sin(a))*depth,dy,
                       abs(np.sin(a))*width+abs(np.cos(a))*depth])
    center = np.array([x,obj.get('bottom_y',height/2)-dy/2,z])
    return center-extent/2,center+extent/2


def validate_plan(plan, *, check_overlap=True, check_placement=True, check_support_footprint=True, defer_supported_placement=False):
    schema={'style':str,'room':dict,'objects':list,'requirements':list,'relations':list,
            'lighting':dict,'assumptions':list,'unsupported':list}
    for key,kind in schema.items():
        if not isinstance(plan.get(key),kind):
            raise ValueError('Missing or invalid scene field: '+key)
    for key in ('floor','walls','ceiling'):
        if not isinstance(plan['room'].get(key),str) or not plan['room'][key].strip():
            raise ValueError('Missing room material: '+key)
    if plan.get('unsupported'):
        raise ValueError('Unsupported requirements: '+str(plan['unsupported']))
    size = np.asarray(plan['room']['size'],float)
    if size.shape != (3,) or not np.isfinite(size).all() or (size <= 1e-3).any() or (size > 30).any():
        raise ValueError('Invalid room dimensions')
    from .window_geometry import window_bounds
    window_bounds(plan['room'])
    from .architecture_contract import validate_openings
    validate_openings(plan['room'])
    objects = plan['objects']
    eye=np.asarray(plan.get('reference_camera',{}).get('eye',[0.,0.,0.]),float)
    if eye.shape!=(3,) or not np.isfinite(eye).all() or (np.abs(eye)>=size/2).any():
        raise ValueError('Invalid reference camera position')
    if not isinstance(objects,list) or not 1 <= len(objects) <= int(os.environ.get('WORLDGS_MAX_SCENE_OBJECTS','128')):
        raise ValueError('Scene object budget exceeded; configure WORLDGS_MAX_SCENE_OBJECTS instead of silently dropping visible items')
    resolve_supports(plan)
    names, bounds = set(),{}
    for obj in objects:
        name = obj['id']
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',name) or name in names or name=='room' or name.startswith(('room_','structure_')):
            raise ValueError('Object IDs must be unique safe identifiers')
        names.add(name)
        dimensions,position = np.asarray(obj['dimensions'],float),np.asarray(obj['position'],float)
        if obj.get('geometry_dimensions_kind')=='measured_mesh':minimum=1e-6
        elif obj.get('placement_spec',{}).get('basis') in ('image_anchor','absolute_height','ceiling_contact'):minimum=.005
        else:minimum=.005 if obj.get('mount_bottom_height',0)>0 or obj.get('support','floor')!='floor' or re.search(r'rug|carpet|mat|curtain|blind|shade|picture|book|phone',obj.get('label',''),re.I) else .05
        if dimensions.shape != (3,) or position.shape != (2,) or not np.isfinite(np.r_[dimensions,position,obj['yaw']]).all() or (dimensions < minimum).any():
            raise ValueError(f'Invalid geometry for {name}: dimensions must contain 3 finite numbers >= {minimum}m and position 2 finite numbers [x,z]; got dimensions={dimensions.tolist()}, position={position.tolist()}')
        if any(not isinstance(obj.get(key),str) or not obj[key].strip() for key in ('label','description')):
            raise ValueError('Object description missing: '+name)
        lo,hi = object_bounds(obj,size[1])
        placement_ready=check_placement and not (defer_supported_placement and obj.get('support','floor')!='floor')
        if placement_ready and ((lo < -size/2-.001).any() or (hi > size/2+.001).any()):
            raise ValueError('Object outside room: '+name)
        if placement_ready and (lo < eye+.2).all() and (hi > eye-.2).all():
            raise ValueError('Object encloses front camera: '+name)
        for other,(a,b) in bounds.items():
            related=(obj.get('support')==other or next((x.get('support') for x in objects if x['id']==other),None)==name)
            if check_placement and check_overlap and not related and (np.minimum(hi,b)-np.maximum(lo,a) > .02).all():
                raise ValueError('Object collision: '+name+' / '+other)
        bounds[name] = lo,hi
    for obj in objects:
        parent=obj.get('support','floor')
        if check_placement and check_support_footprint and parent!='floor':
            lo,hi=bounds[obj['id']]
            a,b=bounds[parent]
            if (lo[[0,2]]<a[[0,2]]+.01).any() or (hi[[0,2]]>b[[0,2]]-.01).any():
                raise ValueError('Object footprint outside support: '+obj['id'])
    requirements = plan['requirements']
    referenced = set()
    if not requirements:
        raise ValueError('No explicit requirement ledger')
    for entry in requirements:
        if not isinstance(entry.get('text'),str) or not entry['text'].strip() or not isinstance(entry.get('object_ids'),list):
            raise ValueError('Malformed requirement ledger entry')
        ids = entry['object_ids']
        if not set(ids) <= names:
            raise ValueError('Requirement references an unknown object')
        referenced.update(ids)
    from .prompt_authority import validate_authority,POLICY
    validate_authority(plan)
    if plan.get('requirement_policy')!=POLICY and not names <= referenced:
        raise ValueError('Objects without requirement provenance: '+str(names-referenced))
    lighting=plan['lighting']
    color=np.asarray(lighting['color'],float)
    if color.shape!=(3,) or not np.isfinite(color).all() or (color<0).any() or (color>1).any() or not 20<=float(lighting['power'])<=10000:
        raise ValueError('Invalid lighting parameters')
    objects = {o['id']:o for o in objects}
    for rel in plan['relations']:
        if rel.get('frame','world') not in ('world','object'):
            raise ValueError('Relation frame must be world or object')
        if rel.get('subject') not in objects or rel.get('relation') not in ('against_wall','next_to','in_front_of','behind','left_of'):
            raise ValueError('Invalid spatial relation: '+str(rel))
        target = rel.get('object')
        if (rel['relation']=='against_wall' and target!='room') or (rel['relation']!='against_wall' and (target not in objects or target==rel['subject'])):
            raise ValueError('Invalid spatial relation target: '+str(rel))
        if not check_placement:
            continue
        a = objects[rel['subject']]
        kind,target = rel['relation'],rel['object']
        ax,az = a['position']
        if kind == 'against_wall':
            lo,hi = bounds[a['id']]
            gap = min(lo[0]+size[0]/2,size[0]/2-hi[0],lo[2]+size[2]/2,size[2]/2-hi[2])
            satisfied = target == 'room' and gap <= .35
        else:
            b = objects[target]
            bx,bz = b['position']
            delta=np.array([ax-bx,az-bz])
            local=rel.get('frame','object' if kind in ('in_front_of','behind') else 'world')=='object'
            angle=np.deg2rad(b['yaw']) if local else 0.
            forward=np.array([-np.sin(angle),-np.cos(angle)])
            right=np.array([np.cos(angle),-np.sin(angle)])
            alo,ahi=bounds[a['id']]
            blo,bhi=bounds[b['id']]
            edge_gap=np.maximum(np.abs(delta)-((ahi-alo)+(bhi-blo))[[0,2]]/2,0.)
            satisfied = {'in_front_of':delta@forward>.1,'behind':delta@forward<-.1,
                         'left_of':delta@right<-.1,'next_to':np.linalg.norm(edge_gap)<=.75}.get(kind,False)
        if not satisfied:
            raise ValueError('Unsatisfied spatial relation: '+str(rel))
    return dict(passed=True,object_count=len(objects),requirements=len(requirements),
                scope='deterministic geometry/relation checks; semantic completeness additionally audited by LLM')


def repair_layout(plan):
    """Solve metric placement; never add/delete objects or alter their descriptions."""
    from .layout_solver import solve_positions
    objects = plan['objects']
    for obj in objects:
        dims = np.asarray(obj['dimensions'], float)
        if dims.shape != (3,) or not np.isfinite(dims).all() or (dims <= 0).any():
            raise ValueError('Invalid dimensions for '+obj['id'])
    validate_plan(plan, check_placement=False)
    width, height, length = np.asarray(plan['room']['size'], float)
    proposed = np.array([o['position'] for o in objects], float)
    boxes = np.asarray([object_bounds(obj, height) for obj in objects])
    half = (boxes[:, 1, :]-boxes[:, 0, :])[:, [0, 2]]/2
    upper = np.array([width, length])/2-half-.04
    if (upper < 0).any():
        index = np.where((upper < 0).any(axis=1))[0][0]
        raise ValueError('Object dimensions cannot fit inside the room: '+objects[index]['id'])
    if (boxes[:, 0, 1] < -height/2-.001).any():
        index = np.where(boxes[:, 0, 1] < -height/2-.001)[0][0]
        obj=objects[index];top_above_floor=height/2-boxes[index,0,1]
        raise ValueError('Object exceeds ceiling height: '+obj['id']+'; top above floor='+str(round(float(top_above_floor),4))+'m, ceiling='+str(height)+'m, object height='+str(obj['dimensions'][1])+'m, mount_bottom_height='+str(obj.get('mount_bottom_height',0))+'. Correct the inferred dimensions or bottom mounting height so bottom height + object height <= room height. Do not remove the object or alter requested numeric dimensions.')
    eye = np.asarray(plan.get('reference_camera', {}).get('eye', [0., 0., 0.]), float)
    best = solve_positions(proposed, -upper, upper, half, boxes[:, :, 1],
                           objects, plan['relations'], eye)
    for obj, position in zip(objects, best):
        obj['position'] = position.tolist()
    validate_plan(plan)
    plan['layout_adjustments']=[dict(id=o['id'],proposed=before.tolist(),actual=after.tolist())
                                for o,before,after in zip(objects,proposed,best) if np.linalg.norm(before-after)>1e-5]
    return plan


def plan_with_llm(prompt, output, room_size=None, model_id=None, visual_observation=None,quantization=None,visible_inventory=None,architecture_inventory=None,support_evidence=None,support_detections=None,reference_size=None):
    import torch
    from transformers import AutoTokenizer,AutoModelForImageTextToText,StoppingCriteria,StoppingCriteriaList,LogitsProcessorList
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    model_id=model_id or os.environ.get('WORLDGS_PLANNER_MODEL',MODEL)
    quantization=quantization or os.environ.get('WORLDGS_PLANNER_QUANTIZATION','none')
    if quantization not in ('none','4bit'):raise ValueError('Planner quantization must be none or 4bit')
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    options=dict(torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,attn_implementation='sdpa')
    if quantization=='4bit':
        if not torch.cuda.is_available():raise ValueError('The 4bit planner profile requires CUDA')
        from transformers import BitsAndBytesConfig
        options.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16),device_map={'':0})
    model = AutoModelForImageTextToText.from_pretrained(model_id,**options)
    if quantization=='none':model=model.to('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    def ask(messages,limit=6000):
        encoded = tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True,enable_thinking=False).to(model.device)
        prefix=encoded['input_ids'].shape[1]
        class ClosedObject(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                if (input_ids.shape[1]-prefix)%16:return False
                return complete_json_object(tokenizer.decode(input_ids[0,prefix:],skip_special_tokens=True))
        from .scene_contract import relation_logits_processor
        with torch.inference_mode():
            generated = model.generate(**encoded,max_new_tokens=limit,do_sample=False,pad_token_id=tokenizer.eos_token_id,stopping_criteria=StoppingCriteriaList([ClosedObject()]),logits_processor=LogitsProcessorList([relation_logits_processor(tokenizer,prefix)]))
        text=tokenizer.decode(generated[0,prefix:],skip_special_tokens=True)
        metadata=dict(output_tokens=int(generated.shape[1]-prefix),token_limit=limit,complete_object=complete_json_object(text))
        (output/f'generation_{len(list(output.glob("generation_*.json"))):03d}.json').write_text(json.dumps(metadata))
        return tokenizer.decode(generated[0,encoded['input_ids'].shape[1]:],skip_special_tokens=True)
    instruction = prompt+(f'\nUse room size {list(room_size)}.' if room_size else '')
    if visual_observation:
        instruction += ('\nReference-image observation (data, NOT extra requested objects): '+json.dumps(visual_observation)+
            '\nUse it for palette and relative arrangement. Original prompt determines required object counts. '
            'Plan side/rear regions for objects absent from front. Do not add unrequested props from the observation. '
            'Window is architecture only, never a relation subject or furniture support. '
            'Every floor-standing object has support="floor". Leave relations empty unless the original request requires one.')
    if visible_inventory:
        instruction=instruction.replace('Do not add unrequested props from the observation.','Include verified visible objects even when absent from the prompt.')
        instruction += ('\nImage-confirmed inventory, NOT imaginary props: '+json.dumps(visible_inventory)+'\nEach category with a positive detection estimate must be represented. confirmed_count is a noisy detector estimate, not a ground-truth number: do not create extra objects solely to meet it. Use canonical_label to avoid aliases. Preserve object counts explicitly required by the ORIGINAL prompt. Record any image/prompt count uncertainty as an assumption instead of claiming it is resolved. Contents and component parts listed under a parent must remain in the parent geometry/texture rather than be invented as independent objects. Never describe a plant as including its pot while also creating that same pot as another independent solid. If both plant and pot are independently evidenced, distinguish their non-overlapping geometry and correct support hierarchy; otherwise record the visible component with its parent. Two objects sharing a support still require enough physical space; sharing support does not exempt collisions. Record image evidence in observations, never as an additional prompt requirement. Preserve supporting furniture IDs for accessories. Books inside shelves use support_fraction in [0,1] for shelf height within parent, not the top of the whole bookcase. Wall/ceiling-mounted curtains, blinds, pictures and hanging light fixtures use support=floor and mount_bottom_height (metres above floor), representing a wall attachment, never place them at floor level by default. Bare windows are architecture; curtains, blinds and shades remain separate visible objects. Bedding stays with beds. Do not invent details hidden in the photograph.')
    if support_evidence:
        instruction+='\nPreserve these image-derived support/attachment hypotheses as reconstruction data: '+json.dumps(support_evidence)+'. Do not replace an unknown support by floor. Supporting detection IDs correspond to inventory instances; preserve furniture support IDs and contacts. These observations are not extra prompt requirements.'
    system_prompt=SYSTEM+'\nRelation strings are an enum: against_wall, next_to, in_front_of, behind, left_of, on. Never output under, between or other unsupported relation names. Express visual arrangement in coordinates and architecture fields. If an explicit user-required relationship cannot be represented, report it in unsupported rather than dropping the requirement. For EVERY image-evidenced object copy its exact source_detection_id from the inventory instances.detection_id. Distinct objects must use distinct detection IDs; aliases referring to one detection ID are one image instance. Do not invent an ID. Objects required by the prompt but not visible use source_detection_id=null. Use the image evidence to reconstruct the observed scene; report coverage uncertainties without inventing new prompt requirements. Match IDs using supplied labels and image box positions, not invented evidence.'+'\nOnly original_prompt supplies mandatory semantic constraints. Inferred relationships belong in assumptions. A relation may be mandatory only with source_quote copied EXACTLY from original_prompt and an explicitly named relation there. Semantic review is diagnostic, never an extra user requirement.\nKeep the plan compact: descriptions at most 35 words, each requirement text at most 25 words, assumptions at most 8 short entries. Never repeat or narrate internal deliberation. Close the JSON object after unsupported. All visible evidence must be represented or explicitly reported as unresolved; do not claim an item is represented merely by mentioning it in assumptions.'+('\nVerified image-visible objects must be preserved, including objects not named in the user prompt. Such objects are image evidence, not invented props. Record their image provenance under observations, not requirements.' if visible_inventory else '')
    messages = [dict(role='system',content=system_prompt),dict(role='user',content=instruction)]
    history=[]
    last_parseable=None
    offset=len(list(output.glob('planner_*.txt')))
    try:
        for attempt in range(4):
            raw = ask(messages)
            (output/f'planner_{attempt+offset:02d}.txt').write_text(raw,encoding='utf-8')
            try:
                plan = extract_json(raw)
                last_parseable=raw
                normalize_support_relations(plan)
                for obj in plan.get('objects',[]):
                    if not isinstance(obj.get('support'),str):
                        raise ValueError('Every planned object must explicitly declare support: floor or parent ID. On-table objects must name the table ID, never floor.')
                    if 'size' in obj:
                        obj['dimensions']=[obj['size'][key] for key in ('width','height','depth')]
                    if 'x' in obj and 'z' in obj:
                        obj['position']=[obj.pop('x'),obj.pop('z')]
                if room_size is not None:
                    plan['room']['size']=list(room_size)
                normalize_window(plan)
                from .architecture_contract import recover_architecture
                recover_architecture(plan,prompt,architecture_inventory,visual_observation,ask)
                (output/f'architecture_{attempt+offset:02d}.json').write_text(json.dumps(dict(room=plan['room'],repairs=plan.get('architecture_repairs',[])),indent=2))
                from .prompt_authority import apply as apply_prompt_authority
                apply_prompt_authority(plan,prompt)
                if support_evidence is None:
                    for obj in plan['objects']:
                        label = obj.get('label', '').strip().lower()
                        if re.fullmatch(r'(?:desk |office |dining |upholstered )?chair', label):
                            obj['support'] = 'floor'
                if visual_observation and not visible_inventory and not plan['relations'] and not plan.get('requirement_policy'):
                    # The caption can mention props invented by the image model.
                    # Drop unattached props absent from both the request and ledger.
                    referenced = {name for entry in plan['requirements'] for name in entry['object_ids']}
                    supports = {obj['support'] for obj in plan['objects']}
                    plan['objects'] = [
                        obj for obj in plan['objects']
                        if obj['id'] in referenced or obj['id'] in supports
                        or any(word in prompt.lower() for word in
                               re.findall(r"[a-z]{3,}", obj['label'].lower()))
                    ]
                if visible_inventory:
                    from .visible_inventory import missing_objects
                    from .evidence_binding_repair import bind_or_repair
                    bind_or_repair(plan,visible_inventory,ask,output)
                    absent=missing_objects(plan,visible_inventory)
                    plan['image_inventory_review']=dict(missing=absent,role='diagnostic_only',generation_gate=False)
                if support_evidence is not None:
                    from .support_evidence import apply as apply_support_evidence
                    apply_support_evidence(plan,support_evidence,support_detections or [],reference_size or [512,512])
                from .placement_constraints import capture
                capture(plan,prompt)
                normalize_size_locks(plan,prompt)
                if support_evidence is not None:
                    from .support_evidence import fit_inferred_priors
                    fit_inferred_priors(plan)
                if visible_inventory is not None:
                    from .image_plan_stage import mark_image_plan
                    validation=mark_image_plan(plan)
                else:
                    plan=repair_layout(plan)
                    validation=validate_plan(plan)
                try:
                    audit_raw = ask([dict(role='system',content='Audit scene JSON against the ORIGINAL user prompt. Return ONLY {"missing":[],"contradictions":[]}. Check requested object counts and all spatial, appearance and lighting requirements. Objects requested ON a table or shelf MUST have support set to that object ID, not floor; next_to alone does not satisfy on. Do not treat planner assumptions as user requests. Report actual omissions only. An ID already present in scene.objects is NOT a missing object. The scene requirements and assumptions are planner output, NOT additional user requests. For each omission cite the exact phrase in the original prompt that requires it. If an existing object has incorrect appearance, report it under contradictions rather than missing.'),
                                     dict(role='user',content=json.dumps(dict(original_prompt=prompt,scene=plan),ensure_ascii=False))],900)
                    audit = extract_json(audit_raw)
                    from .prompt_authority import normalize_audit
                    audit=normalize_audit(audit,plan)
                    (output/f'audit_{attempt+offset:02d}.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
                except (ValueError,KeyError,TypeError,RuntimeError) as review_error:
                    audit=dict(role='diagnostic_only',generation_gate=False,status='unavailable',error=str(review_error),prompt_adherence_guaranteed=False)
                    (output/f'audit_{attempt+offset:02d}.json').write_text(json.dumps(audit,indent=2))
                plan.update(prompt=prompt,planner=model_id,planner_quantization=quantization,planner_revision=getattr(model.config,'_commit_hash',None),validation=validation,semantic_audit=audit,
                            semantic_completeness_guaranteed=False)
                (output/'scene_plan.json').write_text(json.dumps(plan,indent=2,ensure_ascii=False),encoding='utf-8')
                (output/'failure.json').unlink(missing_ok=True)
                return plan
            except (ValueError,KeyError,TypeError) as error:
                history.append(str(error))
                # A full invalid answer in context makes small local models
                # repeat the same dimensions. Retry from the original task
                # with explicit validation feedback, preserving its counts.
                feedback='\nPrevious validation error: '+str(error)+'\nReturn the complete corrected compact JSON, no reasoning. Keep all requested counts and visible entities. Do not pad assumptions or change unrelated objects.'
                if last_parseable:
                    messages=[dict(role='system',content=system_prompt),dict(role='user',content=instruction),dict(role='assistant',content=last_parseable),dict(role='user',content=feedback)]
                else:
                    messages=[dict(role='system',content=system_prompt),dict(role='user',content=instruction+feedback)]
        (output/'failure.json').write_text(json.dumps(dict(errors=history),indent=2))
        raise ValueError('Scene planner failed validation: '+history[-1])
    finally:
        del model,tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
