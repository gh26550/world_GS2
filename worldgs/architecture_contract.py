"""Require actual architectural geometry fields, not just requirement prose."""
import copy,json,re
from .window_geometry import window_bounds

def window_required(prompt,inventory=()):
    positive=bool(re.search(r'\bwindows?\b|窓',prompt,re.I))
    negative=bool(re.search(r'\b(?:no|without)\s+(?:any\s+)?windows?\b|\bwindowless\b',prompt,re.I))
    observed=any(int(item.get('confirmed_count',0))>0 and item['label'].strip().lower() in {'window','windows','window frame','window frames'} for item in (inventory or []))
    return (positive and not negative) or observed

def require_architecture(plan,prompt,inventory=()):
    openings=validate_openings(plan['room'])
    if window_required(prompt,inventory) and not plan['room'].get('window') and not openings:
        raise ValueError('Window geometry missing: requirements text is not geometry. Supply room.window with x,width,sill,height in meters; x is wall-horizontal center, sill is height above floor. Preserve original requested counts and numerical dimensions.')
    if plan['room'].get('window'):window_bounds(plan['room'])

def recover_architecture(plan,prompt,inventory,observation,ask):
    if not window_required(prompt,inventory) or plan['room'].get('window'):
        require_architecture(plan,prompt,inventory);return plan
    # One bounded field repair inside the same planning stage. No default
    # window, fixed center, threshold relaxation or additional RGB generation.
    request=dict(original_prompt=prompt,room=plan['room'],image_observation=observation,observed_openings=inventory or [],requirements=plan.get('requirements',[]))
    raw=ask([dict(role='system',content='Repair a missing architectural field in an existing room plan. Return ONLY {"window":{"x":NUMBER,"width":NUMBER,"sill":NUMBER,"height":NUMBER,"description":"window design, frame material and appearance"}}. Preserve the original requested window identity and structure in description, including any frame, lattice or glazing requirements. Description is a planning hypothesis, not proof of constructed geometry. These are inferred metric values unless explicitly specified in original_prompt. Use the image observation for approximate arrangement and size; preserve explicit numerical requirements. The implemented room has one back-wall window. x is horizontal center relative to room center, width and height are positive meters, sill is height above floor. width>=0.5, height>=0.5, sill>=0.15, sill+height<=room height-0.12, abs(x)+width/2<=room width/2-0.12. Do not return furniture, new room size, explanations or a requirement without geometry. If this representation cannot satisfy the request return {"unsupported":"reason"}.'),dict(role='user',content=json.dumps(request,ensure_ascii=False))],500)
    from .semantic_plan import extract_json
    answer=extract_json(raw)
    if answer.get('unsupported'):raise ValueError('Window representation unsupported: '+str(answer['unsupported']))
    window=answer.get('window')
    if not isinstance(window,dict) or any(k not in window for k in ['x','width','sill','height']):raise ValueError('Architecture field repair omitted required window geometry')
    candidate=dict(plan['room'],window=copy.deepcopy(window));window_bounds(candidate)
    plan['room']['window']=copy.deepcopy(window)
    plan.setdefault('architecture_repairs',[]).append(dict(field='room.window',method='bounded planner field repair',values=copy.deepcopy(window),source='inferred from original prompt and image observation; not measured ground truth'))
    for entry in plan.get('requirements',[]):
        if re.search(r'\bwindows?\b|窓',entry.get('text',''),re.I):
            entry['architecture']=sorted(set(entry.get('architecture',[])+['room.window']))
    require_architecture(plan,prompt,inventory)
    return plan


def validate_openings(room):
    """Image-derived openings can belong to any wall, not just legacy +Z."""
    import numpy as np
    dims=np.asarray(room['size'],float);windows=0
    for opening in room.get('openings',[]):
        axis=opening.get('axis');side=opening.get('side');horizontal=opening.get('horizontal');bounds=np.asarray(opening.get('bounds'),float)
        if axis not in (0,2) or side not in (-1,1) or horizontal!=(2 if axis==0 else 0) or bounds.shape!=(2,2) or not np.isfinite(bounds).all() or (bounds[1]<=bounds[0]).any():raise ValueError('Invalid image-derived wall opening')
        limit=dims[[horizontal,1]]/2
        if (abs(bounds)>limit+1e-5).any():raise ValueError('Image-derived opening outside room')
        if opening.get('kind')=='window':windows+=1
    return windows
