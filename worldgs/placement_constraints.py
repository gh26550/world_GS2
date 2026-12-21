"""Vertical contact specifications are inputs; resolved coordinates are derived."""
import copy,re
import numpy as np
METRIC=r'\b(?:mm|cm|meters?|metres?|feet|foot|inches?)\b|\d\s*m\b|メートル|センチ|ミリ'

def capture(plan,prompt=None):
    objects={o['id']:o for o in plan['objects']};active=set()
    prompt=plan.get('prompt','') if prompt is None else prompt
    room_height=float(plan['room']['size'][1])
    def visit(obj):
        if obj.get('placement_spec',{}).get('version')==1:return
        if obj['id'] in active:raise ValueError('Cyclic support: '+obj['id'])
        active.add(obj['id']);parent=obj.get('support','floor')
        mount=obj.get('mount_bottom_height');height=float(obj['dimensions'][1])
        locked=bool(obj.get('mount_height_locked'))
        quote=obj.get('height_requirement_quote','')
        if locked and (not quote or quote not in prompt or not re.search(METRIC,quote,re.I)):
            raise ValueError('Explicit mounting height requires a metric quote from original prompt: '+obj['id'])
        # Conservatively retain metric inputs if the old planner has no quote ledger.
        conservative=bool(mount is not None and re.search(METRIC,prompt,re.I) and not quote)
        source='prompt' if locked else ('unclassified_prompt_metric' if conservative else 'inferred')
        spec=dict(version=1,parent=parent,source=source,input_values=dict(dimensions=list(obj['dimensions']),mount_bottom_height=mount,support_fraction=obj.get('support_fraction')),numeric_locked=locked or conservative)
        observation=obj.get('support_observation',{});decision=observation.get('decision')
        if decision in ('image_anchor','image_attachment') and not spec['numeric_locked']:
            spec.update(basis='image_anchor',anchor='visible_bottom',image_box=observation.get('image_box'),uncertain=True)
        elif decision=='ceiling_contact' and not spec['numeric_locked']:
            spec.update(basis='ceiling_contact',anchor='top')
        elif parent=='floor':
            absolute=float(mount or 0.)
            if not np.isfinite(absolute) or not 0<=absolute<=room_height:raise ValueError('Invalid mount height: '+obj['id'])
            if absolute==0:spec.update(basis='floor_contact',anchor='bottom')
            elif not spec['numeric_locked'] and np.isclose(absolute+height,room_height,atol=1e-6,rtol=0):spec.update(basis='ceiling_contact',anchor='top')
            else:spec.update(basis='absolute_height',value=absolute,anchor='bottom')
        else:
            if parent not in objects:raise ValueError('Unknown support: '+str(parent))
            visit(objects[parent]);fraction=float(obj.get('support_fraction',1.))
            if mount is not None:
                absolute=float(mount);base=objects[parent]
                base_bottom=room_height/2-bottom_y(plan,base)
                inferred=(absolute-base_bottom)/float(base['dimensions'][1])
                if 'support_fraction' in obj and not np.isclose(fraction,inferred,atol=1e-6):raise ValueError('Conflicting absolute and relative support height: '+obj['id'])
                fraction=inferred
                if spec['numeric_locked']:spec.update(basis='absolute_height',value=absolute,anchor='bottom')
            if not np.isfinite(fraction) or not 0<=fraction<=1:raise ValueError('Invalid support fraction: '+obj['id'])
            if 'basis' not in spec:spec.update(basis='support_surface',fraction=fraction,anchor='bottom')
        obj['placement_spec']=spec;active.remove(obj['id'])
    for obj in plan['objects']:visit(obj)
    return plan

def bottom_y(plan,obj,height_overrides=None,_seen=None):
    overrides=height_overrides or {};seen=set() if _seen is None else set(_seen)
    if obj['id'] in seen:raise ValueError('Cyclic support: '+obj['id'])
    seen.add(obj['id']);spec=obj['placement_spec'];h=float(plan['room']['size'][1]);height=float(overrides.get(obj['id'],obj['dimensions'][1]));basis=spec['basis']
    if basis=='image_anchor':
        box=spec.get('image_box')
        if box is None:return float(np.clip(obj.get('bottom_y',0.),-h/2+height,h/2))
        from .geometry import intrinsics
        size=plan.get('reference_image_size',[512,512]);K=np.asarray(plan.get('reference_intrinsics',intrinsics(size[0])));pose=np.asarray(plan.get('front_alignment',{}).get('camera_to_world',np.eye(4)))
        x,z=obj['position'];base=(np.array([x,0.,z])-pose[:3,3])@pose[:3,:3];direction=np.array([0.,1.,0.])@pose[:3,:3];slope=(float(box[3])*size[1]-K[1,2])/K[1,1];denominator=direction[1]-slope*direction[2]
        estimate=(slope*base[2]-base[1])/denominator if abs(denominator)>1e-8 else obj.get('bottom_y',0.)
        return float(np.clip(estimate,-h/2+height,h/2))
    if basis=='floor_contact':return h/2
    if basis=='ceiling_contact':return -h/2+height
    if basis=='absolute_height':return h/2-float(spec['value'])
    if basis=='support_surface':
        parents={o['id']:o for o in plan['objects']};parent=parents[spec['parent']]
        return bottom_y(plan,parent,overrides,seen)-float(overrides.get(parent['id'],parent['dimensions'][1]))*spec['fraction']
    raise ValueError('Unresolved placement basis: '+str(basis))

def resolve(plan):
    capture(plan);objects={o['id']:o for o in plan['objects']};ordered=[];done=set();active=set()
    def visit(obj):
        if obj['id'] in done:return
        if obj['id'] in active:raise ValueError('Cyclic support: '+obj['id'])
        active.add(obj['id']);spec=obj['placement_spec'];parent=obj.get('support','floor')
        if parent!=spec['parent']:raise ValueError('Support changed without a new placement specification: '+obj['id'])
        if parent!='floor':
            if parent not in objects:raise ValueError('Unknown support: '+str(parent))
            visit(objects[parent])
        value=bottom_y(plan,obj);obj['bottom_y']=value
        if spec['basis']=='support_surface':obj['support_fraction']=float(spec['fraction'])
        obj['resolved_placement']=dict(bottom_y=value,bottom_height_above_floor=plan['room']['size'][1]/2-value,basis=spec['basis'],derived=True)
        active.remove(obj['id']);done.add(obj['id']);ordered.append(obj)
    for obj in plan['objects']:visit(obj)
    return ordered
