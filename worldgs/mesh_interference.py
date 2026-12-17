"""Always-on geometric inspection. Surface events are not a semantic gate."""
import itertools,json
import numpy as np
import trimesh

class CollisionState:
    def __init__(self,meshes):
        self.meshes=meshes;self.transforms={k:np.eye(4) for k in meshes};self.managers={}
        for key,mesh in meshes.items():
            manager=trimesh.collision.CollisionManager();manager.add_object(key,mesh);self.managers[key]=manager
    def set(self,transforms):
        self.transforms={key:np.asarray(transforms.get(key,np.eye(4))).copy() for key in self.meshes}
        for key in self.meshes:self.managers[key].set_transform(key,self.transforms[key])
    def placed(self):return {key:mesh.copy().apply_transform(self.transforms[key]) for key,mesh in self.meshes.items()}
    def inspect(self,plan,details=True):
        objects={o['id']:o for o in plan['objects']};placed=self.placed();rows=[]
        for a,b in itertools.combinations(self.meshes,2):
            if a not in objects and b not in objects:continue
            ma,mb=placed[a],placed[b];depth=np.minimum(ma.bounds[1],mb.bounds[1])-np.maximum(ma.bounds[0],mb.bounds[0]);near=bool((depth>=-1e-7).all())
            direct=objects.get(a,{}).get('support')==b or objects.get(b,{}).get('support')==a
            h=plan['room']['size'][1]
            for obj_id,other in [(a,b),(b,a)]:
                if obj_id not in objects or other in objects:continue
                spec=objects[obj_id].get('placement_spec',{});m=placed[other]
                if spec.get('basis')=='floor_contact' and np.isclose(m.bounds[0,1],h/2) and m.extents[1]<.2:direct=True
                if spec.get('basis')=='ceiling_contact' and np.isclose(m.bounds[1,1],-h/2) and m.extents[1]<.2:direct=True
            event=bool(self.managers[a].in_collision_other(self.managers[b])) if near else False
            containment=False
            if near and not event:
                for outer,inner in [(ma,mb),(mb,ma)]:
                    if outer.is_watertight:
                        points=inner.vertices[np.linspace(0,len(inner.vertices)-1,min(16,len(inner.vertices))).astype(int)]
                        if outer.contains(points).any():containment=True;break
            tangential=event and float(depth.min())<=1e-7
            candidate=(event or containment) and not direct and not tangential
            row=dict(a=a,b=b,aabb_overlap=bool((depth>0).all()),surface_contact_or_intersection=event,positive_containment_sample=containment,declared_support_pair=bool(direct),tangential_aabb_contact=bool(tangential),correction_candidate=bool(candidate),classification='declared_support_contact' if direct else 'sampled_containment' if containment else 'surface_event_uncertain_volume' if candidate else 'tangential_contact' if tangential else 'no_surface_event')
            if details:row.update(a_watertight=bool(ma.is_watertight),b_watertight=bool(mb.is_watertight),aabb_overlap_axes=depth.tolist(),penetration_volume=None)
            rows.append(row)
        return rows

def world_meshes(plan,meshes):
    from .semantic_plan import resolve_supports
    resolve_supports(plan);result={}
    for obj,mesh in zip(plan['objects'],meshes):
        m=mesh.copy();m.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(obj['yaw']),[0,1,0]));x,z=obj['position'];m.apply_translation([x,obj['bottom_y']-m.bounds[1,1],z]);result[obj['id']]=m
    return result

def record(folder,stage,plan,placed,background):
    from pathlib import Path
    state=CollisionState(dict(background,**placed));rows=state.inspect(plan)
    from .learned_scene import contact_height
    supports=[]
    for obj in plan['objects']:
        parent=obj.get('support','floor')
        if parent=='floor':continue
        entry=dict(object=obj['id'],support=parent)
        try:
            height=contact_height(placed[parent],placed[obj['id']],target_height=placed[obj['id']].bounds[1,1] if obj.get('support_observation') else None);entry.update(basal_probe='passed',signed_gap=height-float(placed[obj['id']].bounds[1,1]))
        except ValueError as error:entry.update(basal_probe='unresolved',reason=str(error))
        supports.append(entry)
    report=dict(stage=stage,unresolved_support_hypotheses=plan.get('unresolved_support_hypotheses',[]),semantic_gate=False,inspection_always_on=True,support_checks=supports,pairs=rows,non_support_candidates=sum(x['correction_candidate'] for x in rows),limitations=['Surface contact/intersection does not establish penetration volume','No dynamic stability, friction or center-of-mass simulation'])
    path=Path(folder)/'interference';path.mkdir(exist_ok=True);(path/(stage+'.json')).write_text(json.dumps(report,indent=2));return report
