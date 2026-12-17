"""Re-evaluate unresolved support using actual geometry and the same source image."""
import copy,json,os,time
from pathlib import Path
import numpy as np,trimesh
from PIL import Image
from scipy.ndimage import binary_dilation

class SourceAgreement:
    def __init__(self,plan,folder,meshes):
        from .front_alignment import source_mask
        from .reference_frame import reference_image_size
        self.plan=plan;self.folder=Path(folder);self.names=list(meshes);self.size=tuple(reference_image_size(plan,folder));self.targets={o['id']:source_mask(self.folder,o,self.size) for o in plan['objects'] if o.get('evidence')=='front'}
    def score(self,meshes):
        from .mesh_scene import MeshRenderer
        parts=[meshes[k] for k in self.names];owners=np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts]);labels=[dict(name=k,material='generated_asset') for k in self.names]
        faces=MeshRenderer(trimesh.util.concatenate(parts),labels,owners).render(np.asarray(self.plan['reference_intrinsics']),np.asarray(self.plan['front_alignment']['camera_to_world']),self.size[0])['faces'];image=np.full(faces.shape,-1);valid=faces>=0;image[valid]=owners[faces[valid]];scores={};areas={}
        for key,goal in self.targets.items():
            predicted=image==self.names.index(key);scores[key]=float((predicted&goal).sum()/max(1,(predicted|goal).sum()));areas[key]=max(1,int(goal.sum()))
        return scores,sum(scores[k]*areas[k] for k in scores)/max(1,sum(areas.values())),float(np.mean(list(scores.values()))) if scores else 0.

def architecture_context(plan,folder,obj,mask):
    path=Path(folder)/'planning/visible_grounding.json';observed=set(obj.get('support_observation',{}).get('contact_targets',[]));selected=obj.get('support_observation',{}).get('selected',{}).get('parent_object')
    if selected in ('wall','ceiling','floor'):observed.add(selected)
    if not path.exists():return observed
    ring=binary_dilation(mask,iterations=max(2,int(np.sqrt(max(1,mask.sum()))*.15)))&~mask
    if not ring.any():return observed
    for d in json.loads(path.read_text()).get('detections',[]):
        label=d.get('label','').lower();p=Path(folder)/'planning'/d.get('mask_path','')
        if label not in ('wall','ceiling','floor') or not p.is_file():continue
        context=np.asarray(Image.open(p).convert('L').resize((mask.shape[1],mask.shape[0]),Image.Resampling.NEAREST))>127
        if float((context&ring).sum()/ring.sum())>=.5:observed.add(label)
    return observed

def candidates(plan,obj,meshes,folder,agreement,audit=None):
    from .learned_scene import contact_height
    if audit is None:audit={}
    from .front_alignment import projection
    objects={o['id']:o for o in plan['objects']};by_detection={o.get('source_detection_id'):o['id'] for o in plan['objects']};obs=obj.get('support_observation',{});key=obj['id'];mesh=meshes[key];center=mesh.bounds.mean(0);parents=[]
    for c in obs.get('candidates',[]):
        value=c.get('parent_object',c.get('parent'));value=by_detection.get(value,value)
        if value in objects and value!=key and value not in parents:parents.append(value)
    rejected=obs.get('rejected_parent')
    if rejected in objects and rejected not in parents:parents.insert(0,rejected)
    # Geometry adds alternatives, never a category-name rule.
    for parent,m in meshes.items():
        if parent not in objects or parent==key or parent in parents:continue
        gap=np.maximum(np.maximum(m.bounds[0,[0,2]]-mesh.bounds[1,[0,2]],mesh.bounds[0,[0,2]]-m.bounds[1,[0,2]]),0)
        if np.linalg.norm(gap)<.15*np.linalg.norm(plan['room']['size']):parents.append(parent)
    goal=agreement.targets.get(key);K=np.asarray(plan['reference_intrinsics']);pose=np.asarray(plan['front_alignment']['camera_to_world']);size=np.array(agreement.size);proposals=[]
    target=np.asarray(obj.get('source_box') or [0,0,1,1])
    context=architecture_context(plan,folder,obj,goal) if goal is not None else set()
    room=np.asarray(plan['room']['size']);ray=np.r_[((target[:2]+target[2:])/2)*size,1.]@np.linalg.inv(K).T@pose[:3,:3].T;eye=pose[:3,3]
    surfaces=[]
    if 'wall' in context:surfaces+=[(axis,side) for axis in [0,2] for side in [-1,1]]
    if 'ceiling' in context:surfaces.append((1,-1))
    if 'floor' in context:surfaces.append((1,1))
    for axis,side in surfaces:
        plane=side*room[axis]/2;coordinate=plane-side*mesh.extents[axis]/2
        if abs(ray[axis])<1e-8:continue
        depth=(coordinate-eye[axis])/ray[axis]
        if depth<=0:continue
        goal_center=eye+ray*depth;delta=goal_center-center;transform=np.eye(4);transform[:3,3]=delta;trial=mesh.copy().apply_transform(transform)
        yield dict(parent='wall' if axis!=1 else 'floor' if side==1 else 'ceiling',kind='image_context_surface',axis=axis,side=side,transform=transform,yaw=0.,bottom=float(trial.bounds[1,1]))
    for parent in parents:
        # Reject cycles before rendering or modifying the support graph.
        node=parent;seen={key};cyclic=False
        while node in objects:
            if node in seen:cyclic=True;break
            seen.add(node);node=objects[node].get('support')
        if cyclic:
            audit['cyclic_parent']=audit.get('cyclic_parent',0)+1;continue
        base=meshes[parent];ranked=[]
        for yaw in [0.,-5.,5.,-15.,15.]:
            rotation=trimesh.transformations.rotation_matrix(np.deg2rad(yaw),[0,1,0],point=center)
            vertices=trimesh.transform_points(mesh.vertices[::max(1,len(mesh.vertices)//600)],rotation)
            for x in np.linspace(base.bounds[0,0],base.bounds[1,0],9):
                for z in np.linspace(base.bounds[0,2],base.bounds[1,2],9):
                    delta=np.array([x-center[0],0,z-center[2]])
                    # Cheap projection ranking only; actual contact is checked next.
                    box,_=projection(vertices+delta,K,pose,size)
                    ranked.append((float(np.linalg.norm(box-target)),rotation,delta,yaw))
        for _,rotation,delta,yaw in sorted(ranked,key=lambda x:x[0])[:32]:
            trial=mesh.copy().apply_transform(rotation).apply_translation(delta)
            audit['support_surface_probes']=audit.get('support_surface_probes',0)+1
            try:height=contact_height(base,trial,target_height=mesh.bounds[1,1])
            except ValueError as error:
                reason=str(error);failures=audit.setdefault('contact_probe_rejections',{});failures[reason]=failures.get(reason,0)+1;continue
            delta=delta.copy();delta[1]=height-trial.bounds[1,1];transform=rotation.copy();transform[:3,3]+=delta;trial.apply_translation([0,delta[1],0])
            yield dict(parent=parent,kind='actual_support_surface',transform=transform,yaw=yaw,bottom=height)

def reassess(plan,placed,background,folder,*,budget_seconds=None):
    from .mesh_interference import CollisionState
    from .placement_constraints import capture
    folder=Path(folder);start=time.monotonic();budget=float(budget_seconds if budget_seconds is not None else os.environ.get('WORLDGS_SUPPORT_REASSESS_SECONDS','30'));meshes=dict(background,**placed);agreement=SourceAgreement(plan,folder,meshes);scores,area,mean=agreement.score(meshes);before=dict(scores);before_area=area;before_mean=mean;objects={o['id']:o for o in plan['objects']};records=[];moves=[]
    unresolved=[o for o in plan['objects'] if o.get('support_observation',{}).get('decision')=='image_anchor']
    for obj in unresolved:
        key=obj['id'];record=dict(object=key,attempts=0,rejections={},candidate_search={},status='unresolved');best=None
        state=CollisionState(meshes)
        from .rigid_interference import descendants
        group=descendants(objects,key)
        initial_rows=state.inspect(plan);initial_pairs={tuple(sorted([x['a'],x['b']])) for x in initial_rows if x['correction_candidate']}
        if time.monotonic()-start>=budget:record['status']='budget_exhausted';records.append(record);continue
        for proposal in candidates(plan,obj,meshes,folder,agreement,record['candidate_search']):
            if time.monotonic()-start>=budget:break
            record['attempts']+=1;candidate=meshes[key].copy().apply_transform(proposal['transform']);size=np.asarray(plan['room']['size'])/2
            def reject(reason):record['rejections'][reason]=record['rejections'].get(reason,0)+1
            if (candidate.bounds[0]<-size-1e-5).any() or (candidate.bounds[1]>size+1e-5).any():reject('outside_room');continue
            trial=dict(meshes)
            for member in group:trial[member]=meshes[member].copy().apply_transform(proposal['transform'])
            trial_plan=copy.deepcopy(plan);trial_obj=next(o for o in trial_plan['objects'] if o['id']==key);trial_obj['support']=proposal['parent'] if proposal['parent'] in objects else 'floor'
            state.set({member:proposal['transform'] for member in group});rows=state.inspect(trial_plan);pairs={tuple(sorted([x['a'],x['b']])) for x in rows if x['correction_candidate']}
            if pairs-initial_pairs:reject('new_non_support_surface_event');continue
            if proposal['parent'] in objects and meshes[proposal['parent']].is_watertight:
                probes=candidate.vertices[::max(1,len(candidate.vertices)//96)]
                inside=trimesh.proximity.signed_distance(meshes[proposal['parent']],probes)
                if np.max(inside)>max(1e-5,candidate.extents.min()*.01):reject('closed_support_penetration');continue
            if proposal['parent'] in ('wall','floor','ceiling'):
                contacts=[row for row in rows if key in (row['a'],row['b']) and (row['a'] not in objects or row['b'] not in objects) and row['surface_contact_or_intersection']]
                if not contacts:reject('no_actual_architecture_contact');continue
            values,aggregate,equal=agreement.score(trial)
            if aggregate+1e-12<before_area or equal+1e-12<before_mean or values.get(key,0)+1e-12<scores.get(key,0):reject('source_image_deterioration');continue
            score=(values.get(key,0),aggregate,-float(np.linalg.norm(candidate.bounds.mean(0)-meshes[key].bounds.mean(0))))
            if best is None or score>best['score']:best=dict(proposal=proposal,score=score,values=values,area=aggregate,mean=equal)
        if best:
            p=best['proposal']
            for member in group:
                original=placed[member];lengths=original.edges_unique_length.copy();original.apply_transform(p['transform'])
                if not np.allclose(original.edges_unique_length,lengths,atol=1e-8,rtol=1e-8):raise RuntimeError('Support reassessment changed shape')
                objects[member]['position']=original.bounds.mean(0)[[0,2]].tolist();objects[member]['bottom_y']=float(original.bounds[1,1]);objects[member]['yaw']+=p['yaw'];meshes[member]=original
            original=placed[key]
            obj['position']=original.bounds.mean(0)[[0,2]].tolist();obj['bottom_y']=p['bottom'];obs=obj['support_observation'];obs['previous_selected']=copy.deepcopy(obs.get('selected'));obs['selected']=dict(parent_object=p['parent'],evidence='Actual contact candidate with preserved source-image agreement',mandatory=False);obs['resolution_status']='reassessed_static_contact';obs['decision']='support_surface' if p['parent'] in objects else 'wall_contact' if p['parent']=='wall' else 'floor_contact' if p['parent']=='floor' else 'ceiling_contact';obs['legacy_coordinate_adapter']=p['parent']=='wall'
            obj.pop('placement_spec',None);obj.pop('resolved_placement',None);obj.pop('mount_bottom_height',None);obj.pop('support_fraction',None)
            obj['support']=p['parent'] if p['parent'] in objects else 'floor'
            if p['parent'] in objects:
                base=meshes[p['parent']];obj['support_fraction']=float(np.clip((base.bounds[1,1]-original.bounds[1,1])/max(1e-8,base.extents[1]),0,1))
            elif p['parent']=='wall':obj['mount_bottom_height']=float(plan['room']['size'][1]/2-p['bottom']);obs['contact_targets']=['wall'];obs['wall_attachment']=dict(axis=p['axis'],side=p['side'])
            capture(plan);meshes[key]=original;scores=best['values'];area=best['area'];mean=best['mean'];record.update(status='reassessed_static_contact',parent=p['parent'],kind=p['kind'],source_iou=scores.get(key),shape_preserved=True);moves.append(key)
        if not best:record['reason']='no_contact_candidate' if not record['attempts'] else 'no_candidate_preserved_geometry_and_source_image'
        records.append(record)
    plan['unresolved_support_hypotheses']=[row for row in plan.get('unresolved_support_hypotheses',[]) if row['object'] not in moves]
    report=dict(version=1,semantic_gate=False,shape_preserved=True,source_iou_before=before,source_iou_after=scores,source_aggregate_before=before_area,source_aggregate_after=area,source_equal_object_before=before_mean,source_equal_object_after=mean,objects=records,resolved= moves,remaining=[o['id'] for o in plan['objects'] if o.get('support_observation',{}).get('decision')=='image_anchor'],budget_exhausted=time.monotonic()-start>=budget,seconds=time.monotonic()-start,scope='static contact re-evaluation; no dynamics or volumetric penetration certification')
    (folder/'interference').mkdir(exist_ok=True);(folder/'interference/support_reassessment.json').write_text(json.dumps(report,indent=2));plan['support_reassessment']=report;return report
