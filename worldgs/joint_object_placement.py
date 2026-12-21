"""Coupled rigid placement over interference components and support hierarchies."""
import copy,json,os,time
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from .mesh_interference import CollisionState
from .rigid_interference import descendants,rigid_matrix

def connected_components(rows,objects):
    graph={key:set() for key in objects}
    for row in rows:
        if not row['correction_candidate']:continue
        a,b=row['a'],row['b']
        if a in graph and b in graph:graph[a].add(b);graph[b].add(a)
        elif a in graph:graph[a].add(a)
        elif b in graph:graph[b].add(b)
    visited=set();result=[]
    for key in sorted(graph):
        if key in visited or not graph[key]:continue
        stack=[key];component=set()
        while stack:
            item=stack.pop()
            if item in component:continue
            component.add(item);stack.extend(graph[item]-component)
        visited|=component
        result.append(sorted(component))
    return result

def hierarchy_order(objects,keys):
    def depth(key):
        seen=set();value=0;parent=objects[key].get('support','floor')
        while parent in objects:
            if parent in seen:raise ValueError('Cyclic support graph')
            seen.add(parent);value+=1;parent=objects[parent].get('support','floor')
        return value
    return sorted(keys,key=lambda key:(depth(key),key))

def coupled_proposals(rows,meshes,objects):
    proposals=[]
    for component in connected_components(rows,objects):
        edges=[row for row in rows if row['correction_candidate'] and (row['a'] in component or row['b'] in component)]
        # Simultaneous repulsion of every object in a connected component.
        for axis in [0,2]:
            forces={key:np.zeros(3) for key in component}
            for row in edges:
                a,b=row['a'],row['b'];ba,bb=meshes[a].bounds,meshes[b].bounds
                negative=bb[0,axis]-ba[1,axis]-1e-5;positive=bb[1,axis]-ba[0,axis]+1e-5;delta=min([negative,positive],key=abs)
                if a in forces and b in forces:forces[a][axis//2]+=delta/2;forces[b][axis//2]-=delta/2
                elif a in forces:forces[a][axis//2]+=delta
                elif b in forces:forces[b][axis//2]-=delta
            for fraction in [.1,.25,.5,1.]:
                motion={key:(forces[key]*fraction).tolist() for key in component if np.linalg.norm(forces[key])>0}
                if motion:proposals.append(dict(kind='component_joint_translation',component=component,motion=motion))
        # Coupled pair directions include asymmetric splits and paired rotations.
        for row in edges:
            a,b=row['a'],row['b'];ba,bb=meshes[a].bounds,meshes[b].bounds
            for axis in [0,2]:
                for delta in [bb[0,axis]-ba[1,axis]-1e-5,bb[1,axis]-ba[0,axis]+1e-5]:
                    for split in [.5,.25,.75]:
                        motion={}
                        if a in objects and b in objects:
                            va=np.zeros(3);vb=np.zeros(3);va[axis//2]=delta*split;vb[axis//2]=-delta*(1-split);motion={a:va.tolist(),b:vb.tolist()}
                        elif a in objects:
                            va=np.zeros(3);va[axis//2]=delta;motion={a:va.tolist()}
                        elif b in objects:
                            vb=np.zeros(3);vb[axis//2]=-delta;motion={b:vb.tolist()}
                        for fraction in [.25,.5,1.]:proposals.append(dict(kind='pair_joint_translation',component=component,motion={k:(np.array(v)*fraction).tolist() for k,v in motion.items()}))
            if a in objects and b in objects:
                for angle in [-2.,2.,-5.,5.]:proposals.append(dict(kind='pair_joint_rotation',component=component,motion={a:[0,0,angle],b:[0,0,-angle]}))
    return proposals

def separation_cost(rows,meshes):
    # A continuous AABB separation proxy, activated only by real surface events.
    # This is explicitly NOT penetration depth or intersection volume.
    value=0.
    for row in rows:
        if not row['correction_candidate']:continue
        a,b=meshes[row['a']],meshes[row['b']];depth=np.maximum(np.minimum(a.bounds[1],b.bounds[1])-np.maximum(a.bounds[0],b.bounds[0]),0)
        scale=max(.05,min(float(np.linalg.norm(a.extents)),float(np.linalg.norm(b.extents))))
        value+=1.+float(min(depth[0],depth[2]))/scale
    return value

def refine_joint(plan,placed,background,folder,*,budget_seconds=None,max_moves=6,strategy=None):
    from .front_alignment import source_mask
    from .mesh_scene import MeshRenderer
    from .learned_scene import contact_height
    from .reference_frame import reference_image_size
    folder=Path(folder);objects={o['id']:o for o in plan['objects']};state=CollisionState(dict(background,**placed));transforms={key:np.eye(4) for key in state.meshes};w,h=map(int,reference_image_size(plan,folder))
    if w!=h:raise ValueError('Current renderer requires square reference')
    K=np.asarray(plan['reference_intrinsics']);pose=np.asarray(plan['front_alignment']['camera_to_world']);names=list(state.meshes);index={name:i for i,name in enumerate(names)}
    targets={key:source_mask(folder,o,(w,h)) for key,o in objects.items() if o.get('evidence')=='front'}
    def scores(meshes,resolution):
        factor=resolution/w;k=K.copy();k[:2,:2]*=factor;k[:2,2]=(k[:2,2]+.5)*factor-.5
        parts=[meshes[name] for name in names];owners=np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts]);labels=[dict(name=name,material='generated_asset') for name in names]
        hit=MeshRenderer(trimesh.util.concatenate(parts),labels,owners).render(k,pose,resolution)['faces'];ids=np.full(hit.shape,-1,int);valid=hit>=0;ids[valid]=owners[hit[valid]];values={};areas={}
        for key,target in targets.items():
            if resolution!=w:target=np.asarray(Image.fromarray(target.astype(np.uint8)*255).resize((resolution,resolution),Image.Resampling.NEAREST))>127
            pred=ids==index[key];values[key]=float((pred&target).sum()/max(1,(pred|target).sum()));areas[key]=max(1,int(target.sum()))
        aggregate=sum(values[k]*areas[k] for k in values)/max(1,sum(areas.values()))
        return values,float(aggregate)
    def supported(meshes):
        for key,obj in objects.items():
            parent=obj.get('support','floor')
            if parent=='floor':continue
            if parent not in meshes:return False
            try:level=contact_height(meshes[parent],meshes[key],target_height=meshes[key].bounds[1,1] if obj.get('support_observation') else None)
            except ValueError:return False
            if abs(level-meshes[key].bounds[1,1])>1e-5:return False
        return True
    baseline_meshes=state.placed();initial=state.inspect(plan);current=initial;current_meshes=baseline_meshes
    from .source_layout_guard import measure as measure_layout,preserves as preserves_layout
    layout_baseline=measure_layout(plan,current_meshes)
    baseline_iou,baseline_scene=scores(current_meshes,w);current_iou=baseline_iou.copy();current_scene=baseline_scene;baseline_object_mean=float(np.mean(list(baseline_iou.values()))) if baseline_iou else 0.
    cost=lambda rows,meshes,transforms: strategy.cost(rows,meshes,transforms) if strategy is not None else separation_cost(rows,meshes)
    normalization=max(1e-8,cost(initial,current_meshes,transforms)) if strategy is not None else max(1.,separation_cost(initial,current_meshes));scene_scale=float(np.linalg.norm(plan['room']['size']));weight=dict(image=1.,interference=1.,movement=.05)
    def objective(rows,meshes,aggregate,pose_transforms):
        displacement=np.mean([np.linalg.norm(meshes[k].bounds.mean(0)-baseline_meshes[k].bounds.mean(0))/scene_scale for k in objects])
        return float(weight['image']*(1-aggregate)+weight['interference']*cost(rows,meshes,pose_transforms)/normalization+weight['movement']*displacement)
    initial_objective=objective(current,current_meshes,current_scene,transforms);current_objective=initial_objective;moves=[];updates=[];rejected={};deadline=time.monotonic()+float(budget_seconds if budget_seconds is not None else os.environ.get('WORLDGS_RIGID_INTERFERENCE_SECONDS','30'))
    def reject(reason):rejected[reason]=rejected.get(reason,0)+1
    for iteration in range(max_moves):
        if time.monotonic()>=deadline:break
        if strategy is None and not any(r['correction_candidate'] for r in current):break
        if strategy is not None:
            if cost(current,current_meshes,transforms)<=1e-12:break
            strategy.current_transforms=transforms
        best=None;examined=0
        for proposal in (strategy.proposals(current,current_meshes,iteration) if strategy is not None else coupled_proposals(current,current_meshes,objects)):
            if time.monotonic()>=deadline:break
            trial={k:v.copy() for k,v in transforms.items()};atomic=[]
            for root in hierarchy_order(objects,proposal['motion']):
                dx,dz,angle=proposal['motion'][root]
                relative=trial[root]@np.linalg.inv(transforms[root]);center=trimesh.transform_points(current_meshes[root].bounds.mean(0)[None],relative)[0]
                motion=rigid_matrix(center,dx,dz,angle);group=descendants(objects,root)
                for key in group:trial[key]=motion@trial[key]
                atomic.append(dict(root=root,group=sorted(group),translation_xz=[dx,dz],yaw_degrees=angle,transform=motion.tolist()))
            if strategy is not None:
                try:
                    settled=strategy.settle(trial,state.meshes)
                    for key in objects:
                        dy=float(settled[key][1,3]-trial[key][1,3])
                        if abs(dy)>1e-12:
                            shift=np.eye(4);shift[1,3]=dy
                            atomic.append(dict(root=key,group=[key],translation_xz=[0.,0.],translation_y=dy,yaw_degrees=0.,transform=shift.tolist()))
                    trial=settled
                except ValueError:reject('support_settling_unresolved');continue
            state.set(trial);candidate=state.inspect(plan,details=False);meshes=state.placed();examined+=1
            if cost(candidate,meshes,trial)>=cost(current,current_meshes,transforms)-1e-12:reject('no_joint_interference_progress');continue
            if strategy is not None and sum(r['correction_candidate'] for r in candidate)>sum(r['correction_candidate'] for r in current):reject('new_surface_events');continue
            bounds=np.asarray(plan['room']['size'])/2
            if any((mesh.bounds[0]<-bounds-1e-5).any() or (mesh.bounds[1]>bounds+1e-5).any() for key,mesh in meshes.items() if key in objects):reject('outside_existing_room');continue
            if not supported(meshes):reject('support_not_preserved');continue
            if not preserves_layout(layout_baseline,measure_layout(plan,meshes),[w,h]):reject('source_object_layout_deterioration');continue
            values,aggregate=scores(meshes,w)
            loss=objective(candidate,meshes,aggregate,trial)
            if strategy is not None:strategy.observe(proposal,loss)
            if aggregate+1e-12<baseline_scene:reject('aggregate_source_mask_deterioration');continue
            object_mean=float(np.mean(list(values.values()))) if values else 0.
            if object_mean+1e-12<baseline_object_mean:reject('equal_object_source_mask_deterioration');continue
            if loss>=current_objective-1e-12:reject('joint_objective_not_improved');continue
            if plan.get('relations'):
                from .semantic_plan import validate_plan
                proposed=copy.deepcopy(plan)
                for o in proposed['objects']:
                    o['position']=meshes[o['id']].bounds.mean(0)[[0,2]].tolist();o['yaw']+=sum(a['yaw_degrees'] for a in atomic if o['id'] in a['group'])
                try:validate_plan(proposed,check_overlap=False)
                except ValueError:reject('original_prompt_relation_or_geometry');continue
            if best is None or loss<best['loss']:best=dict(loss=loss,trial=trial,rows=candidate,meshes=meshes,values=values,aggregate=aggregate,atomic=atomic,proposal=proposal)
            # Collect a small best-of set instead of accepting the first object move.
            if strategy is None and best is not None and examined>=24:break
        if strategy is not None:strategy.update_population()
        if best is None:
            state.set(transforms)
            if strategy is not None and strategy.elite:continue
            break
        before_events=sum(r['correction_candidate'] for r in current);before_loss=current_objective
        transforms=best['trial'];current_meshes=best['meshes'];current_iou=best['values'];current_scene=best['aggregate'];current_objective=best['loss'];state.set(transforms);current=state.inspect(plan)
        update=dict(iteration=iteration,component=best['proposal']['component'],kind=best['proposal']['kind'],phase=best['proposal'].get('phase','joint_component'),joint_object_count=len(best['atomic']),motions=best['atomic'],objective_before=before_loss,objective_after=current_objective,before_events=before_events,after_events=sum(r['correction_candidate'] for r in current),aggregate_source_iou=current_scene)
        updates.append(update)
        for item in best['atomic']:moves.append(dict(item,joint_update=iteration,before_events=before_events,after_events=update['after_events']))
    invariant=True
    for key,mesh in placed.items():
        before=mesh.edges_unique_length.copy();faces=mesh.faces.copy();mesh.apply_transform(transforms[key]);invariant &= np.array_equal(faces,mesh.faces) and np.allclose(before,mesh.edges_unique_length,atol=1e-8,rtol=1e-8)
        obj=objects[key];obj['position']=mesh.bounds.mean(0)[[0,2]].tolist();obj['bottom_y']=float(mesh.bounds[1,1]);obj['realized_dimensions']=mesh.extents.tolist();obj['yaw']+=sum(item['yaw_degrees'] for item in moves if key in item['group'])
    if not invariant:raise RuntimeError('Joint rigid placement changed object shape')
    report=dict(method='joint_object_components_v1',optimization_scope='simultaneous x,z,yaw of coupled objects with support descendants; camera and shape fixed',semantic_gate=False,shape_and_size_preserved=True,invariant_scope='joint_interference_stage_only',source_iou_before=baseline_iou,source_iou_after=current_iou,source_aggregate_before=baseline_scene,source_aggregate_after=current_scene,source_layout_guard='per-object projected center, size and observed separated-box ordering; fixed camera',source_aggregate_definition='area-weighted mean visible-mask IoU; individual shape IoUs may trade off within source-layout guard',source_equal_object_before=baseline_object_mean,source_equal_object_after=float(np.mean(list(current_iou.values()))) if current_iou else 0.,objective_weights=weight,objective_before=initial_objective,objective_after=current_objective,interference_cost_definition='surface-event count plus normalized AABB separation proxy; not penetration volume',before_events=sum(r['correction_candidate'] for r in initial),after_events=sum(r['correction_candidate'] for r in current),joint_updates=updates,moves=moves,rejected_candidates=rejected,remaining_pairs=[row for row in current if row['correction_candidate']],budget_exhausted=time.monotonic()>=deadline,unresolved_policy='record; no forced shape change or new semantic requirement')
    if strategy is not None:
        report.update(method='research_support_distance_population_v1',optimization_scope='coupled x,z,yaw plus topological vertical contact settling; camera and shape fixed',interference_cost_definition='convex-union sampled inside distance with real-surface event residual; approximate',research_details=strategy.report(initial,current,current_meshes,transforms))
    path=folder/'interference';path.mkdir(exist_ok=True);(path/'rigid_correction.json').write_text(json.dumps(report,indent=2));(path/'joint_object_correction.json').write_text(json.dumps(report,indent=2));return report
