"""Bounded rigid search with support groups and no source-mask deterioration."""
import copy,json,os,time
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from .mesh_interference import CollisionState

def descendants(objects,root):
    group={root};changed=True
    while changed:
        new={k for k,o in objects.items() if o.get('support') in group or (o.get('image_relation',{}).get('kind')=='attached_to' and o.get('image_relation',{}).get('applied') and o['image_relation'].get('parent') in group)};changed=not new<=group;group|=new
    return group

def rigid_matrix(center,dx,dz,yaw):
    matrix=trimesh.transformations.rotation_matrix(np.deg2rad(yaw),[0,1,0]);matrix[:3,3]=np.asarray(center)-matrix[:3,:3]@np.asarray(center)+[dx,0,dz];return matrix

def refine_legacy(plan,placed,background,folder,*,budget_seconds=None,max_moves=6):
    from .front_alignment import source_mask
    from .mesh_scene import MeshRenderer
    from .learned_scene import contact_height
    from .reference_frame import reference_image_size
    folder=Path(folder);objects={o['id']:o for o in plan['objects']};state=CollisionState(dict(background,**placed));transforms={key:np.eye(4) for key in state.meshes};original={key:m.copy() for key,m in placed.items()}
    size=reference_image_size(plan,folder);w,h=map(int,size)
    if w!=h:raise ValueError('Renderer currently requires square reference')
    K=np.asarray(plan['reference_intrinsics']);pose=np.asarray(plan['front_alignment']['camera_to_world']);names=list(state.meshes);index={name:i for i,name in enumerate(names)}
    full={key:source_mask(folder,o,(w,h)) for key,o in objects.items() if o.get('evidence')=='front'}
    def scores(meshes,resolution):
        factor=resolution/w;k=K.copy();k[:2,:2]*=factor;k[:2,2]=(k[:2,2]+.5)*factor-.5
        parts=[meshes[name] for name in names];owners=np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts]);labels=[dict(name=name,material='generated_asset') for name in names]
        hit=MeshRenderer(trimesh.util.concatenate(parts),labels,owners).render(k,pose,resolution)['faces'];ids=np.full(hit.shape,-1,int);valid=hit>=0;ids[valid]=owners[hit[valid]];result={}
        for key,target in full.items():
            if resolution!=w:target=np.asarray(Image.fromarray(target.astype(np.uint8)*255).resize((resolution,resolution),Image.Resampling.NEAREST))>127
            pred=ids==index[key];result[key]=float((pred&target).sum()/max(1,(pred|target).sum()))
        return result
    current_meshes=state.placed();baseline=scores(current_meshes,w);lowres=min(w,128);current_low=scores(current_meshes,lowres);current_full=baseline.copy();initial=state.inspect(plan);current=initial;moves=[];rejected={};deadline=time.monotonic()+float(budget_seconds if budget_seconds is not None else os.environ.get('WORLDGS_RIGID_INTERFERENCE_SECONDS','30'))
    def reject(reason):rejected[reason]=rejected.get(reason,0)+1
    def supported(meshes):
        for key,o in objects.items():
            parent=o.get('support','floor')
            if parent=='floor':continue
            try:level=contact_height(meshes[parent],meshes[key])
            except ValueError:return False
            if abs(level-meshes[key].bounds[1,1])>1e-5:return False
        return True
    def count(rows):return sum(row['correction_candidate'] for row in rows)
    for iteration in range(max_moves):
        if not count(current) or time.monotonic()>=deadline:break
        involved=sorted({key for row in current if row['correction_candidate'] for key in [row['a'],row['b']] if key in objects});accepted=False
        for root in involved:
            group=descendants(objects,root);center=current_meshes[root].bounds.mean(0)
            options=[(axis*step,other*step,0.) for step in [.01,.02,.04,.08] for axis,other in [(1,0),(-1,0),(0,1),(0,-1)]]
            for event in current:
                if not event['correction_candidate']:continue
                for member,other in [(event['a'],event['b']),(event['b'],event['a'])]:
                    if member not in group or other in group:continue
                    a=current_meshes[member].bounds;b=current_meshes[other].bounds
                    for axis in [0,2]:
                        for delta in [b[0,axis]-a[1,axis]-1e-5,b[1,axis]-a[0,axis]+1e-5]:options.append((float(delta) if axis==0 else 0.,float(delta) if axis==2 else 0.,0.))
            options += [(0.,0.,angle) for angle in [-2.,2.,-5.,5.]]
            for dx,dz,angle in options:
                if time.monotonic()>=deadline:break
                trial={key:value.copy() for key,value in transforms.items()};motion=rigid_matrix(center,dx,dz,angle)
                for key in group:trial[key]=motion@trial[key]
                state.set(trial);candidate=state.inspect(plan,details=False)
                if count(candidate)>=count(current):reject('no_surface_candidate_reduction');continue
                meshes=state.placed();bounds=np.array(plan['room']['size'])/2
                if any((m.bounds[0]<-bounds-1e-5).any() or (m.bounds[1]>bounds+1e-5).any() for key,m in meshes.items() if key in objects):reject('outside_existing_room');continue
                if not supported(meshes):reject('support_contact_not_preserved');continue
                low=scores(meshes,lowres)
                if any(low[key]+1e-12<current_low[key] for key in low):reject('coarse_source_mask_deterioration');continue
                fullscores=scores(meshes,w)
                if any(fullscores[key]+1e-12<current_full[key] for key in fullscores):reject('source_mask_deterioration');continue
                # Verify only input-authorized relations using candidate coordinates.
                if plan.get('relations'):
                    from .semantic_plan import validate_plan
                    proposal=copy.deepcopy(plan)
                    for o in proposal['objects']:
                        key=o['id'];o['position']=meshes[key].bounds.mean(0)[[0,2]].tolist()
                        if key in group:o['yaw']+=angle
                    try:validate_plan(proposal,check_overlap=False)
                    except ValueError:reject('original_prompt_relation_or_geometry');continue
                moves.append(dict(root=root,group=sorted(group),translation_xz=[dx,dz],yaw_degrees=angle,before_events=count(current),after_events=count(candidate),transform=motion.tolist()))
                transforms=trial;current_meshes=meshes;current=state.inspect(plan);current_low=low;current_full=fullscores;accepted=True;break
            if accepted:break
        state.set(transforms)
        if not accepted:break
    final=state.placed();invariant=True
    for key,mesh in placed.items():
        before=mesh.edges_unique_length.copy();faces=mesh.faces.copy();mesh.apply_transform(transforms[key]);invariant &= np.array_equal(faces,mesh.faces) and np.allclose(before,mesh.edges_unique_length,atol=1e-8,rtol=1e-8)
        obj=objects[key];obj['position']=mesh.bounds.mean(0)[[0,2]].tolist();obj['bottom_y']=float(mesh.bounds[1,1]);obj['realized_dimensions']=mesh.extents.tolist()
        for move in moves:
            if key in move['group']:obj['yaw']+=move['yaw_degrees']
    if not invariant:raise RuntimeError('Rigid interference correction changed mesh shape')
    report=dict(method='support-group rigid transforms; original source-mask IoU never decreases',invariant_scope='rigid_interference_stage_only',shape_and_size_preserved=True,semantic_gate=False,source_iou_before=baseline,source_iou_after=current_full,before_events=count(initial),after_events=count(current),moves=moves,rejected_candidates=rejected,remaining_pairs=[row for row in current if row['correction_candidate']],budget_exhausted=time.monotonic()>=deadline,unresolved_policy='record without forced resizing, reassignment or semantic rejection')
    path=folder/'interference';path.mkdir(exist_ok=True);(path/'rigid_correction.json').write_text(json.dumps(report,indent=2));return report


def refine(plan,placed,background,folder,*,budget_seconds=None,max_moves=6):
    from .joint_object_placement import refine_joint
    import os
    method=os.environ.get('WORLDGS_PLACEMENT_METHOD','joint_v1')
    if method not in ('joint_v1','research_v1'):raise ValueError('Unknown placement method: '+method)
    strategy=None
    if method=='research_v1':
        from .research_placement import ResearchPlacement
        strategy=ResearchPlacement(plan,dict(background,**placed))
    return refine_joint(plan,placed,background,folder,budget_seconds=budget_seconds,max_moves=max_moves,strategy=strategy)
