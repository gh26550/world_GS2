"""Sparse shared-scene fitting and group-local orientation proposals.

The residual, loss, bounds and target image stay authoritative. Time budgets
checkpoint and stop; they never certify geometry or remove observations.
"""
import hashlib,json,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


class AlignmentBudgetExceeded(RuntimeError):
    pass


def sparsity(plan,observed,joint,room_start,depths,geometric_count,shape_observable=None):
    n=room_start+5 if joint else room_start
    global_cols=list(range(4))+(list(range(room_start,room_start+5)) if joint else [])
    object_cols={o['id']:list(range(4+4*j,8+4*j)) for j,(_,o) in enumerate(observed)}
    objects={o['id']:o for o in plan['objects']}
    rows=[]
    def add(count,columns):rows.extend([set(columns) for _ in range(count)])
    add(1,[0]);add(1,[1]+([room_start+1] if joint else []));add(1,[3])
    for j,(_,obj) in enumerate(observed):
        dependencies=set(object_cols[obj['id']]);parent=obj.get('placement_spec',{}).get('parent');seen={obj['id']}
        while parent in objects and parent not in seen:
            seen.add(parent);dependencies.update(object_cols.get(parent,[]));parent=objects[parent].get('placement_spec',{}).get('parent')
        add(7,dependencies|set(global_cols));add(1,[6+4*j]);add(1,[7+4*j])
        if depths[j] is not None:add(1,dependencies|set(global_cols))
    if joint:
        add(geometric_count,global_cols);add(3,range(room_start,room_start+3))
        scale_cols=[6+4*j for j,(_,o) in enumerate(observed) if not o.get('size_locked') and (shape_observable is None or shape_observable[j])]
        add(len(scale_cols),scale_cols);add(3,global_cols)
    for relation in plan.get('relations',[]):
        if relation['relation']=='next_to':
            add(1,set(global_cols)|set(object_cols.get(relation['subject'],[]))|set(object_cols.get(relation['object'],[])))
    pattern=lil_matrix((len(rows),n),dtype=int)
    for row,columns in enumerate(rows):
        if columns:pattern[row,list(columns)]=1
    return pattern.tocsr()


def robust_cost(residual):
    # scipy soft_l1 with f_scale=0.3, unchanged from the original optimizer.
    return float(.3**2*np.sum(np.sqrt(1+(np.asarray(residual)/.3)**2)-1))


def solve(residual,initial,lower,upper,pattern,observed,plan,points,camera,
          targets,size,folder,max_nfev,fingerprint):
    from .front_alignment import box_iou,projection
    from .rigid_interference import descendants
    folder=Path(folder);start=time.monotonic();limit=float(os.environ.get('WORLDGS_FRONT_FIT_SECONDS','900'))
    path=folder/'alignment_solver_checkpoint.json';progress=folder/'alignment_solver_progress.json'
    signature=hashlib.sha256(fingerprint.encode()).hexdigest()
    state=dict(version=1,signature=signature,stage='initial',x=np.asarray(initial).tolist(),next_trial=0,trials=[],evaluations=0,global_solves=0,local_solves=0)
    resumed=False
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('signature')==signature and old.get('version')==1:
            state=old;resumed=True
    initial=np.asarray(initial,float);lower=np.asarray(lower,float);upper=np.asarray(upper,float)
    x=np.asarray(state['x'],float);last_log=0.;active='initial';latest_cost=robust_cost(residual(x));best_x=x.copy();best_cost=latest_cost
    if pattern.shape!=(len(residual(x)),len(x)):raise ValueError('Alignment Jacobian pattern shape differs from residual')
    def save(force=False):
        nonlocal last_log
        now=time.monotonic()
        if not force and now-last_log<5:return
        state['x']=best_x.tolist();state['best_cost']=best_cost
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(state));temp.replace(path)
        details=dict(stage=state['stage'],active=active,seconds_this_invocation=now-start,
                     evaluations=state['evaluations'],global_solves=state['global_solves'],local_solves=state['local_solves'],
                     next_trial=state['next_trial'],total_trial_slots=6*len(observed),best_cost=best_cost,resumed=resumed,
                     time_budget_seconds=limit,object_count=len(plan['objects']),variable_count=len(initial))
        progress.write_text(json.dumps(details,indent=2))
        print('[front-fit] '+json.dumps(details),flush=True);last_log=now
    def optimize(base,indices=None,label='joint',reference=None):
        nonlocal best_x,best_cost,active
        active=label;base=np.asarray(base,float).copy();best_x=base.copy();best_cost=robust_cost(residual(base))
        if reference is not None:
            reference_cost=robust_cost(residual(reference))
            if reference_cost<best_cost:best_x=np.asarray(reference).copy();best_cost=reference_cost
        columns=np.arange(len(base)) if indices is None else np.asarray(indices,int)
        row_mask=np.ones(pattern.shape[0],bool) if indices is None else np.asarray(pattern[:,columns].getnnz(axis=1)).ravel()>0
        local_pattern=pattern[row_mask][:,columns]
        def fun(values):
            nonlocal best_x,best_cost
            full=base.copy();full[columns]=values
            out=residual(full);state['evaluations']+=1;cost=robust_cost(out)
            if cost<best_cost:best_x=full.copy();best_cost=cost
            save()
            if limit>0 and time.monotonic()-start>=limit:
                save(True);raise AlignmentBudgetExceeded('Alignment time budget reached; best state saved in '+str(path)+'. Resume the identical generation; quality was not marked passed.')
            return out[row_mask]
        # Dense trust-region solves are both cheap and more stable on small
        # coupled systems. Sparse finite differences pay off on larger scenes.
        method={} if len(columns)<=64 else dict(jac_sparsity=local_pattern)
        result=least_squares(fun,base[columns],bounds=(lower[columns],upper[columns]),
                            loss='soft_l1',f_scale=.3,max_nfev=max_nfev,**method)
        full=base.copy();full[columns]=result.x;cost=robust_cost(residual(full))
        if cost<best_cost:best_x=full;best_cost=cost
        save(True)
        return best_x.copy(),best_cost
    if state['stage']=='initial':
        state['global_solves']+=1;x,_=optimize(x,label='initial_joint')
        state.update(stage='yaw',x=x.tolist());best_x=x.copy();save(True)
    else:x=np.asarray(state['x'],float)
    angles=(-np.pi+.01,-np.pi/2,-np.pi/4,np.pi/4,np.pi/2,np.pi-.01)
    objects={o['id']:o for o in plan['objects']};index={o['id']:j for j,(_,o) in enumerate(observed)}
    if state['stage']=='yaw':
        trial=state['next_trial']
        while trial<6*len(observed):
            j,a=divmod(trial,6);_,obj=observed[j]
            if upper[7+4*j]-lower[7+4*j]<2e-6:
                trial=(j+1)*6;state['next_trial']=trial;best_x=x.copy();save(True);continue
            K,pose=camera(x)
            current=projection(points(j,x),K,pose,size)[0]
            if a==0 and box_iou(current,targets[j])>=.75:
                trial=(j+1)*6;state['next_trial']=trial;best_x=x.copy();save(True);continue
            group=descendants(objects,obj['id']);columns=sorted({c for key in group if key in index for c in range(4+4*index[key],8+4*index[key])})
            candidate=x.copy();candidate[7+4*j]=np.clip(angles[a],lower[7+4*j]+1e-6,upper[7+4*j]-1e-6)
            state['local_solves']+=1
            # Cache the accepted state separately: an interrupted rejected trial
            # must not overwrite a better scene from a prior orientation.
            accepted=x.copy();accepted_cost=robust_cost(residual(accepted))
            try:proposed,cost=optimize(candidate,columns,label='group_yaw:'+obj['id']+':'+str(a+1),reference=accepted)
            except BaseException:
                if robust_cost(residual(accepted))<best_cost:best_x=accepted;best_cost=accepted_cost
                save(True);raise
            state['trials'].append(dict(id=obj['id'],initial_yaw_degrees=float(np.rad2deg(angles[a])),cost=cost,group=sorted(group),free_variables=len(columns),scope='group_local_camera_room_fixed'))
            if cost<accepted_cost:x=proposed
            best_x=x.copy();best_cost=robust_cost(residual(x));trial+=1;state['next_trial']=trial;save(True)
        state.update(stage='final',x=x.tolist());best_x=x.copy();save(True)
    if state['stage']=='final':
        state['global_solves']+=1;x,_=optimize(x,label='final_joint')
        state.update(stage='complete',x=x.tolist());best_x=x.copy();save(True)
    x=np.asarray(state['x'],float)
    diagnostics=dict(policy='sparse_joint_group_yaw_v1',residual_unchanged=True,loss='soft_l1',f_scale=.3,
                     global_solves=state['global_solves'],local_solves=state['local_solves'],evaluations=state['evaluations'],
                     seconds_this_invocation=time.monotonic()-start,resumed=resumed,jacobian_nnz=pattern.nnz,
                     variables=len(x),residuals=pattern.shape[0],time_budget_seconds=limit,
                     completed=True,checkpoint=str(path),quality_gate_relaxed=False)
    diagnostics['joint_jacobian_mode']='dense_small_system' if len(x)<=64 else 'sparse_large_system'
    (folder/'alignment_solver_metrics.json').write_text(json.dumps(diagnostics,indent=2))
    return SimpleNamespace(x=x,cost=robust_cost(residual(x))),state['trials'],diagnostics
