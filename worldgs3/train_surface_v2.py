"""Mesh centers stay fixed; learn bounded tangent covariance, opacity and RGB."""
import json,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image
from .common import save,digest,fingerprint
from .policy import rgb_objective,fixed_digest,POLICY
from .review import update

def train(out,steps=4000,resume=False,device='cuda'):
    import torch
    from gsplat import rasterization
    from worldgs.ply import write_gaussian_ply
    from worldgs.runtime import validate_torch_location
    validate_torch_location(torch.__file__)
    out=Path(out);dataset=json.loads((out/'dataset.json').read_text());frames=dataset['frames']
    if not frames or steps<1:raise ValueError('Need frames and positive training steps')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
    seed=np.load(out/'initial_gaussians.npz');fixed={k:seed[k].copy() for k in seed.files if k!='colors'}
    geometry_hash=fixed_digest(fixed);evidence={f[key]:digest(out/f[key]) for f in frames for key in ['file_path','mask_file']}
    for f in frames:
        if f.get('sha256') and digest(out/f['file_path'])!=f['sha256']:raise ValueError('Teacher image changed: '+f['id'])
    surface_policy=dict(POLICY,geometry_fixed=False,mesh_centers_fixed=True,tangent_covariance_bounded=True,opacity_optimized=True,method_version=2)
    manifest=dict(observation_sha256=evidence,dataset_sha256=digest(out/'dataset.json'),initial_sha256=digest(out/'initial_gaussians.npz'),policy=surface_policy,steps=steps)
    signature=fingerprint(manifest);checkpoint=out/'checkpoint_rgb.npz';start=0;initial_colors=seed['colors'].copy()
    if checkpoint.exists():
        saved=json.loads((out/'training_request.json').read_text())
        if not resume or saved!=manifest:raise ValueError('Existing checkpoint requires identical --resume settings or a new output')
        state=np.load(checkpoint);initial_colors=state['colors'];start=int(state['step'])
    save(out/'training_request.json',manifest)
    def t(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    geom={k:t(fixed[k]) for k in ['means','scales','quats','opacities']}
    colors=torch.nn.Parameter(t(initial_colors))
    log_tangent=torch.nn.Parameter(torch.zeros((len(colors),2),device=device))
    opacity_logit=torch.nn.Parameter(torch.logit(geom['opacities'].clamp(.02,.995)))
    optimizer=torch.optim.Adam([dict(params=[colors],lr=.01),dict(params=[log_tangent],lr=.001),dict(params=[opacity_logit],lr=.001)])
    if checkpoint.exists():
        state=np.load(checkpoint)
        if 'log_tangent' not in state:raise ValueError('Surface-training checkpoint version mismatch')
        with torch.no_grad():log_tangent.copy_(t(state['log_tangent']));opacity_logit.copy_(t(state['opacity_logit']))
        for j,param in enumerate([colors,log_tangent,opacity_logit]):
            if 'exp_avg_'+str(j) in state:optimizer.state[param].update(step=torch.tensor(float(state['optimizer_step'])),exp_avg=t(state['exp_avg_'+str(j)]),exp_avg_sq=t(state['exp_avg_sq_'+str(j)]))
    width,height=dataset['width'],dataset['height'];logs=[];observed=torch.zeros(len(colors),dtype=torch.bool,device=device)
    mesh_owners=np.load(out/'mesh_geometry.npz')['owners']
    from scipy.ndimage import binary_dilation
    @lru_cache(maxsize=4)
    def target(i):
        f=frames[i];rgb=np.asarray(Image.open(out/f['file_path']).convert('RGB'),dtype=np.float32)/255
        valid=np.load(out/f['mask_file']).astype(bool)&np.isfinite(rgb).all(-1)
        if rgb.shape!=(height,width,3) or valid.shape!=(height,width):raise ValueError('Teacher/camera resolution mismatch')
        face=np.load(out/f['face_file']);owners=np.full(valid.shape,-1,np.int32);owners[valid]=mesh_owners[face[valid]]
        edge=np.zeros(valid.shape,bool);edge[1:]|=owners[1:]!=owners[:-1];edge[:,1:]|=owners[:,1:]!=owners[:,:-1];edge=binary_dilation(edge,iterations=2)&valid
        depth=np.load(out/f['depth_file']) if f.get('depth_file') else None
        if depth is None:raise ValueError('Surface-constrained training requires mesh-depth evidence')
        return rgb,valid,owners,edge,depth
    def parameters():
        scales=torch.cat([geom['scales'][:,:2]*torch.exp(log_tangent),geom['scales'][:,2:]],dim=1)
        return dict(geom,scales=scales,opacities=torch.sigmoid(opacity_logit))
    def render(f,mask_colors=None):
        return rasterization(**parameters(),colors=colors if mask_colors is None else mask_colors,viewmats=torch.linalg.inv(t(f['transform_matrix']))[None],Ks=t(f['K'])[None],width=width,height=height,packed=False,render_mode='RGB+ED' if mask_colors is None else 'RGB')
    def checkpoint_save(step):
        state=optimizer.state.get(colors,{})
        values=dict(colors=colors.detach().cpu().numpy(),step=np.array(step),log_tangent=log_tangent.detach().cpu().numpy(),opacity_logit=opacity_logit.detach().cpu().numpy())
        if state:
            values['optimizer_step']=np.array(float(state['step']))
            for j,param in enumerate([colors,log_tangent,opacity_logit]):
                s=optimizer.state[param];values['exp_avg_'+str(j)]=s['exp_avg'].cpu().numpy();values['exp_avg_sq_'+str(j)]=s['exp_avg_sq'].cpu().numpy()
        temp=checkpoint.with_name('checkpoint_rgb.tmp.npz');np.savez_compressed(temp,**values);temp.replace(checkpoint)
    start_time=time.monotonic()
    for step in range(start,steps):
        # Equal full coverage per epoch; independent permutation every epoch.
        epoch=step//len(frames);order=np.random.default_rng(dataset['seed']+epoch).permutation(len(frames));i=int(order[step%len(frames)])
        rgb,valid,owners,edge,depth=target(i);target_rgb=t(rgb);valid_t=torch.as_tensor(valid,device=device)
        result,alpha,info=render(frames[i]);prediction=result[0,...,:3]
        error=(prediction-target_rgb).square().mean(-1);edge_t=torch.as_tensor(edge,device=device);weight=1.+2.*edge_t.float()
        photo=(error[valid_t]*weight[valid_t]).sum()/weight[valid_t].sum()
        coverage=(1-alpha[0,...,0][valid_t]).square().mean()
        scale_depth=max(float(np.median(depth[valid])),.1)
        depth_loss=torch.nn.functional.smooth_l1_loss(result[0,...,3][valid_t]/scale_depth,t(depth)[valid_t]/scale_depth)
        ids=np.unique(owners[valid]);component=int(ids[step%len(ids)])
        target_mask=owners==component;band=binary_dilation(target_mask,iterations=3)&valid
        mask_colors=(torch.as_tensor(fixed['component_ids'],device=device)==component).float()[:,None].expand(-1,3).contiguous()
        mask_render,_,_=render(frames[i],mask_colors);mask_t=t(target_mask)
        selected=torch.as_tensor(band,device=device)
        ownership=(mask_render[0,...,0][selected]-mask_t[selected]).square().mean()
        loss=photo+.05*coverage+.02*depth_loss+.03*ownership+.0001*log_tangent.square().mean()
        if not torch.isfinite(loss):raise RuntimeError('Non-finite RGB loss')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        observed|=colors.grad.detach().abs().sum(-1)>0
        optimizer.step()
        with torch.no_grad():
            colors.clamp_(0,1);log_tangent.clamp_(float(np.log(.5)),float(np.log(1.25)));opacity_logit.clamp_(float(np.log(.1/.9)),float(np.log(.995/.005)))
        if step%100==0 or step==steps-1:
            row=dict(step=step+1,camera=frames[i]['id'],rgb_mse=float(error[valid_t].mean().detach()),objective=float(loss.detach()),coverage=float(coverage.detach()),depth_loss=float(depth_loss.detach()),ownership_loss=float(ownership.detach()),elapsed_seconds=time.monotonic()-start_time)
            logs.append(row);print(json.dumps(row),flush=True);save(out/'status.json',dict(stage='rgb_training',step=step+1,steps=steps,camera=frames[i]['id'],mse=row['rgb_mse']))
        if (step+1)%500==0 or step==steps-1:checkpoint_save(step+1)
    colors_np=colors.detach().cpu().numpy()
    # All geometry fields are buffers, never optimizer parameters.
    final_fixed=dict(fixed)
    for key,value in parameters().items():final_fixed[key]=value.detach().cpu().numpy()
    anchor_keys=[k for k in fixed if k not in ['scales','opacities']]
    unchanged=all(np.array_equal(final_fixed[k],fixed[k]) for k in anchor_keys)
    if not unchanged:raise RuntimeError('Mesh-anchored Gaussian centers or orientations changed')
    from worldgs.gaussian_geometry import normal_quaternions
    def logit(x):return np.log(x/(1-x))
    values=np.concatenate([final_fixed['means'],np.zeros_like(fixed['means']),(colors_np-.5)/.28209479177387814,
       logit(final_fixed['opacities'])[:,None],np.log(final_fixed['scales']),final_fixed['quats']],axis=1)
    write_gaussian_ply(out/'scene.ply',values)
    from .unity_export import export as export_unity
    export_unity(out)
    np.savez_compressed(out/'gaussians.npz',**final_fixed,colors=colors_np)
    evaluations=[];by_component=[]
    for i,f in enumerate(frames):
        with torch.no_grad():result,alpha,_=render(f)
        rgb,valid,owners,edge,depth=target(i);prediction=result[0,...,:3].cpu().numpy();mask=valid
        name='renders/'+f['id']+'.png';dest=out/name;dest.parent.mkdir(exist_ok=True)
        Image.fromarray(np.uint8(np.clip(prediction,0,1)*255)).save(dest);f['render']=name
        evaluations.append(dict(camera=f['id'],mse=float(((prediction[mask]-rgb[mask])**2).mean()),valid_fraction=float(mask.mean()),mean_alpha=float(alpha[0,...,0].cpu().numpy()[mask].mean())))
        if i==0:Image.open(dest).save(out/'front_render.png')
    # Do not rewrite dataset.json: its hash is part of resumable training provenance.
    save(out/'render_index.json',dict(frames=frames));seen=observed.cpu().numpy()
    for group in np.unique(fixed['component_ids']):
        ids=fixed['component_ids']==group;sig=final_fixed['scales'][ids,0]
        by_component.append(dict(id=int(group),points=int(ids.sum()),nonzero_rgb_gradient_this_invocation=int(seen[ids].sum()),median_tangent_sigma=float(np.median(sig))))
    metrics=dict(complete=True,method='mesh_anchored_covariance_rgb_v2',policy=surface_policy,steps=steps,resumed_from=start,geometry_sha256=geometry_hash,
       all_fixed_fields_unchanged=False,mesh_anchors_unchanged=unchanged,covariance_ratio_range=[float(np.exp(log_tangent.detach().cpu().numpy()).min()),float(np.exp(log_tangent.detach().cpu().numpy()).max())],gaussians=len(colors_np),teachers=len(frames),training_seconds_this_invocation=time.monotonic()-start_time,
       history=logs,components=by_component,frames=evaluations,mean_view_mse=float(np.mean([x['mse'] for x in evaluations])),
       limitations=['Mesh centers and orientations fixed; tangent scales and opacity bounded and optimized','Training-view errors are not ground-truth geometry accuracy','SH0 baked RGB; not relightable PBR materials'])
    save(out/'training.json',metrics);save(out/'status.json',dict(stage='complete',ply='scene_unity.ply',teachers=len(frames)))
    update(out)
    return metrics
