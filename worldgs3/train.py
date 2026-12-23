"""Train RGB alone on fixed means, covariance and opacity; no priors."""
import json,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image
from .common import save,digest,fingerprint
from .policy import rgb_objective,fixed_digest,POLICY
from .review import update

def train(out,steps=4000,resume=False,device='cuda'):
    if (Path(out)/'adaptive_sampling.json').exists():
        from .train_surface_v2 import train as train_surface
        return train_surface(out,steps,resume,device)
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
    manifest=dict(observation_sha256=evidence,dataset_sha256=digest(out/'dataset.json'),initial_sha256=digest(out/'initial_gaussians.npz'),policy=POLICY,steps=steps)
    signature=fingerprint(manifest);checkpoint=out/'checkpoint_rgb.npz';start=0;initial_colors=seed['colors'].copy()
    if checkpoint.exists():
        saved=json.loads((out/'training_request.json').read_text())
        if not resume or saved!=manifest:raise ValueError('Existing checkpoint requires identical --resume settings or a new output')
        state=np.load(checkpoint);initial_colors=state['colors'];start=int(state['step'])
    save(out/'training_request.json',manifest)
    def t(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    geom={k:t(fixed[k]) for k in ['means','scales','quats','opacities']}
    colors=torch.nn.Parameter(t(initial_colors));optimizer=torch.optim.Adam([colors],lr=.01)
    if checkpoint.exists():
        state=np.load(checkpoint)
        if 'exp_avg' in state:
            optimizer.state[colors].update(step=torch.tensor(float(state['optimizer_step'])),exp_avg=t(state['exp_avg']),exp_avg_sq=t(state['exp_avg_sq']))
    width,height=dataset['width'],dataset['height'];logs=[];observed=torch.zeros(len(colors),dtype=torch.bool,device=device)
    @lru_cache(maxsize=4)
    def target(i):
        f=frames[i];rgb=np.asarray(Image.open(out/f['file_path']).convert('RGB'),dtype=np.float32)/255
        valid=np.load(out/f['mask_file']).astype(bool)&np.isfinite(rgb).all(-1)
        if rgb.shape!=(height,width,3) or valid.shape!=(height,width):raise ValueError('Teacher/camera resolution mismatch')
        return rgb,valid
    def render(f):
        return rasterization(**geom,colors=colors,viewmats=torch.linalg.inv(t(f['transform_matrix']))[None],Ks=t(f['K'])[None],width=width,height=height,packed=False,render_mode='RGB')
    def checkpoint_save(step):
        state=optimizer.state.get(colors,{})
        values=dict(colors=colors.detach().cpu().numpy(),step=np.array(step))
        if state:values.update(exp_avg=state['exp_avg'].cpu().numpy(),exp_avg_sq=state['exp_avg_sq'].cpu().numpy(),optimizer_step=np.array(float(state['step'])))
        temp=checkpoint.with_name('checkpoint_rgb.tmp.npz');np.savez_compressed(temp,**values);temp.replace(checkpoint)
    start_time=time.monotonic()
    for step in range(start,steps):
        # Equal full coverage per epoch; independent permutation every epoch.
        epoch=step//len(frames);order=np.random.default_rng(dataset['seed']+epoch).permutation(len(frames));i=int(order[step%len(frames)])
        rgb,valid=target(i);target_rgb=t(rgb);valid_t=torch.as_tensor(valid,device=device)
        result,alpha,info=render(frames[i]);loss=rgb_objective(result[0],target_rgb,valid_t)
        if not torch.isfinite(loss):raise RuntimeError('Non-finite RGB loss')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        observed|=colors.grad.detach().abs().sum(-1)>0
        optimizer.step()
        with torch.no_grad():colors.clamp_(0,1)
        if step%100==0 or step==steps-1:
            row=dict(step=step+1,camera=frames[i]['id'],rgb_mse=float(loss.detach()),elapsed_seconds=time.monotonic()-start_time)
            logs.append(row);print(json.dumps(row),flush=True);save(out/'status.json',dict(stage='rgb_training',step=step+1,steps=steps,camera=frames[i]['id'],mse=row['rgb_mse']))
        if (step+1)%500==0 or step==steps-1:checkpoint_save(step+1)
    colors_np=colors.detach().cpu().numpy()
    # All geometry fields are buffers, never optimizer parameters.
    final_fixed=dict(fixed)
    for key in geom:final_fixed[key]=geom[key].cpu().numpy()
    unchanged=fixed_digest(final_fixed)==geometry_hash
    if not unchanged:raise RuntimeError('Fixed Gaussian geometry changed')
    from worldgs.gaussian_geometry import normal_quaternions
    def logit(x):return np.log(x/(1-x))
    values=np.concatenate([fixed['means'],np.zeros_like(fixed['means']),(colors_np-.5)/.28209479177387814,
       logit(fixed['opacities'])[:,None],np.log(fixed['scales']),fixed['quats']],axis=1)
    write_gaussian_ply(out/'scene.ply',values)
    from .unity_export import export as export_unity
    export_unity(out)
    np.savez_compressed(out/'gaussians.npz',**fixed,colors=colors_np)
    evaluations=[];by_component=[]
    for i,f in enumerate(frames):
        with torch.no_grad():result,alpha,_=render(f)
        rgb,valid=target(i);prediction=result[0].cpu().numpy();mask=valid
        name='renders/'+f['id']+'.png';dest=out/name;dest.parent.mkdir(exist_ok=True)
        Image.fromarray(np.uint8(np.clip(prediction,0,1)*255)).save(dest);f['render']=name
        evaluations.append(dict(camera=f['id'],mse=float(((prediction[mask]-rgb[mask])**2).mean()),valid_fraction=float(mask.mean()),mean_alpha=float(alpha[0,...,0].cpu().numpy()[mask].mean())))
        if i==0:Image.open(dest).save(out/'front_render.png')
    # Do not rewrite dataset.json: its hash is part of resumable training provenance.
    save(out/'render_index.json',dict(frames=frames));seen=observed.cpu().numpy()
    for group in np.unique(fixed['component_ids']):
        ids=fixed['component_ids']==group;sig=fixed['scales'][ids,0]
        by_component.append(dict(id=int(group),points=int(ids.sum()),nonzero_rgb_gradient_this_invocation=int(seen[ids].sum()),median_tangent_sigma=float(np.median(sig))))
    metrics=dict(complete=True,method='fixed_geometry_rgb_only',policy=POLICY,steps=steps,resumed_from=start,geometry_sha256=geometry_hash,
       all_fixed_fields_unchanged=unchanged,gaussians=len(colors_np),teachers=len(frames),training_seconds_this_invocation=time.monotonic()-start_time,
       history=logs,components=by_component,frames=evaluations,mean_view_mse=float(np.mean([x['mse'] for x in evaluations])),
       limitations=['Training-view errors, not unknown-view or real-world accuracy','Generated teachers are not guaranteed geometrically consistent','Unseen Gaussians cannot learn appearance without observations','SH0 baked RGB; not relightable PBR materials'])
    save(out/'training.json',metrics);save(out/'status.json',dict(stage='complete',ply='scene_unity.ply',teachers=len(frames)))
    update(out)
    return metrics
