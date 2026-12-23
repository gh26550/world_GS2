"""Bake appearance proposals once; render all 200 teachers from one immutable scene."""
import argparse,os,json,hashlib,shutil,time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--proposals',default='runs/hotel_target_camera_001');p.add_argument('--output',default='runs/hotel_shared_surface_001');p.add_argument('--steps',type=int,default=4000);p.add_argument('--teachers',type=int,default=200);p.add_argument('--resume',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--appearance-policy',choices=['coherent_reference','independent_bake'],default='coherent_reference');a=p.parse_args()
 os.environ.update(TORCH_CUDA_ARCH_LIST='12.0',CUDA_HOME='/usr/local/cuda',NUM_CHANNELS='3,4',MAX_JOBS='2')
 from worldgs.local_room import load_proxy
 from worldgs.mesh_scene import MeshRenderer
 from worldgs3.shared_surface import SharedSurface
 from worldgs3.common import save,digest
 from worldgs3.review import update
 source=ROOT/a.proposals;out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
 data=json.loads((source/'dataset.json').read_text());frames=data['frames'][:a.teachers]
 if len(frames)<a.teachers and a.appearance_policy=='coherent_reference':
  candidates=json.loads((source/'cameras.json').read_text());seen={f['id'] for f in frames}
  frames += [f for f in candidates if f['id'] not in seen][:a.teachers-len(frames)]
 if len(frames)!=a.teachers:raise ValueError('Need the requested number of cameras')
 request=dict(policy='immutable_shared_surface_v1',appearance_policy=a.appearance_policy,appearance_version='coherent_reference_v4_observed_detail' if a.appearance_policy=='coherent_reference' else 'independent_bake_v1',source=str(source),dataset_sha256=digest(source/'dataset.json'),mesh_sha256=digest(source/'mesh_geometry.npz'),proposal_images={f['id']:digest(source/f['file_path']) for f in frames} if a.appearance_policy=='independent_bake' else dict(initial_reference=digest(source/'source_front.png')),cameras=__import__('hashlib').sha256(json.dumps(frames,sort_keys=True).encode()).hexdigest(),teachers=a.teachers,steps=a.steps)
 marker=out/'request.json'
 if marker.exists():
  if not a.resume or json.loads(marker.read_text())!=request:raise ValueError('Use new output or identical --resume request')
 elif any(out.iterdir()):raise ValueError('Use an empty output')
 save(marker,request)
 for name in ['scene_mesh.glb','mesh_geometry.npz','layout.json','source_front.png','initial_gaussians.npz']:
  if not (out/name).exists():shutil.copy2(source/name,out/name)
 for name in ['meshes','planning']:
  if not (out/name).exists():shutil.copytree(source/name,out/name)
 mesh,layout,owners=load_proxy(source);renderer=MeshRenderer(mesh,layout['components'],owners);surface=SharedSurface(mesh,spacing=.015);start=time.monotonic()
 if a.appearance_policy=='coherent_reference':
  from worldgs3.coherent_reference import complete
  complete(surface,source,out,layout,owners,renderer,frames[0])
 else:
  for i,f in enumerate(frames):
   hit=renderer.render(np.asarray(f['K']),np.asarray(f['transform_matrix']),data['width']);surface.observe(hit,np.asarray(Image.open(source/f['file_path']).convert('RGB')),f['K'],f['transform_matrix'],anchor=i==0)
   save(out/'status.json',dict(stage='shared_appearance_baking',proposal=i+1,total=len(frames)))
   if i%10==0:print(f'Baking {i+1}/{len(frames)}',flush=True)
 scene_hash=surface.freeze();surface.save(out/'shared_surface.npz');save(out/'shared_scene.json',dict(policy=request['policy'],shared_scene_sha256=scene_hash,surface_file_sha256=digest(out/'shared_surface.npz'),mesh_sha256=request['mesh_sha256'],observed_texels=int(np.count_nonzero(surface.score)) if a.appearance_policy=='independent_bake' else None,appearance_completion='appearance_completion.json' if a.appearance_policy=='coherent_reference' else None,total_texels=len(surface.rgb),appearance=a.appearance_policy+'; one immutable baked radiance field',lighting='fixed baked appearance',limitations=['Shared inferred space, not ground-truth geometry','Unobserved texels use source-mesh appearance','Proposal misregistration can remain baked into the appearance']))
 if a.appearance_policy=='coherent_reference':
  seed=np.load(out/'initial_gaussians.npz');initial={k:seed[k].copy() for k in seed.files}
  from worldgs3.adaptive_surface_v2 import sample as adaptive_sample
  settings=json.loads((source/'request.json').read_text())
  adaptive,colors,report=adaptive_sample(mesh,owners,surface,spacing=settings.get('spacing',.015),max_points=settings.get('max_points',400000),seed=data['seed'],sigma_factor=settings.get('sigma_factor',.65),opacity=settings.get('opacity',.95),renderer=renderer,frames=frames)
  initial=dict(adaptive,colors=colors)
  save(out/'adaptive_sampling.json',report)
  np.savez_compressed(out/'initial_gaussians.npz',**initial)
  save(out/'color_initialization.json',dict(source='shared_surface_at_gaussian_means',shared_scene_sha256=scene_hash,geometry_fields_modified=True,mesh_anchors_on_surface=True))
 teachers=[]
 for i,f in enumerate(frames):
  hit=renderer.render(np.asarray(f['K']),np.asarray(f['transform_matrix']),data['width']);rgb=surface.render(hit);valid=(hit['faces']>=0)&np.isfinite(hit['depth'])&(hit['depth']>0)
  directory=out/'teachers'/f['id'];directory.mkdir(parents=True,exist_ok=True)
  Image.fromarray(rgb).save(directory/'rgb.png');Image.fromarray(hit['rgb']).save(directory/'guide.png');Image.fromarray(valid.astype(np.uint8)*255).save(directory/'valid.png');np.save(directory/'valid.npy',valid);np.save(directory/'faces.npy',hit['faces']);np.save(directory/'depth.npy',hit['depth'])
  record=dict(f,depth_file=str((directory/'depth.npy').relative_to(out)),file_path=str((directory/'rgb.png').relative_to(out)),guide=str((directory/'guide.png').relative_to(out)),mask_file=str((directory/'valid.npy').relative_to(out)),face_file=str((directory/'faces.npy').relative_to(out)),mask_preview=str((directory/'valid.png').relative_to(out)),sha256=digest(directory/'rgb.png'),reference_source='immutable_shared_surface_render',shared_scene_sha256=scene_hash,rgb_weight=1.,pixel_confidence=1.)
  record.pop('render',None);teachers.append(record);save(out/'dataset.json',dict(width=data['width'],height=data['height'],seed=data['seed'],frames=teachers,policy=request['policy']))
  save(out/'status.json',dict(stage='shared_teacher_render',teachers=i+1,target=len(frames)))
  if i%10==0:update(out);print(f'Rendered {i+1}/{len(frames)}',flush=True)
 assert surface.digest()==scene_hash
 assert len({f['shared_scene_sha256'] for f in teachers})==1
 save(out/'observation_integrity.json',dict(policy=request['policy'],teachers=len(teachers),all_from_one_immutable_scene=True,shared_scene_sha256=scene_hash,initial_teacher_also_shared_render=True,raw_initial_image_used_as_appearance_evidence_only=True,not_a_photorealism_or_geometry_accuracy_certificate=True))
 save(out/'collection.json',dict(teachers=len(teachers),seconds_this_invocation=time.monotonic()-start,stop='shared_scene_render_complete'));update(out)
 from worldgs3.observation_integrity import require_shared_observations
 require_shared_observations(out)
 if a.prepare_only:
  save(out/'status.json',dict(stage='shared_observations_ready',teachers=len(teachers)));return
 from worldgs3.train import train
 train(out,a.steps,a.resume)
 save(out/'shared_training_verification.json',dict(complete=True,teachers=len(teachers),observation_integrity='same frozen scene and appearance for all cameras',unity_ply=str(out/'scene_unity.ply'),unity_runtime_tested=False))
if __name__=='__main__':main()
