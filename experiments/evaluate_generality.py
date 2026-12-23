"""Frozen three-room evaluation. No per-case code or parameter tuning."""
import argparse,hashlib,html,json,os,shutil,subprocess,sys,time,threading,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
CASES=[
 dict(id='office',prompt='Create one photorealistic Scandinavian home office with one writing desk, one ergonomic office chair, one low bookcase containing books, one floor lamp, one potted plant, and one large window. Light gray carpet flooring, white painted walls, pale wood furniture and soft daylight. A wide-angle doorway photograph showing most of the room except behind the camera.',requirements={'writing desk':1,'office chair':1,'bookcase':1,'floor lamp':1,'potted plant':1,'window':1},materials=['light gray carpet','white painted walls','pale wood']),
 dict(id='dining',prompt='Create one photorealistic contemporary dining room with one rectangular dining table, exactly four separate dining chairs around it, one low sideboard, one pendant light above the table, and one large window. Light ceramic tile flooring, muted teal painted walls and dark wood furniture. A wide-angle doorway photograph showing most of the room except behind the camera.',requirements={'dining table':1,'dining chair':4,'sideboard':1,'pendant light':1,'window':1},materials=['light ceramic tile','muted teal walls','dark wood']),
 dict(id='japanese',prompt='Create one photorealistic Japanese-style sitting room with tatami mat flooring, one low rectangular wooden table, exactly two separate zabuton floor cushions, one low wooden cabinet, and one shoji window with a wooden lattice. Warm cream walls, restrained natural materials and diffuse daylight. No bed and no sofa. A wide-angle doorway photograph showing most of the room except behind the camera.',requirements={'low table':1,'floor cushion':2,'low cabinet':1,'shoji window':1},materials=['tatami','cream walls','natural wood'])]

def save(path,value):
 path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False));temporary.replace(path)

def hashes(root):
 files=list(root.glob('*.py'))+list(root.glob('*.json'))
 for folder in ['worldgs','worldgs3','tools','experiments']:
  for suffix in ['*.py','*.html','*.css','*.js']:files+=list((root/folder).rglob(suffix))
 return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

def progress(out):
 for folder in [out,Path(str(out)+'_proposals_scaffold'),Path(str(out)+'_proposals')]:
  path=folder/'status.json'
  if path.exists():
   try:return dict(source=str(path),**json.loads(path.read_text()))
   except Exception:pass
 return dict(stage='starting')

def page(bundle,state):
 rows=[]
 for row in state['cases']:
  target=Path(row['output']);url='results/'+target.name
  image=f'<a href="{url}/appearance_comparison.png"><img src="{url}/front_render.png"></a>' if (target/'front_render.png').exists() else ''
  rows.append('<tr><td>'+html.escape(row['id'])+'</td><td>'+html.escape(row['state'])+'</td><td>'+html.escape(str(row.get('progress',{}).get('stage','')))+'</td><td>'+image+'</td><td><a href="'+url+'/camera_review.html">カメラ別結果</a><br><a href="logs/'+row['id']+'.log">実行ログ</a></td></tr>')
 text='<!doctype html><html lang="ja"><meta charset="utf-8"><meta http-equiv="refresh" content="20"><title>汎用性評価</title><style>body{font:16px sans-serif;max-width:1300px;margin:30px auto;padding:0 20px;line-height:1.7}table{width:100%;border-collapse:collapse}td,th{border:1px solid #ccc;padding:10px}img{width:300px;max-width:100%}</style><h1>固定条件での３ケース評価</h1><p>新しいプロンプト３件、各１シード。成功例の選別・途中の個別修正は行わない。完了は画質の合格を意味しない。各１回の予備評価であり、汎用性の確証ではない。</p><table><tr><th>ケース</th><th>状態</th><th>工程</th><th>GS正面</th><th>資料</th></tr>'+''.join(rows)+'</table><p><a href="protocol.json">固定したプロンプトと設定</a> / <a href="results.json">集計</a></p><p>要件の保持・配置・未知面・継ぎ目・写真らしさの人手評価は別に記入する。PSNRは共有生成空間への再現誤差であり、正しい空間や写真らしさを示す値ではない。CLIP-IQA/Aestheticはこの予備評価では未計算。</p></html>'
 if state.get('recovery'):text=text.replace('<h1>固定条件での３ケース評価</h1>','<h1>固定条件での３ケース評価</h1><p>今回生成済みの画像・マスク・個別メッシュを引き継いだ再開を含みます。配置・教師・GSは修正版で再計算。過去の途中試行は別フォルダに保持。</p>')
 (bundle/'review.html').write_text(text)

def recover_inputs(previous,bundle,cases,settings):
 """Copy current-task intermediate inputs, never prior final meshes/teachers."""
 previous=Path(previous).resolve();bundle=Path(bundle).resolve()
 if previous==bundle:raise ValueError('Recovery source must be independent')
 old=json.loads((previous/'protocol.json').read_text())
 if [(c['id'],c['prompt']) for c in old['cases']]!=[(c['id'],c['prompt']) for c in cases] or old['settings']!=settings:raise ValueError('Recovery prompt or settings differ')
 records=[]
 for case in cases:
  copied=[];verified=[]
  for suffix in ['_proposals_front','_proposals_scaffold']:
   source=previous/'results'/(case['id']+suffix);destination=bundle/'results'/(case['id']+suffix)
   if not source.exists():continue
   shutil.copytree(source,destination,ignore=shutil.ignore_patterns('logs','placed.glb','unsupported.glb','support_failure.json'))
   for path in destination.rglob('*'):
    if not path.is_file():continue
    if path.suffix in ('.json','.txt'):
     text=path.read_text(errors='strict');updated=text.replace(str(previous),str(bundle))
     if text!=updated:path.write_text(updated)
    if path.name in ('source.png','source_front.png','generated.glb','full_scene_mask.png'):
     original=source/path.relative_to(destination);digest=hashlib.sha256(path.read_bytes()).hexdigest()
     if digest!=hashlib.sha256(original.read_bytes()).hexdigest():raise ValueError('Recovery binary input changed')
     verified.append(dict(file=str(path.relative_to(bundle)),sha256=digest))
   copied.append(suffix)
  if copied:records.append(dict(case=case['id'],copied=copied,verified_inputs=verified))
 return dict(source=str(previous),scope='current-task reference images, plans, masks and raw object reconstructions only; assembly, teachers and GS recomputed',cases=records)

def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',default='evaluations/generality_20261203_v1');p.add_argument('--placement-method',choices=['joint_v1','research_v1'],default='joint_v1');p.add_argument('--placement-seconds',type=float);p.add_argument('--recover-from');a=p.parse_args();placement_seconds=a.placement_seconds if a.placement_seconds is not None else (90. if a.placement_method=='research_v1' else 30.);bundle=ROOT/a.bundle
 if bundle.exists():raise FileExistsError('Evaluation folder already exists; do not overwrite an evaluation')
 bundle.mkdir(parents=True);code=bundle/'frozen_code';code.mkdir();manifest=hashes(ROOT)
 for relative in manifest:
  destination=code/relative;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,destination)
 (code/'backends').mkdir();(code/'backends/runtime').symlink_to(ROOT/'backends/runtime',target_is_directory=True)
 (code/'backends/Depth-Anything-3').symlink_to(ROOT/'backends/Depth-Anything-3',target_is_directory=True)
 if not (code/'backends/Depth-Anything-3/src/depth_anything_3/api.py').is_file():raise FileNotFoundError('DA3 backend missing from frozen evaluation')
 settings=dict(seed=22031,size=512,teachers=200,camera_budget=480,steps=4000,max_points=400000,spacing=.015,sigma_factor=.65,opacity=.95,heldout_views=12,timeout_seconds_per_case=10800)
 protocol=dict(version=5,baseline_bundle="evaluations/generality_20261207_research_v1",placement_method=a.placement_method,placement_seconds=placement_seconds,revision="Image-grounded support parent, contact and attachment hypotheses transferred by detection ID; unknown support uses image-height anchor rather than floor contact; research_v1 joint placement with soft contact alternatives; shape and camera fixed; no dynamics",unit_tests_passed_before_freeze=158,created='2026-12-09 Asia/Tokyo',development_scene='hotel: excluded from unseen-prompt results',cases=CASES,settings=settings,generation_code_sha256=manifest,single_seed_pilot=True,requirement_authority='Only the immutable original input prompt',semantic_review_role='diagnostic_only_nonblocking',end_to_end_definition='Unmodified initial prompt -> reference image -> mesh -> 200 shared scene teachers -> 4000 training steps -> valid Unity PLY; visual quality and prompt adherence remain separately unverified',rules=['No per-case edits, alternate seeds or best-of selection','All failures remain in the result table','Code changes invalidate this round rather than silently fixing one case','The initial image is newly generated from each prompt; no front-image or source reuse','Complete only means the pipeline ran; geometry fidelity and photorealism require separate review'],metrics=dict(automatic=['Completion and failure stage','End-to-end seconds and sampled whole-device GPU memory','Single-scene teacher integrity','12 held-out shared-scene RGB PSNR and expected-depth relative error'],human=['Prompt requirements visible in initial image','Initial image versus integrated mesh layout','Object shape and hidden-surface completeness across views','Material seams, repetition and window appearance','Overall photorealism']),research_reference='https://mschneider456.github.io/world-mesh/static/WorldMesh.pdf',research_metric_scope='WorldMesh reports CLIP-IQA+/Aesthetic and perceptual evaluations; those scores are not substituted by our PSNR and are not computed in this pilot')
 model_files={}
 for relative in ['sam3/checkpoints/sam3.pt','comfyui/models/diffusion_models/flux-2-klein-base-9b-fp8.safetensors','comfyui/models/text_encoders/qwen_3_8b_fp8mixed.safetensors','comfyui/models/vae/flux2-vae.safetensors']:
  path=ROOT/'backends/runtime'/relative
  model_files[relative]=dict(path=str(path.resolve()),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns) if path.exists() else dict(missing=True)
 protocol['shared_model_files']=model_files
 protocol['model_freeze_scope']='Existing local checkpoints, offline mode, resolved paths and metadata recorded; backend/model files are shared rather than copied'
 protocol['checkpoint_reference_files']={str(f):f.read_text() for pattern in ['models--Qwen--Qwen3.5-4B/refs/main','models--depth-anything--DA3-LARGE/refs/main'] for f in (Path.home()/'.cache/huggingface/hub').glob(pattern)}
 save(bundle/'human_review_template.json',dict(scale='0 absent/unusable; 1 major errors; 2 partial; 3 mostly correct; 4 meets visible requirements',reviewer=None,blinding='Scene types are visible; not a blinded user study',cases=[dict(id=c['id'],required_objects=c['requirements'],materials=c['materials'],initial_image_requirements=None,mesh_layout_vs_initial=None,multiview_object_shape=None,appearance_completion=None,gs_photorealism=None,notes='pending') for c in CASES]))
 save(bundle/'protocol.json',protocol);save(bundle/'environment.json',dict(python=sys.version,packages={name:importlib.metadata.version(name) for name in ['torch','numpy','transformers','Pillow']},shared_backend=str(ROOT/'backends/runtime'),offline_models=True));(bundle/'logs').mkdir();(bundle/'results').mkdir()
 recovery=recover_inputs(ROOT/a.recover_from,bundle,CASES,settings) if a.recover_from else None
 protocol['recovery']=recovery
 if recovery:protocol['rules']=[x for x in protocol['rules'] if 'initial image is newly' not in x]+['Current-task generated inputs reused with binary hashes verified; new assembly, teachers and GS use this frozen revision']
 save(bundle/'protocol.json',protocol)
 state=dict(state='environment_preflight',recovery=recovery,cases=[dict(id=c['id'],state='pending',output=str(bundle/'results'/c['id'])) for c in CASES]);save(bundle/'results.json',state);page(bundle,state)
 env=os.environ.copy();env.update(WORLDGS_PLACEMENT_METHOD=a.placement_method,WORLDGS_RIGID_INTERFERENCE_SECONDS=str(placement_seconds),PYTHONPATH=str(code),PYTHONUNBUFFERED='1',PYTHONHASHSEED='22031',NUM_CHANNELS='3,4',MAX_JOBS='2',CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='12.0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WORLDGS_LOCAL_BACKEND=str(ROOT/'backends/runtime'),WORLDGS_SAM3D_ROOT=str(ROOT/'backends/runtime/sam-3d-objects'))
 # Compilation/setup is outside the per-case timer, and GPU jobs remain serial.
 with (bundle/'logs/preflight.log').open('w') as log:code_status=subprocess.call([sys.executable,'-c','import torch; assert torch.cuda.is_available(); from gsplat import rasterization; print(torch.cuda.get_device_name(),flush=True)'],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT)
 if code_status:state['state']='preflight_failed';save(bundle/'results.json',state);page(bundle,state);return code_status
 baseline=hashes(code)
 for case,row in zip(CASES,state['cases']):
  if hashes(code)!=baseline:state['state']='invalidated_code_change';save(bundle/'results.json',state);page(bundle,state);return 2
  out=Path(row['output']);cmd=[sys.executable,'-m','worldgs3.launcher','--prompt',case['prompt'],'--output',str(out),'--seed','22031','--size','512','--teachers','200','--camera-budget','480','--steps','4000','--max-points','400000','--spacing','.015','--sigma-factor','.65','--opacity','.95']
  if recovery and any(x['case']==case['id'] for x in recovery['cases']):cmd.append('--resume')
  row.update(state='running',command=cmd,start_unix=time.time());state['state']='running';save(bundle/'results.json',state);page(bundle,state)
  samples=[];start=time.monotonic()
  with (bundle/'logs'/(case['id']+'.log')).open('w') as log:
   process=subprocess.Popen(cmd,cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   while process.poll() is None:
    row['progress']=progress(out)
    smi=shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'
    try:
     line=subprocess.check_output([smi,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=5).splitlines()[0];memory,utilization=map(float,line.split(','));samples.append(dict(seconds=time.monotonic()-start,memory_mib=memory,utilization=utilization))
    except Exception:pass
    if time.monotonic()-start>settings['timeout_seconds_per_case']:
     import signal
     tree=[process.pid];parents=[list(map(int,line.split())) for line in subprocess.check_output(['ps','-eo','pid=,ppid='],text=True).splitlines()]
     for parent in tree:tree += [pid for pid,ppid in parents if ppid==parent and pid not in tree]
     for pid in reversed(tree):
      try:os.kill(pid,signal.SIGTERM)
      except ProcessLookupError:pass
     row['timed_out']=True
    save(bundle/'results.json',state);page(bundle,state);time.sleep(5)
   result=process.returncode
  row.update(exit_code=result,seconds=time.monotonic()-start,progress=progress(out),sampled_device_peak_memory_mib=max((s['memory_mib'] for s in samples),default=None),state='pipeline_complete' if result==0 else 'failed')
  save(bundle/'logs'/(case['id']+'_gpu_samples.json'),dict(sample_interval_seconds=5,scope='whole device; can include unrelated processes and miss short peaks',samples=samples))
  if result==0:
   with (bundle/'logs'/(case['id']+'_end_to_end.log')).open('w') as log:
    end_code=subprocess.call([sys.executable,'-m','worldgs3.end_to_end',str(out),str(out)+'_proposals_scaffold','--prompt',case['prompt'],'--teachers','200','--steps','4000'],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT)
   row['end_to_end_exit_code']=end_code
   if (out/'end_to_end.json').exists():row['end_to_end']=json.loads((out/'end_to_end.json').read_text())
   if end_code:row['state']='end_to_end_failed'
  if result==0 and row.get('end_to_end_exit_code')==0:
   with (bundle/'logs'/(case['id']+'_metrics.log')).open('w') as log:metric_code=subprocess.call([sys.executable,'-m','experiments.generality_metrics',str(out),str(out)+'_proposals'],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT)
   row['metrics_exit_code']=metric_code;row['state']='complete' if metric_code==0 else 'metrics_failed'
   if (out/'generality_metrics.json').exists():row['heldout_metrics']=json.loads((out/'generality_metrics.json').read_text())
  else:
   lines=(bundle/'logs'/(case['id']+'.log')).read_text(errors='replace').splitlines();row['failure_tail']=lines[-25:]
  row['frozen_code_unchanged']=hashes(code)==baseline;save(bundle/'results.json',state);page(bundle,state)
 state['state']='finished';state['pipeline_completed_cases']=sum(r['exit_code']==0 for r in state['cases']);state['end_to_end_passed_cases']=sum(r.get('end_to_end_exit_code')==0 for r in state['cases']);state['total_cases']=len(CASES);state['human_review']='pending';save(bundle/'results.json',state);page(bundle,state)
 print(json.dumps({k:v for k,v in state.items() if k!='cases'},indent=2),flush=True)
if __name__=='__main__':raise SystemExit(main())
