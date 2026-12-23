"""WorldGS 3 launcher. Uses the existing space-free WSL model environment."""
import argparse,os,subprocess,sys
from pathlib import Path
from worldgs3 import defaults as config
ROOT=Path(__file__).resolve().parent.parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompt',default=config.PROMPT);p.add_argument('--output',default=config.OUTPUT)
    p.add_argument('--front-image',help='Optional previous prompt-generated reference; rebuild its mesh with the new inventory')
    p.add_argument('--reuse-teachers',help='Optional previous WSL run with the identical mesh; ignore its appearance rejection masks')
    p.add_argument('--source',help='Optional existing WSL proxy; default builds a new reference and mesh from prompt')
    p.add_argument('--seed',type=int,default=config.SEED);p.add_argument('--size',type=int,default=config.SIZE)
    p.add_argument('--teachers',type=int,default=config.TEACHERS);p.add_argument('--camera-budget',type=int,default=config.CAMERA_BUDGET)
    p.add_argument('--steps',type=int,default=config.STEPS);p.add_argument('--max-points',type=int,default=config.MAX_POINTS)
    p.add_argument('--spacing',type=float,default=config.SURFACE_SPACING);p.add_argument('--sigma-factor',type=float,default=config.SIGMA_FACTOR)
    p.add_argument('--opacity',type=float,default=config.OPACITY);p.add_argument('--teacher-steps',type=int,default=config.TEACHER_STEPS)
    p.add_argument('--teacher-denoise',type=float,default=config.TEACHER_DENOISE,help='Denoise strength for target_camera and mesh_rgb; geometry_appearance uses the full noise schedule');p.add_argument('--planner-model',default=config.PLANNER_MODEL)
    p.add_argument('--teacher-conditioning',choices=['target_camera','geometry_appearance','mesh_rgb'],default='target_camera',help='target_camera anchors the target mesh view and uses shuffled material patches; other modes are legacy comparisons')
    p.add_argument('--resume',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--train-only',action='store_true')
    p.add_argument('--check',action='store_true');p.add_argument('--smoke-test',action='store_true')
    a=p.parse_args()
    if a.teachers<2 or a.camera_budget<26 or a.steps<1 or a.max_points<0 or a.spacing<=0 or a.sigma_factor<=0 or not 0<a.opacity<1 or not 0.05<=a.teacher_denoise<=1. or not 1<=a.teacher_steps<=50 or a.size<16:p.error('Invalid generation settings')
    python=Path(os.environ.get('WORLDGS3_PYTHON',str(Path.home()/'.venvs/world-gs2-models/bin/python')))
    if not python.is_file() or any(x.isspace() for x in str(python)):p.error('Existing model Python unavailable or contains whitespace: '+str(python))
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT),PYTHONUNBUFFERED='1',WORLDGS_DEPTH_PYTHON=str(python),
       WORLDGS_LOCAL_BACKEND=os.environ.get('WORLDGS_LOCAL_BACKEND',str(ROOT/'backends/runtime')),WORLDGS_SAM3D_ROOT=os.environ.get('WORLDGS_SAM3D_ROOT',str(ROOT/'backends/runtime/sam-3d-objects')),WORLDGS_PLANNER_MODEL=a.planner_model,
       WORLDGS_RECONSTRUCTION_POLICY='reference_first_v1',WORLDGS_SOURCE_SILHOUETTE_FIT='0',WORLDGS_PLANNER_QUANTIZATION='none',WORLDGS_TEACHER_STEPS=str(a.teacher_steps),WORLDGS_TEACHER_DENOISE=str(a.teacher_denoise),
       WORLDGS_PERSISTENT_IMAGES='1',WORLDGS_COMFY_VRAM='normal',WORLDGS_LAYOUT_DEVICE='cuda',
       CUDA_HOME='/usr/local/cuda',NUM_CHANNELS='3,4',MAX_JOBS='2',HF_HUB_DISABLE_XET='1')
    env['PATH']='/usr/local/cuda/bin:'+env.get('PATH','')
    probe=subprocess.run([str(python),'-c','import torch; assert torch.cuda.is_available(); print("%d.%d" % torch.cuda.get_device_capability())'],env=env,cwd=ROOT,text=True,capture_output=True)
    if probe.returncode:print(probe.stderr);return probe.returncode
    env['TORCH_CUDA_ARCH_LIST']=probe.stdout.strip();print('CUDA architecture:',probe.stdout.strip(),flush=True)
    if a.check:
        code='from worldgs3.preflight import check; check(); print("WorldGS 3 check passed")'
        return subprocess.call([str(python),'-c',code],cwd=ROOT,env=env)
    if a.smoke_test:return subprocess.call([str(python),'-m','worldgs3.smoke'],cwd=ROOT,env=env)
    import json
    values=vars(a)
    code='import argparse,json; from worldgs3.orchestrator import run; a=argparse.Namespace(**json.loads('+repr(json.dumps(values))+')); run(a)'
    return subprocess.call([str(python),'-c',code],cwd=ROOT,env=env)
if __name__=='__main__':raise SystemExit(main())
