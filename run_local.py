"""Run the recorded pipeline revision using this PC's existing WSL environments."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def verify_export():
    manifest=json.loads((ROOT/'export_manifest.json').read_text());bad=[]
    for relative,digest in manifest['core_files_sha256'].items():
        path=ROOT/relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:bad.append(relative)
    if bad:raise RuntimeError('Code differs from the recorded revision: '+', '.join(bad))
    print('Recorded code revision verified: '+str(len(manifest['core_files_sha256']))+' files',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__,epilog='Other generate_scene.py options such as --resume, --teachers, --steps and --seed are forwarded unchanged.')
    p.add_argument('--case',choices=['office','dining','japanese']);p.add_argument('--prompt');p.add_argument('--output');p.add_argument('--doctor',action='store_true');p.add_argument('--verify-export',action='store_true');p.add_argument('--print-command',action='store_true')
    a,extra=p.parse_known_args()
    verify_export()
    if a.verify_export:return 0
    if os.name=='nt':raise RuntimeError('Use launch_from_windows.py; the AI runtime is Ubuntu/WSL.')
    import local_config as config
    envconfig=json.loads((ROOT/'local_environment.json').read_text());presets=json.loads((ROOT/'presets.json').read_text())
    python=Path(envconfig['model_python'])
    if not python.is_file():raise FileNotFoundError('Model Python missing; edit local_environment.json: '+str(python))
    for key in ['backend_root','depth_source']:
        if not Path(envconfig[key]).is_dir():raise FileNotFoundError('Shared backend missing; edit local_environment.json: '+envconfig[key])
    (ROOT/'backends').mkdir(exist_ok=True)
    for name,key in [('runtime','backend_root'),('Depth-Anything-3','depth_source')]:
        link=ROOT/'backends'/name
        if not link.exists() and not link.is_symlink():link.symlink_to(envconfig[key],target_is_directory=True)
        if link.resolve()!=Path(envconfig[key]).resolve():raise RuntimeError('Backend link conflicts with local_environment.json: '+str(link))
    prompt=a.prompt if a.prompt is not None else presets['prompts'][a.case] if a.case else config.PROMPT
    output=Path(a.output or config.OUTPUT)
    if not output.is_absolute():output=ROOT/output
    output=output.resolve()
    env=os.environ.copy();env.update(WORLDGS3_PYTHON=str(python),WORLDGS_LOCAL_BACKEND=envconfig['backend_root'],WORLDGS_SAM3D_ROOT=str(Path(envconfig['backend_root'])/'sam-3d-objects'),WORLDGS_SAM3_PYTHON=envconfig['sam3_python'],WORLDGS_SAM3D_PYTHON=envconfig['sam3d_python'],WORLDGS_COMFY_PYTHON=envconfig['comfy_python'],WORLDGS_DEPTH_PYTHON=str(python),WORLDGS_BLENDER=envconfig['blender'],WORLDGS_PLACEMENT_METHOD=envconfig['placement_method'],WORLDGS_RIGID_INTERFERENCE_SECONDS=str(envconfig['placement_seconds']),PYTHONUNBUFFERED='1')
    if envconfig.get('offline_models'):env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    command=[str(python),'-u',str(ROOT/'generate_scene.py'),'--prompt',prompt,'--output',str(output)]
    for key,value in config.SETTINGS.items():command.extend(['--'+key.replace('_','-'),str(value)])
    command+=extra
    if a.doctor:command.append('--check')
    import shlex
    print('Working directory: '+str(ROOT),flush=True);print('Output: '+str(output),flush=True);print(shlex.join(command),flush=True)
    if a.print_command:return 0
    return subprocess.call(command,cwd=ROOT,env=env)
if __name__=='__main__':raise SystemExit(main())
