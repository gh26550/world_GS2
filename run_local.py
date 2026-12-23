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
    p=argparse.ArgumentParser(description='WorldGS unified launcher: normal generation, maintenance and verification.',epilog='Generation options such as --resume, --teachers, --steps and --seed are forwarded unchanged.')
    p.add_argument('--action',choices=['generate','test','smoke','setup-backend','setup-models','download-models','rebuild-mesh','verify-result','export-unity','review'],default='generate')
    p.add_argument('--distro',help='Windows: override the WSL distribution');p.add_argument('--linux-root',help='Windows: override the Ubuntu project directory')
    p.add_argument('--case',choices=['office','dining','japanese']);p.add_argument('--prompt');p.add_argument('--output');p.add_argument('--doctor',action='store_true');p.add_argument('--verify-export',action='store_true');p.add_argument('--print-command',action='store_true')
    a,extra=p.parse_known_args()
    verify_export()
    if a.verify_export:return 0
    if os.name=='nt':
        config=json.loads((ROOT/'local_environment.json').read_text())
        return subprocess.call(['wsl.exe','-d',a.distro or config['wsl_distribution'],'--','python3','-u',(a.linux_root or config['linux_export_root']).rstrip('/')+'/run_local.py',*sys.argv[1:]])
    import local_config as config
    envconfig=json.loads((ROOT/'local_environment.json').read_text());presets=json.loads((ROOT/'presets.json').read_text())
    python=Path(envconfig['model_python'])
    if not python.is_file():raise FileNotFoundError('Model Python missing; edit local_environment.json: '+str(python))
    if a.action=='test':
        command=[str(python),'-m','unittest','discover','-s','tests','-v',*extra]
        if a.print_command:
            import shlex
            print(shlex.join(command));return 0
        return subprocess.call(command,cwd=ROOT)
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
    if a.action in ('generate','smoke'):
        command=[str(python),'-u','-m','worldgs3.launcher','--prompt',prompt,'--output',str(output)]
        for key,value in config.SETTINGS.items():command.extend(['--'+key.replace('_','-'),str(value)])
        command+=extra
        if a.doctor:command.append('--check')
        if a.action=='smoke':command.append('--smoke-test')
    else:
        modules={'setup-backend':'tools.setup_backend','setup-models':'tools.setup_models','download-models':'tools.download_models','rebuild-mesh':'tools.regenerate_mesh','verify-result':'tools.verify_shared_scene','export-unity':'worldgs3.unity_export','review':'worldgs3.camera_review'}
        command=[str(python),'-u','-m',modules[a.action]]
        if a.action in ('rebuild-mesh','verify-result','export-unity','review'):
            if not a.output:p.error('--output is required for this action')
            command+=['--output',str(output)] if a.action=='rebuild-mesh' else [str(output)]
        command+=extra
    import shlex
    print('Working directory: '+str(ROOT),flush=True);print('Output: '+str(output),flush=True);print(shlex.join(command),flush=True)
    if a.print_command:return 0
    return subprocess.call(command,cwd=ROOT,env=env)
if __name__=='__main__':raise SystemExit(main())
