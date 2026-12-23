"""Fail early with a complete list of missing full-generation prerequisites."""
import json,os,subprocess
from pathlib import Path

def check():
    from worldgs.local_runtime import LocalRuntime
    from worldgs.learned_scene import backend_paths
    root=Path(os.environ.get('WORLDGS_LOCAL_BACKEND',str(Path(__file__).resolve().parent.parent/'backends/runtime')))
    files=[root/'sam3/checkpoints/sam3.pt',root/'sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz']
    for name in ['ss_generator','slat_generator','ss_decoder','slat_decoder_gs','slat_decoder_gs_4','slat_decoder_mesh']:files.append(root/'sam-3d-objects/checkpoints/hf'/(name+'.ckpt'))
    missing=[str(p) for p in files if not p.is_file()]
    errors=[]
    try:image=LocalRuntime('logs',image_model='base').preflight()
    except Exception as error:errors.append(str(error));image=None
    try:backends=list(map(str,backend_paths()))
    except Exception as error:errors.append(str(error));backends=None
    sam_source=root/'sam3'
    if not (sam_source/'sam3/model_builder.py').is_file():errors.append('SAM3 Python source missing: '+str(sam_source))
    elif backends:
        probe='import sys; sys.path.insert(0,'+repr(str(sam_source))+'); import sam3.model_builder; print(sam3.model_builder.__file__)'
        try:
            result=subprocess.run([backends[1],'-c',probe],text=True,capture_output=True,timeout=60)
            if result.returncode:errors.append('SAM3 interpreter import failed: '+result.stderr[-2000:])
        except (OSError,subprocess.TimeoutExpired) as error:errors.append('SAM3 interpreter probe failed: '+str(error))
    errors.extend('Missing checkpoint: '+s for s in missing)
    report=dict(ready=not errors,errors=errors,image=image,backends=backends)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if errors:raise RuntimeError('Full-generation prerequisites missing. Run python3 run_local.py --action setup-backend --download; see backend_status.json.')
    return report
