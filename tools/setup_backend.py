"""Check or restore missing model files from their official Hugging Face repositories."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
MODELS=[('black-forest-labs/FLUX.2-klein-base-9b-fp8','flux-2-klein-base-9b-fp8.safetensors','comfyui/models/diffusion_models/flux-2-klein-base-9b-fp8.safetensors'),
 ('Comfy-Org/flux2-klein-9B','split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors','comfyui/models/text_encoders/qwen_3_8b_fp8mixed.safetensors'),
 ('Comfy-Org/flux2-dev','split_files/vae/flux2-vae.safetensors','comfyui/models/vae/flux2-vae.safetensors')]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--download',action='store_true');a=p.parse_args()
 py=Path.home()/'.venvs/world-gs2-models/bin/python'
 if Path(sys.executable).resolve()!=py.resolve():return subprocess.call([str(py),__file__]+sys.argv[1:])
 from huggingface_hub import hf_hub_download,snapshot_download
 runtime=Path(os.environ.get('WORLDGS_LOCAL_BACKEND',str(ROOT/'backends/runtime')));rows=[]
 for repo,name,relative in MODELS:
  dest=runtime/relative
  try:
   if not dest.is_file():
    cached=Path(hf_hub_download(repo,name,local_files_only=not a.download));dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(cached.resolve())
   rows.append(dict(file=str(dest),ready=True,bytes=dest.stat().st_size))
  except Exception as error:rows.append(dict(file=str(dest),ready=False,error=type(error).__name__,message=str(error)[:500],source='https://huggingface.co/'+repo))
 vocab=runtime/'sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'
 try:
  import gzip,urllib.request
  if not vocab.is_file():
   if not a.download:raise FileNotFoundError('SAM3 BPE vocabulary missing')
   blob=urllib.request.urlopen('https://raw.githubusercontent.com/facebookresearch/sam3/main/sam3/assets/bpe_simple_vocab_16e6.txt.gz',timeout=30).read()
   if len(gzip.decompress(blob).splitlines())<40000:raise ValueError('Invalid SAM3 BPE vocabulary')
   vocab.parent.mkdir(parents=True,exist_ok=True);vocab.write_bytes(blob)
  if len(gzip.decompress(vocab.read_bytes()).splitlines())<40000:raise ValueError('Invalid SAM3 BPE vocabulary')
  rows.append(dict(file=str(vocab),ready=True))
 except Exception as error:rows.append(dict(file=str(vocab),ready=False,error=type(error).__name__,message=str(error)[:500]))
 for repo,relative in [('facebook/sam3','sam3/checkpoints/hf'),('facebook/sam-3d-objects','sam-3d-objects/checkpoints/hf')]:
  try:
   cached=Path(snapshot_download(repo,local_files_only=not a.download));dest=runtime/relative
   if repo=='facebook/sam-3d-objects' and (cached/'checkpoints').is_dir():cached=cached/'checkpoints'
   for source in cached.rglob('*'):
    if source.is_file():
     target=dest/source.relative_to(cached);target.parent.mkdir(parents=True,exist_ok=True)
     if not target.exists():target.symlink_to(source.resolve())
   if repo=='facebook/sam3':
    candidates=list(cached.rglob('sam3.pt'))
    if not candidates:raise FileNotFoundError('sam3.pt absent from cached model')
    checkpoint=runtime/'sam3/checkpoints/sam3.pt'
    if not checkpoint.exists():checkpoint.symlink_to(candidates[0].resolve())
   rows.append(dict(repo=repo,ready=True))
  except Exception as error:rows.append(dict(repo=repo,ready=False,error=type(error).__name__,message=str(error)[:500]))
 # SAM3 Python import resolves this independent copy, not a missing previous tree.
 site=Path.home()/'miniforge/envs/worldmesh-sam3/lib/python3.12/site-packages'
 # Do not edit shared environment paths; launcher sets PYTHONPATH through workers instead.
 report=dict(ready=all(x['ready'] for x in rows),rows=rows,note='Downloads may require an already approved HF model license and HF login. No agreement is accepted automatically.')
 (ROOT/'backend_status.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2));return 0 if report['ready'] else 1
if __name__=='__main__':raise SystemExit(main())
