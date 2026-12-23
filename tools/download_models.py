import os
from huggingface_hub import snapshot_download

os.environ.setdefault('HF_HUB_DISABLE_XET','1')
for name in ['Qwen/Qwen3.5-4B','depth-anything/DA3-LARGE']:
    print('Downloading '+name,flush=True)
    snapshot_download(name,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],
                      max_workers=2)
print('Model downloads complete',flush=True)
