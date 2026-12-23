"""Install and cache the isolated World-GS 2 model stack."""
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
ENV=Path.home()/'.venvs/world-gs2-models'
PYTHON=ENV/'bin/python'


def main():
    if not PYTHON.exists():
        subprocess.run([str(Path.home()/'.venvs/world-gs/bin/python'),'-m','venv',
                        '--system-site-packages',str(ENV)],check=True)
    backend=ROOT/'backends/Depth-Anything-3'
    if not backend.exists():
        subprocess.run(['git','clone','https://github.com/ByteDance-Seed/Depth-Anything-3.git',str(backend)],check=True)
    packages=['transformers>=5.3','accelerate','huggingface_hub','omegaconf','addict',
              'einops','evo','e3nn','plyfile<1.1.3','pillow_heif','moviepy==1.0.3',
              'opt_einsum_fx','argcomplete','colorama','natsort','rosbags','numpy<2','opencv-python<4.12','pandas','seaborn','numexpr','nvtx','python-fcl']
    subprocess.run([str(PYTHON),'-m','pip','install','--index-url','https://pypi.org/simple',
                    *packages],check=True)
    env=os.environ.copy()
    env['PYTHONPATH']=str(ROOT/'backends/Depth-Anything-3/src')
    env['HF_HUB_DISABLE_XET']='1'
    subprocess.run([str(PYTHON),'-m','tools.download_models'],check=True,env=env)


if __name__=='__main__':main()
