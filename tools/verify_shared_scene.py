"""Replay every RGB observation and verify fixed geometry and Unity PLY."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from worldgs.local_room import load_proxy
from worldgs.mesh_scene import MeshRenderer
from worldgs3.shared_surface import SharedSurface
from worldgs3.observation_integrity import require_shared_observations

def verify(p):
 p=Path(p);require_shared_observations(p);mesh,layout,owners=load_proxy(p);renderer=MeshRenderer(mesh,layout['components'],owners);surface=SharedSurface(mesh);state=np.load(p/'shared_surface.npz')
 for key in ['resolution','offset','rgb','score','locked']:setattr(surface,key,state[key])
 expected=surface.freeze();assert expected==json.loads((p/'shared_scene.json').read_text())['shared_scene_sha256']
 data=json.loads((p/'dataset.json').read_text());frames=data['frames'];size=int(data['width']);mismatches=[]
 for i,f in enumerate(frames):
  hit=renderer.render(np.array(f['K']),np.array(f['transform_matrix']),size);difference=int(np.count_nonzero(surface.render(hit)!=np.array(Image.open(p/f['file_path']).convert('RGB'))))
  if difference:mismatches.append(dict(camera=f['id'],differences=difference))
  if i%50==0:print('Replay',i+1,'/',len(frames),flush=True)
 report=dict(teachers=len(frames),full_image_replay=True,mismatches=mismatches,passed=not mismatches,shared_scene_sha256=expected,scope='Same fixed scene; not a geometry accuracy or photorealism certificate')
 (p/'observation_replay_verification.json').write_text(json.dumps(report,indent=2));assert not mismatches
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args();print(json.dumps(verify(a.output),indent=2))
