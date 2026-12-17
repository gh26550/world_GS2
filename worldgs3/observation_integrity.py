"""Hard data invariant, not an appearance-quality gate."""
import json,hashlib
from pathlib import Path

def require_shared_observations(out):
 out=Path(out);data=json.loads((out/'dataset.json').read_text());scene=json.loads((out/'shared_scene.json').read_text());record=json.loads((out/'observation_integrity.json').read_text())
 if data.get('policy')!='immutable_shared_surface_v1':raise ValueError('Independent generated images cannot be used as shared-scene observations')
 if not record.get('all_from_one_immutable_scene'):raise ValueError('Shared-scene observation record missing')
 expected=scene['shared_scene_sha256']
 if len(data['frames'])!=record['teachers']:raise ValueError('Teacher count changed')
 for frame in data['frames']:
  if frame.get('reference_source')!='immutable_shared_surface_render' or frame.get('shared_scene_sha256')!=expected:raise ValueError('Mixed scene or raw photo in teacher dataset: '+frame['id'])
  if hashlib.sha256((out/frame['file_path']).read_bytes()).hexdigest()!=frame['sha256']:raise ValueError('Teacher changed after rendering: '+frame['id'])
 for filename,field in [('shared_surface.npz','surface_file_sha256'),('mesh_geometry.npz','mesh_sha256')]:
  if field in scene and hashlib.sha256((out/filename).read_bytes()).hexdigest()!=scene[field]:raise ValueError('Shared scene asset changed: '+filename)
 return dict(teachers=len(data['frames']),shared_scene_sha256=expected,all_from_one_immutable_scene=True)
