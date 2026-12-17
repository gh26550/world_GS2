import unittest
import numpy as np
import trimesh
from worldgs3.shared_surface import SharedSurface
class SharedSurfaceTest(unittest.TestCase):
 def test_same_world_point_has_one_color_and_surface_is_frozen(self):
  mesh=trimesh.Trimesh(vertices=[[0,0,1],[1,0,1],[0,1,1]],faces=[[0,1,2]],process=False)
  surface=SharedSurface(mesh);hit=dict(faces=np.array([[0]]),xyz=np.array([[[.2,.2,1.]]]),depth=np.array([[1.]]))
  surface.observe(hit,np.array([[[12,34,56]]],np.uint8),np.eye(3),np.eye(4));digest=surface.freeze()
  np.testing.assert_array_equal(surface.render(hit),np.array([[[12,34,56]]]))
  np.testing.assert_array_equal(surface.render(hit),surface.render(hit))
  self.assertEqual(surface.digest(),digest)
  with self.assertRaises(RuntimeError):surface.observe(hit,np.array([[[200,0,0]]],np.uint8),np.eye(3),np.eye(4))
  with self.assertRaises(ValueError):surface.rgb[0]=0
  with self.assertRaises(ValueError):surface.mesh.vertices[0,0]=99
 def test_render_before_freeze_is_forbidden(self):
  s=SharedSurface(trimesh.creation.box())
  with self.assertRaises(RuntimeError):s.render({})

 def test_initial_evidence_is_not_overwritten_by_later_views(self):
  mesh=trimesh.Trimesh(vertices=[[0,0,1],[1,0,1],[0,1,1]],faces=[[0,1,2]],process=False)
  s=SharedSurface(mesh);hit=dict(faces=np.array([[0]]),xyz=np.array([[[.2,.2,1.]]]),depth=np.array([[1.]]))
  s.observe(hit,np.array([[[10,20,30]]],np.uint8),np.eye(3),np.eye(4),anchor=True)
  s.observe(hit,np.array([[[200,100,0]]],np.uint8),np.eye(3)*100,np.eye(4))
  s.freeze();np.testing.assert_array_equal(s.render(hit),np.array([[[10,20,30]]]))
 def test_mixed_camera_teacher_is_not_allowed(self):
  import json,tempfile
  from pathlib import Path
  from worldgs3.observation_integrity import require_shared_observations
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'dataset.json').write_text(json.dumps(dict(policy='immutable_shared_surface_v1',frames=[dict(id='wrong',reference_source='raw_photo',shared_scene_sha256='other')])));(p/'shared_scene.json').write_text(json.dumps(dict(shared_scene_sha256='one')));(p/'observation_integrity.json').write_text(json.dumps(dict(all_from_one_immutable_scene=True,teachers=1)))
   with self.assertRaisesRegex(ValueError,'Mixed scene'):require_shared_observations(p)
