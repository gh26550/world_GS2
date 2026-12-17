import json,hashlib,tempfile,unittest
from pathlib import Path
from PIL import Image
from worldgs.scene_policy import resume_reference_snapshot
from worldgs.image_room import image_digest

class ImmutableResumeTest(unittest.TestCase):
 def snapshot(self,p):
  Image.new('RGB',(16,16),'red').save(p/'source_front.png')
  request=dict(front_image_sha256=image_digest(p/'source_front.png'),prompt='room')
  (p/'request.json').write_text(json.dumps(request))
  for name in ['scene.json','mesh_geometry.npz','layout.json','render_job.json']:(p/name).write_text('{}')
  (p/'scene_mesh.glb').write_bytes(b'committed mesh')
  (p/'reference_first_snapshot.json').write_text(json.dumps(dict(policy='reference_first_v1',mesh_sha256=hashlib.sha256(b'committed mesh').hexdigest())))
  return request
 def test_resume_independent_of_mutable_workspace(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);request=self.snapshot(p)
   self.assertEqual(resume_reference_snapshot(p,request),p.resolve())
   self.assertEqual(resume_reference_snapshot(p,request),p.resolve())
   (p/'layout.json').write_text('changed')
   with self.assertRaisesRegex(ValueError,'artifacts changed'):resume_reference_snapshot(p,request)
 def test_modified_mesh_is_never_reused(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);request=self.snapshot(p);(p/'scene_mesh.glb').write_bytes(b'new mesh')
   with self.assertRaisesRegex(ValueError,'mesh changed'):resume_reference_snapshot(p,request)
 def test_changed_request_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);request=self.snapshot(p);request['prompt']='other room'
   with self.assertRaisesRegex(ValueError,'request differs'):resume_reference_snapshot(p,request)
 def test_downstream_geometry_must_agree(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);request=self.snapshot(p);marker=p/'downstream.json';marker.write_text('{"mesh_sha256":"wrong"}')
   with self.assertRaisesRegex(ValueError,'Downstream provenance'):resume_reference_snapshot(p,request,marker)
