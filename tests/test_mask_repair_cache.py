import json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from worldgs.mask_repair_cache import completed,store
from worldgs.mask_handoff import reconstruction_signature


class MaskRepairCacheTest(unittest.TestCase):
 def fixture(self,base):
  (base/'planning').mkdir();source=base/'front.png';Image.new('RGB',(8,8)).save(source)
  rows=[]
  for key in ['a','b']:
   folder=base/'assets'/key;folder.mkdir(parents=True);mask=np.ones((8,8),bool)
   Image.new('L',(8,8),255).save(folder/'full_scene_mask.png');Image.new('L',(8,8),255).save(folder/'mask.png');Image.new('RGB',(8,8)).save(folder/'image.png')
   record=dict(source_image='front.png',source_mask_sha256=key)
   (folder/'source.json').write_text(json.dumps(record));(folder/'segmentation.json').write_text('{}');rows.append((key,mask,record,folder))
  return source,rows

 def test_exact_completed_stage_is_reused_and_projection_requires_new_stage(self):
  with tempfile.TemporaryDirectory() as tmp:
   base=Path(tmp);source,rows=self.fixture(base);self.assertFalse(completed(source,rows))
   store(source,rows);self.assertTrue(completed(source,rows))
   (base/'source_visible_ownership.npz').write_bytes(b'new source projection')
   self.assertFalse(completed(source,rows,True));store(source,rows,True);self.assertTrue(completed(source,rows,True))
   (base/'source_visible_ownership.npz').write_bytes(b'changed source projection');self.assertFalse(completed(source,rows,True))

 def test_changed_mask_cannot_reuse_cached_output(self):
  with tempfile.TemporaryDirectory() as tmp:
   source,rows=self.fixture(Path(tmp));store(source,rows)
   Image.new('L',(8,8),0).save(rows[0][3]/'full_scene_mask.png');self.assertFalse(completed(source,rows))

 def test_legacy_reuse_requires_all_exact_reconstruction_signatures(self):
  with tempfile.TemporaryDirectory() as tmp:
   source,rows=self.fixture(Path(tmp))
   for key,mask,record,folder in rows:
    (folder/'generated.glb').write_bytes(b'previous mesh');(folder/'reconstruction_pose.json').write_text('{}')
    (folder/'asset.json').write_text(json.dumps(dict(seed=42,input_signature=reconstruction_signature(folder,42))))
   self.assertTrue(completed(source,rows))
   (rows[1][3]/'segmentation.json').write_text('{"changed":true}')
   self.assertFalse(completed(source,rows))


if __name__=='__main__':unittest.main()
