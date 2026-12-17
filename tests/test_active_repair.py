import unittest,tempfile,json
from pathlib import Path
import numpy as np
from PIL import Image
from worldgs.mask_repair import choose
from worldgs.occlusion_repair import acceptable
from worldgs.mask_handoff import read_effective_mask,file_sha,rgb_sha

class ActiveRepairTest(unittest.TestCase):
 def test_local_repair_preserves_disconnected_thin_part(self):
  mask=np.zeros((20,20),bool);mask[3:15,3:13]=1;mask[0:2,0]=1
  other=np.zeros_like(mask);other[3:15,12:18]=1
  candidate=mask & ~other;candidate[0:2,0]=0
  repaired=choose(mask,[candidate],other)
  self.assertFalse((repaired & other).any());self.assertTrue(repaired[0:2,0].all())
 def test_empty_candidate_cannot_remove_object(self):
  m=np.ones((4,4),bool);self.assertTrue(np.array_equal(choose(m,[np.zeros_like(m)],m),m))
 def test_no_conflict_no_edit(self):
  m=np.eye(8,dtype=bool);self.assertTrue(np.array_equal(choose(m,[~m],np.zeros_like(m)),m))
 def test_no_sacrifice_other_object(self):
  self.assertFalse(acceptable({'a':.5,'b':.8},{'a':.7,'b':.79}))
  self.assertTrue(acceptable({'a':.5,'b':.8},{'a':.6,'b':.8}))
 def test_effective_mask_requires_provenance_and_keeps_original(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);image=Image.new('RGB',(8,8));image.save(root/'rgb.png')
   original=np.ones((8,8),np.uint8)*255;Image.fromarray(original).save(root/'original.png')
   rec=dict(source_mask='original.png',source_sha256=file_sha(root/'rgb.png'),source_mask_sha256=file_sha(root/'original.png'),source_mask_rgb_sha256=rgb_sha(image))
   edited=original.copy();edited[:,0]=0;Image.fromarray(edited).save(root/'repaired_scene_mask.png')
   cert=dict(source_sha256=rec['source_sha256'],original_source_mask_sha256=rec['source_mask_sha256'],effective_sha256=file_sha(root/'repaired_scene_mask.png'))
   (root/'mask_repair.json').write_text(json.dumps(cert))
   _,mask=read_effective_mask(root/'rgb.png',rec,root,root);self.assertFalse(mask[:,0].any())
   self.assertEqual(file_sha(root/'original.png'),rec['source_mask_sha256'])
   cert['source_sha256']='bad';(root/'mask_repair.json').write_text(json.dumps(cert))
   with self.assertRaises(ValueError):read_effective_mask(root/'rgb.png',rec,root,root)
