import unittest,tempfile
from pathlib import Path
from PIL import Image
import numpy as np
from unittest.mock import patch
from worldgs.reference_frame import reference_image_size
class ReferenceFrameContractTest(unittest.TestCase):
 def test_real_image_is_not_twice_principal_point(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);Image.new('RGB',(512,512)).save(p/'source_front.png')
   np.testing.assert_array_equal(reference_image_size(dict(reference_intrinsics=[[1,0,255.5],[0,1,255.5],[0,0,1]]),p),[512,512])
 def test_off_center_camera_does_not_change_image_size(self):
  np.testing.assert_array_equal(reference_image_size(dict(reference_image_size=[640,480],reference_intrinsics=[[1,0,220],[0,1,190],[0,0,1]])),[640,480])
 def test_wrong_metadata_is_not_silently_resized(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);Image.new('RGB',(512,512)).save(p/'source_front.png')
   with self.assertRaises(ValueError):reference_image_size(dict(reference_image_size=[511,511]),p)
 def test_no_guess_without_actual_dimensions(self):
  with self.assertRaises(ValueError):reference_image_size(dict(reference_intrinsics=np.eye(3)))
 def test_failed_accessory_entry_uses_actual_image_dimensions(self):
  from worldgs.learned_scene import _fit_supported_accessory
  class Checked(Exception):pass
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);Image.new('RGB',(512,512)).save(p/'source_front.png')
   plan=dict(reference_intrinsics=[[100,0,255.5],[0,100,255.5],[0,0,1]],front_alignment=dict(camera_to_world=np.eye(4).tolist()))
   def check(folder,obj,size):self.assertEqual(size,(512,512));raise Checked()
   with patch('worldgs.front_alignment.source_mask',side_effect=check),self.assertRaises(Checked):_fit_supported_accessory(None,None,dict(id='arbitrary',source_box=[.1,.1,.3,.3]),plan,p)
