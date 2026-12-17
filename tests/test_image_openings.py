import unittest
import numpy as np
from worldgs.image_openings import project_opening
class ImageOpeningTest(unittest.TestCase):
 def test_back_wall_from_image_rays(self):
  K=np.array([[100,0,50],[0,100,50],[0,0,1.]])
  pose=np.eye(4)
  o=project_opening([40,30,60,70],K,pose,[6,3,6])
  self.assertEqual((o['axis'],o['side']),(2,1))
  np.testing.assert_allclose(o['bounds'],[[-.3,-.6],[.3,.6]])
 def test_side_wall_selected_instead_of_fixed_back_wall(self):
  K=np.array([[100,0,50],[0,100,50],[0,0,1.]])
  pose=np.eye(4);pose[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]
  o=project_opening([40,30,60,70],K,pose,[6,3,6])
  self.assertEqual((o['axis'],o['side']),(0,1))
 def test_ceiling_view_does_not_invent_window_wall(self):
  K=np.array([[100,0,50],[0,100,50],[0,0,1.]])
  with self.assertRaises(ValueError):project_opening([40,-1000,60,-900],K,np.eye(4),[6,3,6])
