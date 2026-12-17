import unittest
import numpy as np
import trimesh
from worldgs.mesh_scene import MeshRenderer
from worldgs.silhouette_repair import optimize_visible_pose
class VisiblePoseTest(unittest.TestCase):
 def test_mask_repair_improves_rigid_pose_without_deformation(self):
  K=np.array([[60.,0,32],[0,60.,32],[0,0,1.]])
  pose=np.eye(4);pose[1,3]=.7
  truth=trimesh.creation.box(extents=[.4,.8,.5]);truth.apply_translation([0,1.1,2.])
  target=MeshRenderer(truth,[dict(material='generated_asset')],np.zeros(len(truth.faces),int)).render(K,pose,64)['faces']>=0
  wrong=truth.copy();wrong.apply_translation([.2,0,0])
  wall=trimesh.creation.box(extents=[6,3,.1]);wall.apply_translation([0,0,2.95])
  result,report=optimize_visible_pose(wrong,wall,target,K,pose,[6,3,6],locked=True)
  self.assertGreater(report['after_iou'],report['before_iou'])
  self.assertEqual(report['uniform_scale'],1.)
  self.assertEqual(len(result.faces),len(wrong.faces))
  self.assertLessEqual(result.bounds[1,1],1.501)
