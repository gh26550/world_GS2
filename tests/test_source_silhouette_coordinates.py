import unittest
import numpy as np,trimesh
from worldgs.geometry import intrinsics
from worldgs.mesh_scene import MeshRenderer
from worldgs.silhouette_fit import refine

class SilhouetteCoordinateTest(unittest.TestCase):
 def test_current_world_coordinates_override_stale_bottom_height(self):
  mesh=trimesh.creation.box(extents=[1,1,1]);placed=mesh.copy();placed.apply_translation([0,0,3]);K=intrinsics(32);pose=np.eye(4)
  faces=MeshRenderer(placed,[dict(name='item',material='generated_asset')],np.zeros(len(mesh.faces),int)).render(K,pose,32)['faces'];mask=faces>=0
  obj=dict(id='item',yaw=0,bottom_y=99.)
  values=np.array([75,0,0,0,0,3,0,0.]);lower=np.array([70,-.1,-.1,-.1,-1,2,-.5,-3.14]);upper=np.array([80,.1,.1,.1,1,4,.5,3.14]);calls=[]
  def world(index,parameters):calls.append(index);return mesh.vertices+[0,0,3]
  result,report=refine(values,lower,upper,[mesh],[(0,obj)],[mask],lambda v:(K,pose),lambda v:np.zeros(1),32,resolution=32,world_vertices=world)
  self.assertTrue(calls);self.assertAlmostEqual(report['before_iou'][0],1.);self.assertAlmostEqual(report['after_iou'][0],1.);np.testing.assert_array_equal(result,values)
