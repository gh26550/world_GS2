import unittest
import numpy as np
import trimesh
from worldgs3.coherent_reference import planar_color,floor_tile,texel_positions
from worldgs3.shared_surface import SharedSurface
class CoherentReferenceTest(unittest.TestCase):
 def test_plane_material_is_continuous_and_robust_to_wrong_pixel(self):
  rng=np.random.default_rng(4);points=rng.uniform(-1,1,(100,3));colors=np.tile([130.,120.,100.],(100,1));colors[0]=255
  out=planar_color(points,points,colors,[0,1],np.array([130,120,100]))
  self.assertLess(np.abs(out-np.array([130,120,100])).max(),3.)
 def test_floor_material_is_a_world_coordinate_function(self):
  x,z=np.meshgrid(np.linspace(0,1,30),np.linspace(0,1,30));samples=np.c_[x.ravel(),np.zeros(x.size),z.ravel()];colors=np.c_[100+30*x.ravel(),80+10*z.ravel(),60+0*z.ravel()]
  p=np.array([[2,0,3],[-2,0,-1],[2,0,3.]])
  rgb,report=floor_tile(p,samples,colors)
  np.testing.assert_array_equal(rgb[0],rgb[2]);self.assertEqual(report['status'],'rectified_source_floor_tile')
 def test_texels_stay_on_original_triangle_without_geometry_change(self):
  mesh=trimesh.Trimesh(vertices=[[0,0,1],[1,0,1],[0,1,1]],faces=[[0,1,2]],process=False);original=mesh.vertices.copy();s=SharedSurface(mesh,spacing=.2);xyz=texel_positions(s)
  np.testing.assert_array_equal(mesh.vertices,original);self.assertTrue(np.allclose(xyz[:,2],1));self.assertTrue((xyz[:,:2].sum(1)<=1+1e-8).all())
