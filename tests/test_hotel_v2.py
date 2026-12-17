import unittest
import numpy as np,trimesh
from worldgs3.shared_surface import SharedSurface
from worldgs3.adaptive_surface_v2 import sample,allocation
from worldgs3.observed_detail_v2 import preserve
from worldgs.joint_visibility_v2 import motion,pareto_improves

class HotelV2Test(unittest.TestCase):
 def test_budget_and_mesh_anchors(self):
  mesh=trimesh.util.concatenate([trimesh.creation.box(),trimesh.creation.box(extents=[.1,.1,.1]).apply_translation([2,0,0])]);owner=np.repeat([0,1],[12,12]);s=SharedSurface(mesh)
  d,c,report=sample(mesh,owner,s,max_points=200,seed=5)
  self.assertEqual(len(d['means']),200);self.assertTrue((np.bincount(d['component_ids'])>0).all())
  tri=mesh.triangles[d['face_ids']];res=((d['means']-tri[:,0])*mesh.face_normals[d['face_ids']]).sum(1)
  self.assertLess(abs(res).max(),1e-6);self.assertTrue(np.isfinite(d['quats']).all())
  self.assertGreater(report['components'][1]['points'],1)
  e,_,_=sample(mesh,owner,s,max_points=200,seed=5);np.testing.assert_array_equal(e['means'],d['means'])
 def test_budget_cannot_drop_components(self):
  with self.assertRaises(ValueError):allocation([1,1],1)
 def test_only_observed_texels_are_painted(self):
  mesh=trimesh.Trimesh(vertices=[[0,0,2],[1,0,2],[0,1,2]],faces=[[0,1,2]],process=False);s=SharedSurface(mesh)
  selected=np.arange(len(s.rgb));base=np.full((len(selected),3),100.)
  hit=dict(faces=np.array([[0,-1]]),xyz=np.array([[[.2,.2,2],[0,0,0]]]))
  out,report=preserve(s,selected,base,hit,np.array([[True,True]]),np.array([[[12,23,34],[200,0,0]]]),np.eye(4))
  self.assertEqual(report['observed_detail_texels'],1);self.assertEqual(int(np.any(out!=base,axis=1).sum()),1)
  self.assertFalse(np.any(np.all(out==[200,0,0],axis=1)))
 def test_joint_motion_is_uniform_and_source_nonregression(self):
  T=motion(np.array([1,2,3]),np.array([.1,0,0]),.8,15)
  np.testing.assert_allclose(T[:3,:3].T@T[:3,:3],np.eye(3)*.64,atol=1e-10)
  self.assertFalse(pareto_improves({'a':.5,'b':.8},{'a':.6,'b':.79}))
  self.assertTrue(pareto_improves({'a':.5,'b':.8},{'a':.6,'b':.8}))

class SurfaceExclusionTest(unittest.TestCase):
 def test_floor_never_inherits_observed_object_or_window_pixels(self):
  from worldgs3.observed_detail_v2 import unambiguous_region
  r=np.ones((2,3),bool);objects=np.zeros_like(r);objects[0,0]=1;architecture=np.zeros_like(r);architecture[0,1]=1
  result=unambiguous_region(r,'floor',objects,architecture)
  self.assertFalse(result[0,0]);self.assertFalse(result[0,1]);self.assertTrue(result[1].all())
 def test_wall_does_not_exclude_itself_but_excludes_objects(self):
  from worldgs3.observed_detail_v2 import unambiguous_region
  r=np.ones((2,3),bool);objects=np.zeros_like(r);objects[0,0]=1
  result=unambiguous_region(r,'wall',objects,r)
  self.assertFalse(result[0,0]);self.assertTrue(result[1].all())

class ProjectionDemandTest(unittest.TestCase):
 def test_error_increases_density_demand_without_dropping_unseen_faces(self):
  from worldgs3.adaptive_surface_v2 import aggregate_demand
  d=aggregate_demand([0,0,1,1],[.01,.01,.1,.1],3)
  self.assertGreater(d[1],d[0]);self.assertEqual(d[2],1.)
 def test_zero_error_is_finite_uniform_demand(self):
  from worldgs3.adaptive_surface_v2 import aggregate_demand
  d=aggregate_demand([0,1],[0.,0.],3)
  np.testing.assert_array_equal(d,np.ones(3))
