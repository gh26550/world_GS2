import unittest
import numpy as np
import torch
from worldgs3.policy import geometric_support,rgb_objective,fixed_digest,POLICY
class AppearancePolicyTest(unittest.TestCase):
 def test_real_black_is_supervised_and_invalid_geometry_is_not(self):
  hit=dict(faces=np.array([[0,0,-1,0]]),depth=np.array([[1,1,2,np.nan]]))
  mask=geometric_support(hit);self.assertEqual(mask.tolist(),[[True,True,False,False]])
  pred=torch.ones(1,4,3,requires_grad=True);loss=rgb_objective(pred,torch.zeros_like(pred),torch.as_tensor(mask));loss.backward()
  self.assertTrue((pred.grad[0,:2]>0).all());self.assertTrue((pred.grad[0,2:]==0).all())
 def test_invalid_pixels_do_not_dilute_loss(self):
  pred=torch.tensor([[[1.,1.,1.],[0.,0.,0.]]]);mask=torch.tensor([[True,False]])
  self.assertEqual(float(rgb_objective(pred,torch.zeros_like(pred),mask)),1.)
 def test_no_hidden_reference_or_teacher_bias(self):
  self.assertEqual(POLICY['teacher_weight'],POLICY['reference_weight']);self.assertFalse(POLICY['confidence_gate']);self.assertEqual(POLICY['surface_smoothness'],0.)
 def test_fixed_geometry_digest_detects_change(self):
  a={'means':np.zeros((2,3),np.float32)};b={'means':a['means'].copy()};b['means'][0,0]=.01
  self.assertNotEqual(fixed_digest(a),fixed_digest(b))
class SurfaceSamplingTest(unittest.TestCase):
 def test_mesh_is_preserved_and_budget_is_explicit(self):
  import trimesh
  from worldgs3.sampling import sample
  mesh=trimesh.creation.box();before=mesh.vertices.copy();owners=np.arange(len(mesh.faces),dtype=np.int32)%2
  fixed,colors,report=sample(mesh,owners,spacing=.1,max_points=100,seed=2)
  self.assertEqual(len(fixed['means']),100);self.assertTrue(np.array_equal(mesh.vertices,before));self.assertEqual(set(fixed['component_ids']),{0,1})
  self.assertTrue(np.isfinite(fixed['scales']).all());self.assertTrue((fixed['scales']>0).all())
 def test_zero_budget_uses_surface_density(self):
  import trimesh
  from worldgs3.sampling import sample
  mesh=trimesh.creation.box();owners=np.zeros(len(mesh.faces),np.int32)
  fixed,_,_=sample(mesh,owners,spacing=.2,max_points=0)
  self.assertEqual(len(fixed['means']),150)
if __name__=='__main__':unittest.main()
