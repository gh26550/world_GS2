import unittest
import numpy as np,trimesh
from worldgs.multicontact_grounding import contacts,align_normals,plane_gaps

def table():
 parts=[trimesh.creation.box([1.4,.08,1.1]).apply_translation([0,-.8,0])]
 for x in [-.6,.6]:
  for z in [-.45,.45]:parts.append(trimesh.creation.box([.08,.8,.08]).apply_translation([x,-.4,z]))
 return trimesh.util.concatenate(parts)

class MultiContactGroundingTest(unittest.TestCase):
 def test_tilted_four_supports_level_without_mesh_warp(self):
  m=table();R=trimesh.transformations.euler_matrix(.12,0,.04);m.apply_transform(R);m.apply_translation([0,1.5-m.bounds[1,1],0]);c=contacts(m)
  self.assertTrue(c['confident']);self.assertGreater(max(plane_gaps(c,[0,1,0],1.5)),.08)
  lengths=m.edges_unique_length.copy();T=np.eye(4);T[:3,:3]=align_normals(c['normal'],[0,1,0]);m.apply_transform(T);m.apply_translation([0,1.5-m.bounds[1,1],0]);after=contacts(m)
  self.assertLess(max(abs(np.asarray(plane_gaps(after,[0,1,0],1.5)))),.008)
  np.testing.assert_allclose(lengths,m.edges_unique_length,atol=1e-8)
 def test_same_source_transform_preserves_relative_metric(self):
  n=np.array([.02,.98,.16]);R=align_normals(n,[0,1,0]);np.testing.assert_allclose(R@(n/np.linalg.norm(n)),[0,1,0],atol=1e-10);np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-10)
  points=np.random.default_rng(0).normal(size=(10,3));np.testing.assert_allclose(np.linalg.norm(np.diff(points,axis=0),axis=1),np.linalg.norm(np.diff(points@R.T,axis=0),axis=1))
 def test_gravity_is_applied_in_camera_frame_before_view_yaw(self):
  normal=np.array([.01,.98,.15]);normal/=np.linalg.norm(normal);level=align_normals(normal,[0,1,0])
  for yaw in [-2.,0.,1.5]:
   R=trimesh.transformations.rotation_matrix(yaw,[0,1,0])[:3,:3]
   np.testing.assert_allclose(R@level@normal,[0,1,0],atol=1e-10)
 def test_non_coplanar_bottoms_are_not_forced_to_pass(self):
  parts=[]
  for i,(x,z) in enumerate([(-.6,-.45),(-.6,.45),(.6,-.45),(.6,.45)]):parts.append(trimesh.creation.box([.08,.8,.08]).apply_translation([x,-.4+(.08 if i==0 else 0),z]))
  c=contacts(trimesh.util.concatenate(parts));self.assertFalse(c['confident']);self.assertEqual(c['reason'],'noncoplanar_or_ambiguous_base')
 def test_continuous_flat_base_supported(self):
  c=contacts(trimesh.creation.box([1,.4,1]));self.assertTrue(c['confident']);self.assertEqual(c['method'],'downward_surface_patches')
 def test_unknown_attachment_not_dragged_with_support_hypothesis(self):
  from worldgs.multicontact_grounding import support_group
  objects={'base':dict(support='floor',placement_spec=dict(basis='floor_contact')),'known':dict(support='base',placement_spec=dict(basis='support_surface')),'unknown':dict(support='base',placement_spec=dict(basis='image_anchor'))}
  self.assertEqual(support_group(objects,'base'),{'base','known'})
 def test_layout_guard_rejects_source_position_shift(self):
  from worldgs.multicontact_grounding import Observation
  from scipy.ndimage import binary_erosion,binary_dilation
  o=Observation.__new__(Observation);o.names=['a'];o.uncertainty=2.;target=np.zeros((80,80),bool);target[20:60,20:60]=1;o.targets={'a':target}
  def frame(shift):
   owner=np.full((80,80),-1);owner[20:60,20+shift:60+shift]=0
   mask=owner==0;iou=float((mask&target).sum()/(mask|target).sum())
   return dict(owner=owner,metrics={'a':dict(iou=iou,center_error=abs(shift),box_error=abs(shift)/2,iou_uncertainty=.08)})
  self.assertTrue(o.guard(frame(0),frame(1))[0]);self.assertFalse(o.guard(frame(0),frame(15))[0])
