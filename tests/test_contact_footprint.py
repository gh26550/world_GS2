import unittest
import trimesh
from worldgs.learned_scene import contact_height
class ContactFootprintTest(unittest.TestCase):
 def test_overhanging_shade_is_not_the_contact_base(self):
  table=trimesh.creation.box(extents=[1,.1,1])
  base=trimesh.creation.box(extents=[.2,.1,.2]);base.apply_translation([0,0,0])
  shade=trimesh.creation.box(extents=[1.5,.2,1.5]);shade.apply_translation([0,-.7,0])
  self.assertAlmostEqual(contact_height(table,trimesh.util.concatenate([base,shade])),-.05)
 def test_actual_unsupported_base_still_fails(self):
  table=trimesh.creation.box(extents=[1,.1,1])
  child=trimesh.creation.box(extents=[.2,.2,.2]);child.apply_translation([2,0,0])
  with self.assertRaisesRegex(ValueError,'not supported'):contact_height(table,child)

 def test_local_placement_repairs_edge_overhang(self):
  from worldgs.learned_scene import settle_supported_accessory
  table=trimesh.creation.box(extents=[1,.1,1])
  child=trimesh.creation.box(extents=[.2,.2,.2]);child.apply_translation([.48,0,0])
  height,shift=settle_supported_accessory(table,child)
  self.assertLess(shift[0],0)
  self.assertAlmostEqual(height,-.05)

 def test_projected_mask_loss_detects_small_displacement(self):
  import numpy as np
  from worldgs.learned_scene import accessory_mask_error
  from worldgs.front_alignment import projection
  from worldgs.mesh_scene import MeshRenderer
  mesh=trimesh.creation.box(extents=[.2,.2,.2]);mesh.apply_translation([0,0,2])
  K=np.array([[100.,0,32],[0,100.,32],[0,0,1.]])
  pose=np.eye(4);size=np.array([64,64])
  target=MeshRenderer(mesh,[dict(material='generated_asset')],np.zeros(len(mesh.faces),int)).render(K,pose,64)['faces']>=0
  box=projection(mesh.vertices,K,pose,size)[0]
  self.assertEqual(accessory_mask_error(mesh,box,box,target,K,pose,size),0.)
  moved=mesh.copy();moved.apply_translation([.1,0,0])
  shifted=projection(moved.vertices,K,pose,size)[0]
  self.assertGreater(accessory_mask_error(moved,shifted,box,target,K,pose,size),.2)
