import copy,unittest
from worldgs.image_plan_stage import mark_image_plan,validate_image_plan
from worldgs.semantic_plan import validate_plan

class ImagePlanStageTest(unittest.TestCase):
 def scene(self):
  return dict(style='test',room=dict(size=[6,3,6],floor='wood',walls='plaster',ceiling='plaster'),objects=[dict(id='item_'+str(i),label='synthetic',description='source-image entity',support='floor',position=[0,1],dimensions=[.5,.8,.5],yaw=0) for i in range(2)],requirements=[dict(text='two entities',object_ids=['item_0','item_1'])],relations=[],lighting=dict(power=1000,color=[1,1,1]),assumptions=[],unsupported=[])
 def test_overlap_does_not_reject_unfitted_image_prior(self):
  p=self.scene();before=[(o['id'],o['position'][:],o['dimensions'][:],o['yaw']) for o in p['objects']]
  with self.assertRaisesRegex(ValueError,'collision'):validate_plan(p)
  report=mark_image_plan(p);self.assertFalse(report['placement_solved']);self.assertEqual([(o['id'],o['position'],o['dimensions'],o['yaw']) for o in p['objects']],before)
  with self.assertRaisesRegex(ValueError,'collision'):validate_plan(p)
 def test_bad_numbers_still_rejected(self):
  p=self.scene();p['objects'][0]['dimensions'][0]=float('nan')
  with self.assertRaisesRegex(ValueError,'Invalid geometry'):mark_image_plan(p)
 def test_duplicate_ids_still_rejected(self):
  p=self.scene();p['objects'][1]['id']='item_0'
  with self.assertRaises(ValueError):mark_image_plan(p)
 def test_postfit_and_nonimage_checks_remain_strict(self):
  p=self.scene()
  with self.assertRaisesRegex(ValueError,'collision'):validate_image_plan(p)
  mark_image_plan(p);p['image_layout_stage']='mesh_reprojection_complete'
  with self.assertRaisesRegex(ValueError,'collision'):validate_image_plan(p)
