import unittest,copy
from worldgs.placement_constraints import capture,resolve,bottom_y
class PlacementConstraintTest(unittest.TestCase):
 def plan(self,objects):return dict(room=dict(size=[6,3,6]),objects=objects)
 def obj(self,id,height,support='floor',**kw):return dict(id=id,label='unclassified shape',dimensions=[.4,height,.4],support=support,**kw)
 def test_parent_contact_survives_parent_dimension_update(self):
  p=self.plan([self.obj('base',.9),self.obj('child',.6,'base',mount_bottom_height=.9)])
  resolve(p);self.assertEqual(p['objects'][1]['support_fraction'],1)
  p['objects'][0]['dimensions'][1]=.7246406588219588;resolve(p)
  self.assertAlmostEqual(p['objects'][1]['bottom_y'],1.5-.7246406588219588)
  self.assertEqual(p['objects'][1]['mount_bottom_height'],.9)
 def test_ceiling_contact_survives_own_dimension_update(self):
  p=self.plan([self.obj('arbitrary',1.2,mount_bottom_height=1.8)]);resolve(p)
  p['objects'][0]['dimensions'][1]=1.3275364439452249;resolve(p)
  self.assertAlmostEqual(p['objects'][0]['bottom_y']-p['objects'][0]['dimensions'][1],-1.5)
  self.assertEqual(p['objects'][0]['mount_bottom_height'],1.8)
 def test_no_reanchoring_to_make_unknown_height_fit(self):
  p=self.plan([self.obj('unknown',.5,mount_bottom_height=1.8)]);capture(p)
  p['objects'][0]['dimensions'][1]=2;resolve(p)
  self.assertEqual(p['objects'][0]['placement_spec']['basis'],'absolute_height')
  self.assertAlmostEqual(p['objects'][0]['bottom_y'],-.3)
 def test_prompt_numeric_is_not_overridden(self):
  p=self.plan([self.obj('fixed',1.2,mount_bottom_height=1.8,mount_height_locked=True,height_requirement_quote='bottom at 1.8 meters')]);p['prompt']='Object bottom at 1.8 meters.'
  capture(p);p['objects'][0]['dimensions'][1]=1.4;resolve(p)
  self.assertEqual(p['objects'][0]['placement_spec']['basis'],'absolute_height');self.assertAlmostEqual(p['objects'][0]['bottom_y'],-.3)
 def test_unverified_fixed_height_is_rejected(self):
  p=self.plan([self.obj('fake',1,mount_bottom_height=1,mount_height_locked=True,height_requirement_quote='made up 1 meter')])
  with self.assertRaises(ValueError):capture(p)
 def test_support_levels_are_recomputed_not_reshaped(self):
  p=self.plan([self.obj('base',2),self.obj('a',.1,'base',support_fraction=.25),self.obj('b',.2,'a')]);capture(p)
  p['objects'][0]['dimensions'][1]=3;before=copy.deepcopy([o['dimensions'] for o in p['objects']]);resolve(p)
  self.assertAlmostEqual(p['objects'][1]['bottom_y'],.75);self.assertAlmostEqual(p['objects'][2]['bottom_y'],.65)
  self.assertEqual(before,[o['dimensions'] for o in p['objects']])
 def test_optimization_overrides_do_not_mutate_input(self):
  p=self.plan([self.obj('any',1.2,mount_bottom_height=1.8)]);capture(p);before=copy.deepcopy(p)
  self.assertAlmostEqual(bottom_y(p,p['objects'][0],{'any':2}),.5);self.assertEqual(p,before)
 def test_floor_contact_unchanged_for_arbitrary_names(self):
  p=self.plan([self.obj('thing',1)]);resolve(p);p['objects'][0]['dimensions'][1]=2;resolve(p);self.assertEqual(p['objects'][0]['bottom_y'],1.5)
