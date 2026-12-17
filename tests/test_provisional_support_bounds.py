import unittest,copy
from worldgs.semantic_plan import validate_plan
class ProvisionalSupportBoundsTest(unittest.TestCase):
 def fixture(self):
  return dict(style='test',room=dict(size=[6,3,6],floor='tile',walls='paint',ceiling='paint'),objects=[dict(id='base',label='table',description='base',support='floor',dimensions=[1,1,1],position=[0,2],yaw=0),dict(id='child',label='part',description='child',support='base',dimensions=[.1,3,.1],position=[0,2],yaw=0)],requirements=[dict(text='objects',object_ids=['base','child'])],relations=[],lighting=dict(power=100,color=[1,1,1]),assumptions=[],unsupported=[])
 def test_only_supported_provisional_bounds_are_deferred(self):
  p=self.fixture()
  with self.assertRaisesRegex(ValueError,'Object outside room'):validate_plan(copy.deepcopy(p),check_overlap=False,check_support_footprint=False)
  validate_plan(p,check_overlap=False,check_support_footprint=False,defer_supported_placement=True)
 def test_root_outside_still_rejected(self):
  p=self.fixture();p['objects'][0]['position']=[10,0]
  with self.assertRaisesRegex(ValueError,'Object outside room'):validate_plan(p,check_overlap=False,check_support_footprint=False,defer_supported_placement=True)
 def test_invalid_child_geometry_still_rejected(self):
  p=self.fixture();p['objects'][1]['dimensions']=[-1,3,.1]
  with self.assertRaisesRegex(ValueError,'Invalid geometry'):validate_plan(p,check_overlap=False,check_support_footprint=False,defer_supported_placement=True)
