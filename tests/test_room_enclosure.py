import unittest
import numpy as np
from worldgs.room_enclosure import containment,screen_planes

class RoomEnclosureTest(unittest.TestCase):
 def plane(self,z):return dict(axis=2,side=1,intercept=z,noise=.03)
 def test_foreground_partition_cannot_be_back_wall(self):
  cloud=np.tile([0,0,4.],(100,1));region=np.tile([0,.4,3.],(40,1))
  audit=containment(self.plane(.7),cloud,{'item':region})
  self.assertFalse(audit['passed']);self.assertEqual(audit['contradictory_regions'],['item'])
 def test_far_boundary_retained_with_sparse_depth_outliers(self):
  cloud=np.tile([0,0,3.],(100,1));cloud[:2,2]=15
  self.assertTrue(containment(self.plane(5),cloud)['passed'])
 def test_small_object_not_hidden_by_background_pixel_majority(self):
  cloud=np.tile([0,0,.5],(1000,1));region=np.tile([0,0,4.],(40,1))
  self.assertFalse(containment(self.plane(1),cloud,{'small':region})['passed'])
 def test_rule_is_independent_of_scale_room_type_and_side(self):
  for scale in [.1,1.,10.]:
   for axis,side in [(0,-1),(0,1),(2,1)]:
    p=dict(axis=axis,side=side,intercept=side*scale,noise=.01*scale)
    points=np.zeros((50,3));points[:,axis]=side*2*scale
    self.assertFalse(containment(p,points)['passed'])
 def test_alternative_valid_candidate_survives(self):
  cloud=np.tile([0,0,4.],(100,1));accepted,audit=screen_planes([self.plane(.7),self.plane(6)],cloud)
  self.assertEqual(len(accepted),1);self.assertEqual(accepted[0]['intercept'],6)
 def test_invalid_depth_does_not_supply_false_evidence(self):
  cloud=np.array([[0,0,.3],[np.nan,0,10.]])
  self.assertTrue(containment(self.plane(1),cloud)['passed'])


class OpeningEvidenceTest(unittest.TestCase):
 def test_window_exterior_is_not_a_room_boundary_witness(self):
  import json,tempfile,copy
  from pathlib import Path
  from PIL import Image
  from test_room_support_joint import RoomCalibrationTest
  from worldgs.room_calibration import prepare
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);plan,_=RoomCalibrationTest().make_room(folder);original=copy.deepcopy(plan)
   with np.load(folder/'front_pointmap.npz') as data:values={k:data[k] for k in data.files}
   window=np.zeros(values['mask'].shape,bool);window[20:44,20:44]=True
   Image.fromarray(np.uint8(window)*255).save(folder/'planning/window.png')
   path=folder/'planning/visible_grounding.json';detections=json.loads(path.read_text());detections['detections'].append(dict(label='window',mask_path='window.png'));path.write_text(json.dumps(detections))
   baseline=prepare(plan,folder);back=next(p for p in baseline['planes'] if p['axis']==2)
   values['points'][window]*=4;values['depth'][window]*=4
   np.savez(folder/'front_pointmap.npz',**values)
   report=prepare(original,folder);actual=next(p for p in report['planes'] if p['axis']==2)
   self.assertAlmostEqual(actual['intercept'],back['intercept'],delta=.01)
