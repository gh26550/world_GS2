import unittest
from unittest.mock import patch
import numpy as np
from worldgs.reference_cameras import dense_camera_plan
from worldgs.object_cameras import object_camera_plan

def frame(i):
 pose=np.eye(4);pose[0,3]=i*.2
 return dict(id='context_'+str(i),transform_matrix=pose.tolist(),camera_kind='bootstrap')

class CameraShortfallTest(unittest.TestCase):
 def test_dense_partial_is_explicit_and_strict_remains_default(self):
  shapes=[dict(min=[-3,-1,-.48],max=[3,1,.48])]
  with patch('worldgs.reference_cameras.worldmesh_cameras',return_value=[frame(0)]):
   self.assertEqual(len(dense_camera_plan(shapes,64,96,allow_partial=True)),1)
   with self.assertRaisesRegex(ValueError,'Only 1'):dense_camera_plan(shapes,64,96)
 def test_context_shortage_still_reaches_expansion(self):
  layout=dict(shapes=[dict(min=[-3,-1,-.48],max=[3,1,.48])],components=[])
  diagnostics={}
  with patch('worldgs.object_cameras.dense_camera_plan',return_value=[frame(0)]) as global_plan,patch('worldgs.camera_expansion.expansion_candidates',return_value=[frame(1),frame(2)]) as expansion:
   rows=object_camera_plan(layout,64,3,diagnostics=diagnostics)
  self.assertTrue(global_plan.call_args.kwargs['allow_partial']);self.assertEqual(len(rows),3)
  expansion.assert_called_once();self.assertEqual(diagnostics['context_available'],1)
  self.assertTrue(diagnostics['warnings'])
