import unittest
import numpy as np
from worldgs.layout_solver import solve_positions
class SupportPackingTest(unittest.TestCase):
 def solve(self,parent_width):
  objs=[dict(id='stand',support='floor'),dict(id='plant',support='stand'),dict(id='pot',support='stand')]
  half=np.array([[parent_width/2,parent_width/2],[.15,.15],[.125,.125]])
  return solve_positions(np.zeros((3,2)),-np.ones((3,2))*2,np.ones((3,2))*2,half,np.array([[1,1.45],[.1,1],[.75,1]]),objs,[],np.array([10,0,10]))
 def test_impossible_siblings_report_specific_pair(self):
  with self.assertRaisesRegex(ValueError,'pot and plant.*stand'):self.solve(.4)
 def test_distinct_objects_fit_on_large_support(self):
  result=self.solve(1.2);self.assertEqual(result.shape,(3,2))
