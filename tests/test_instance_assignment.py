import unittest
import numpy as np
from worldgs.instance_assignment import assign
class InstanceAssignmentTest(unittest.TestCase):
 def test_selects_alternative_instead_of_posthoc_conflict_failure(self):
  a=np.zeros((10,20),bool);a[:,:8]=True
  duplicate=a.copy();b=np.zeros_like(a);b[:,12:]=True
  selected,report=assign(np.array([[.99,.96,.1],[.95,.97,.90]]),[a,duplicate,b])
  self.assertEqual(selected,{0:0,1:2});self.assertTrue(report['conflicts'])
 def test_real_conflict_still_rejected(self):
  a=np.ones((10,10),bool)
  with self.assertRaises(RuntimeError):assign(np.array([[.9,.8],[.85,.9]]),[a,a.copy()])
 def test_quality_gate_not_relaxed(self):
  a=np.ones((10,10),bool)
  with self.assertRaises(RuntimeError):assign(np.array([[.44]]),[a])
