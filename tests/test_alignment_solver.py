import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.sparse import eye
from worldgs.alignment_solver import solve,AlignmentBudgetExceeded,sparsity,robust_cost


class AlignmentSolverTest(unittest.TestCase):
 def problem(self):
  initial=np.zeros(12);target=np.linspace(.01,.12,12)
  objects=[dict(id=k,support='floor') for k in ['generic_a','generic_b']]
  observed=list(enumerate(objects));plan=dict(objects=objects)
  points=lambda j,x:np.array([[.2,.2,1.],[.4,.4,1.]])
  camera=lambda x:(np.eye(3),np.eye(4))
  return dict(residual=lambda x:x-target,initial=initial,lower=np.full(12,-1.),upper=np.full(12,1.),pattern=eye(12,format='csr'),observed=observed,plan=plan,points=points,camera=camera,targets=[np.array([.2,.2,.4,.4])]*2,size=[1,1],max_nfev=50,fingerprint='same synthetic full problem'),target

 def test_complete_checkpoint_reuses_identical_solution(self):
  with tempfile.TemporaryDirectory() as tmp:
   args,target=self.problem();result,trials,info=solve(folder=Path(tmp),**args)
   np.testing.assert_allclose(result.x,target,atol=1e-6);self.assertEqual(info['global_solves'],2);self.assertEqual(info['local_solves'],0)
   second,_,info2=solve(folder=Path(tmp),**args)
   np.testing.assert_array_equal(result.x,second.x);self.assertTrue(info2['resumed'])

 def test_budget_stops_without_quality_pass_and_resumes(self):
  with tempfile.TemporaryDirectory() as tmp:
   args,target=self.problem();folder=Path(tmp)
   with patch.dict('os.environ',WORLDGS_FRONT_FIT_SECONDS='0.00000001'):
    with self.assertRaises(AlignmentBudgetExceeded):solve(folder=folder,**args)
   self.assertTrue((folder/'alignment_solver_checkpoint.json').exists());self.assertFalse((folder/'alignment_solver_metrics.json').exists())
   with patch.dict('os.environ',WORLDGS_FRONT_FIT_SECONDS='30'):
    result,_,info=solve(folder=folder,**args)
   self.assertTrue(info['resumed']);np.testing.assert_allclose(result.x,target,atol=1e-6)

 def test_different_signature_does_not_reuse_saved_scene(self):
  with tempfile.TemporaryDirectory() as tmp:
   args,target=self.problem();solve(folder=Path(tmp),**args);args['fingerprint']='different source or mesh'
   _,_,info=solve(folder=Path(tmp),**args);self.assertFalse(info['resumed'])

 def test_shared_scale_and_original_relations_are_not_independent(self):
  objects=[dict(id=k,support='floor') for k in ['a','b']]
  p=dict(objects=objects,relations=[dict(relation='next_to',subject='a',object='b')])
  s=sparsity(p,list(enumerate(objects)),True,12,[None,None],0).toarray()
  self.assertEqual(s.shape,(30,17))
  # Initial three + two object blocks + room prior three = row24.
  self.assertTrue(s[24,6] and s[24,10]);self.assertTrue(s[25,6] and s[25,10])
  self.assertTrue(s[-1,4] and s[-1,8]);self.assertTrue(s[-1,12])

 def test_robust_cost_matches_scipy_soft_l1_definition(self):
  r=np.array([0.,.03,.3,3.]);expected=.5*np.sum(2*(np.sqrt(1+(r/.3)**2)-1))*.3**2
  self.assertAlmostEqual(robust_cost(r),expected)


if __name__=='__main__':unittest.main()
