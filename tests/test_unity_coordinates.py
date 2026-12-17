import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from worldgs.ply import FULL_FIELDS
from worldgs3.unity_export import C,convert_values,camera_record

class UnityCoordinatesTest(unittest.TestCase):
 def test_covariance_and_roundtrip(self):
  rng=np.random.default_rng(24);a=rng.normal(size=(50,len(FULL_FIELDS)))
  q=Rotation.random(50,random_state=rng).as_quat();wxyz=q[:,[3,0,1,2]]
  ids=[FULL_FIELDS.index('rot_'+str(i)) for i in range(4)];a[:,ids]=wxyz
  b=convert_values(a,FULL_FIELDS);self.assertTrue(np.array_equal(convert_values(b,FULL_FIELDS),a))
  r=Rotation.from_quat(q).as_matrix();rb=Rotation.from_quat(b[:,ids][:,[1,2,3,0]]).as_matrix()
  scale=np.exp(rng.normal(size=(50,3)))
  cov=(r*scale[:,None,:]**2)@r.transpose(0,2,1)
  covb=(rb*scale[:,None,:]**2)@rb.transpose(0,2,1)
  np.testing.assert_allclose(covb,C@cov@C,atol=1e-12)
 def test_asymmetric_offcenter_projection(self):
  rng=np.random.default_rng(33)
  for _ in range(40):
   pose=np.eye(4);pose[:3,:3]=Rotation.random(random_state=rng).as_matrix();pose[:3,3]=rng.normal(size=3)
   K=np.array([[432.,0,241.],[0,421.,139.],[0,0,1.]])
   rec=camera_record(dict(id='test',transform_matrix=pose.tolist(),K=K.tolist()))
   ru=Rotation.from_quat(rec['rotation_xyzw']).as_matrix()
   local=rng.normal(size=(30,3));local[:,2]=rng.uniform(.5,10,30)
   world=local@pose[:3,:3].T+pose[:3,3]
   unitylocal=(world@C-np.array(rec['position']))@ru
   expected=local@K.T;expected=expected[:,:2]/expected[:,2:]
   actual=np.column_stack([432*unitylocal[:,0]/unitylocal[:,2]+241,-421*unitylocal[:,1]/unitylocal[:,2]+139])
   np.testing.assert_allclose(actual,expected,atol=1e-9)
 def test_sh_reflection(self):
  a=np.ones((1,len(FULL_FIELDS)));b=convert_values(a,FULL_FIELDS)
  for channel in range(3):
   for k in range(15):self.assertEqual(b[0,FULL_FIELDS.index('f_rest_'+str(channel*15+k))],-1 if k in [0,3,4,8,9,10] else 1)
