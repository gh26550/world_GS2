import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np,trimesh
from PIL import Image
from worldgs.layout_observability import policy,log_size_bounds,dimension_residuals
from worldgs.room_calibration import prepare,camera_pose
from worldgs.front_alignment import fit_front
from worldgs.geometry import intrinsics
from worldgs.mesh_scene import MeshRenderer

class ObservabilityTest(unittest.TestCase):
 def report(self,planes=None):
  return dict(active=True,estimated_size=[6,3,6],planes=planes or [],floor=dict(distance=1,pitch=0),ceiling_points_camera=[],initial_yaw=.1,initial_camera_x=.2)
 def plane(self,axis,side):return dict(axis=axis,side=side,noise=.03,confidence=.9)
 def test_one_side_cannot_define_room_width(self):
  r=self.report([self.plane(0,-1),self.plane(2,1)]);p=policy(r);lo,hi=log_size_bounds(r)
  self.assertFalse(p['axes'][0]['observable']);self.assertLess(hi[0]-lo[0],1e-6);self.assertTrue(p['axes'][2]['observable']);self.assertFalse(p['center_target']);self.assertFalse(p['occupancy_target'])
 def test_opposing_sides_enable_width_but_not_hidden_height(self):
  r=self.report([self.plane(0,-1),self.plane(0,1),self.plane(2,1)]);p=policy(r);lo,hi=log_size_bounds(r)
  self.assertTrue(p['axes'][0]['observable']);self.assertGreater(hi[0]-lo[0],.1);self.assertLess(hi[1]-lo[1],1e-6);self.assertTrue(all(np.isfinite(dimension_residuals(r,[6,3,6]))))
 def test_no_walls_retains_priors_without_free_camera_rotation(self):
  r=self.report();p=policy(r);lo,hi=log_size_bounds(r);self.assertTrue(np.all(hi-lo<1e-6));self.assertLess(p['camera_yaw_radius'],1e-6);self.assertLess(p['camera_x_radius'],1e-6)
 def test_less_evidence_never_widens_unknown_axis_search(self):
  for width in [3.,5.,9.]:
   full=self.report([self.plane(0,-1),self.plane(0,1)]);full['estimated_size'][0]=width;partial=copy.deepcopy(full);partial['planes'].pop();lo,hi=log_size_bounds(partial);self.assertAlmostEqual(np.exp(hi[0]),width,places=5)

class PriorOnlyFitTest(unittest.TestCase):
 def test_source_layout_is_fit_without_expanding_unobserved_room(self):
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);size=96;K=intrinsics(size,75);room=[5.,3.,6.];pose=camera_pose([0,.2,-2.65],0,0)
   normalized=[trimesh.creation.box(extents=[.65,.8,.5]),trimesh.creation.box(extents=[.55,1.0,.5])]
   objects=[];parts=[]
   for i,(mesh,x,z) in enumerate(zip(normalized,[-1.1,-.25],[.4,.8])):
    obj=dict(id=f'item_{i}',label='generic geometry',description='synthetic source object',support='floor',evidence='front',yaw=0.,position=[x,z],dimensions=mesh.extents.tolist(),placement_spec=dict(basis='floor_contact',parent='floor',numeric_locked=False))
    placed=mesh.copy();placed.apply_translation([x,1.5-placed.bounds[1,1],z]);parts.append(placed);objects.append(obj)
   owners=np.repeat(np.arange(2),[len(m.faces) for m in parts]);faces=MeshRenderer(trimesh.util.concatenate(parts),[dict(name=o['id'],material='generated_asset') for o in objects],owners).render(K,pose,size)['faces'];valid=faces>=0
   for i,obj in enumerate(objects):
    mask=np.zeros(faces.shape,bool);mask[valid]=owners[faces[valid]]==i;asset=folder/'assets'/obj['id'];asset.mkdir(parents=True);Image.fromarray(mask.astype('uint8')*255).save(asset/'full_scene_mask.png')
   Image.new('RGB',(size,size)).save(folder/'source_front.png');plan=dict(room=dict(size=room.copy()),objects=objects,relations=[])
   prepare(plan,folder);self.assertEqual(plan['joint_room_calibration']['confidence'],'prior_only')
   # Start with imperfect positions, preserving neither spacing nor centering by fiat.
   objects[0]['position']=[-.8,.65];objects[1]['position']=[-.5,1.05]
   fit_front(plan,normalized,folder,max_nfev=45)
   np.testing.assert_allclose(plan['room']['size'],room,atol=1e-5)
   actual=np.array(plan['front_alignment']['camera_to_world']);self.assertAlmostEqual(actual[1,3],plan['room']['size'][1]/2-1.3);self.assertAlmostEqual(actual[2,3],-plan['room']['size'][2]/2+.35)
   self.assertGreater(plan['front_alignment']['mean_box_iou_after'],.85)
   self.assertLess(plan['objects'][0]['position'][0],plan['objects'][1]['position'][0])
   self.assertLess(plan['objects'][1]['position'][0],-.1)
   self.assertEqual(len(plan['objects']),2)

class PartialImageEvidenceTest(unittest.TestCase):
 def test_one_visible_wall_sets_camera_offset_not_an_extra_room_width(self):
  from test_room_support_joint import RoomCalibrationTest
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);plan,_=RoomCalibrationTest().make_room(folder)
   with np.load(folder/'front_pointmap.npz') as loaded:data={k:loaded[k] for k in loaded.files}
   right=np.asarray(Image.open(folder/'planning/1.png'))>127;data['mask']=data['mask']&~right
   np.savez(folder/'front_pointmap.npz',**data);report=prepare(plan,folder)
   self.assertFalse(report['observability']['axes'][0]['observable']);self.assertAlmostEqual(plan['room']['size'][0],6.)
   left=next(p for p in report['planes'] if p['axis']==0 and p['side']==-1)
   self.assertAlmostEqual(report['initial_camera_x'],-3-left['intercept'])
 def test_missing_floor_uses_prior_only_instead_of_free_joint_expansion(self):
  from test_room_support_joint import RoomCalibrationTest
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);plan,_=RoomCalibrationTest().make_room(folder)
   with np.load(folder/'front_pointmap.npz') as loaded:data={k:loaded[k] for k in loaded.files}
   data['mask']=np.zeros_like(data['mask'],dtype=bool);np.savez(folder/'front_pointmap.npz',**data)
   report=prepare(plan,folder);self.assertEqual(report['confidence'],'prior_only');self.assertEqual(plan['room']['size'],[6,3,6]);self.assertTrue(all(not a['observable'] for a in report['observability']['axes']))
