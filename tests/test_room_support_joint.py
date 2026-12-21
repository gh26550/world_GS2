import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np,trimesh
from PIL import Image
from worldgs.geometry import intrinsics
from worldgs.room_calibration import prepare,camera_pose,geometric_residuals
from worldgs.support_reassessment import reassess,SourceAgreement
from worldgs.mesh_scene import MeshRenderer

class RoomCalibrationTest(unittest.TestCase):
 def make_room(self,folder):
  size=64;K=intrinsics(size,90);pose=camera_pose([.2,.2,-2.1],.08,.12);yy,xx=np.indices((size,size));rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(K).T;directions=rays@pose[:3,:3].T;eye=pose[:3,3];distance=np.full((size,size),np.inf);label=np.full((size,size),-1)
  dims=[4,3,5];surfaces=[(0,-1),(0,1),(1,-1),(1,1),(2,-1),(2,1)]
  for i,(axis,side) in enumerate(surfaces):
   t=(side*dims[axis]/2-eye[axis])/directions[:,:,axis];points=eye+directions*t[:,:,None];inside=(np.abs(points)<=np.array(dims)/2+1e-6).all(-1);take=(t>0)&inside&(t<distance);distance[take]=t[take];label[take]=i
  points=rays*distance[:,:,None]*.5;valid=np.isfinite(distance);np.savez(folder/'front_pointmap.npz',points=points,depth=distance*.5,mask=valid,intrinsics=K/np.array([[size,size,size],[size,size,size],[1,1,1]]))
  (folder/'planning').mkdir();detections=[]
  for i,(axis,side) in enumerate(surfaces):
   if axis==0 or axis==2 and side==1 or axis==1 and side==-1:
    name='ceiling' if axis==1 else 'wall';path=f'{i}.png';Image.fromarray(np.uint8(label==i)*255).save(folder/'planning'/path);detections.append(dict(label=name,mask_path=path))
  (folder/'planning/visible_grounding.json').write_text(json.dumps(dict(detections=detections)))
  return dict(room=dict(size=[6,3,6]),objects=[]),dims
 def test_room_dimensions_come_from_planes_not_furniture_spread(self):
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);plan,dims=self.make_room(folder);report=prepare(plan,folder)
   self.assertTrue(report['active']);self.assertFalse(report['occupancy_regularizer']);np.testing.assert_allclose(plan['room']['size'][:2],dims[:2],atol=.25);self.assertAlmostEqual(plan['room']['size'][2],dims[2]-.05,delta=.3);self.assertAlmostEqual(report['initial_yaw'],.12,delta=.07)
 def test_geometry_can_supply_walls_missing_from_detection_list(self):
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);plan,dims=self.make_room(folder);(folder/'planning/visible_grounding.json').write_text(json.dumps(dict(detections=[])));report=prepare(plan,folder);self.assertTrue(report['active']);self.assertTrue(any(p['evidence_source']=='unmasked_vertical_depth_plane' for p in report['planes']))
 def test_explicit_room_dimensions_are_retained(self):
  with tempfile.TemporaryDirectory() as t:
   plan,_=self.make_room(Path(t));plan['room_size_input_explicit']=True;report=prepare(plan,Path(t));self.assertFalse(report['active']);self.assertEqual(plan['room']['size'],[6,3,6])
 def test_missing_geometry_does_not_invent_new_room(self):
  with tempfile.TemporaryDirectory() as t:
   p=dict(room=dict(size=[6,3,6]),objects=[]);report=prepare(p,Path(t));self.assertTrue(report['active']);self.assertEqual(report['confidence'],'prior_only');self.assertEqual(p['room']['size'],[6,3,6])

class SupportReassessmentTest(unittest.TestCase):
 def scene(self,folder):
  parent=trimesh.creation.box(extents=[1,.2,1]);parent.apply_translation([0,.6,2]);child=trimesh.creation.box(extents=[.2,.2,.2]);child.apply_translation([0,.4,2]);meshes=dict(base=parent,item=child)
  p=dict(room=dict(size=[6,3,6]),objects=[dict(id='base',label='base',support='floor',position=[0,2],yaw=0,dimensions=[1,.2,1],evidence='inferred'),dict(id='item',label='item',support='floor',position=[0,2],yaw=0,dimensions=[.2,.2,.2],evidence='front',source_box=[.4,.4,.6,.6],support_observation=dict(decision='image_anchor',rejected_parent='base',selected=dict(parent_object='base',state='resting_on',confidence='observed',evidence='Visible base rests on the support'),candidates=[dict(parent='base',state='resting_on',confidence='observed',evidence='Visible base rests on the support')],mandatory=False))],reference_image_size=[32,32],reference_intrinsics=intrinsics(32).tolist(),front_alignment=dict(camera_to_world=np.eye(4).tolist()))
  parts=[parent,child];owners=np.repeat(np.arange(2),[len(m.faces) for m in parts]);faces=MeshRenderer(trimesh.util.concatenate(parts),[dict(name=k,material='generated_asset') for k in meshes],owners).render(intrinsics(32),np.eye(4),32)['faces'];valid=faces>=0;mask=np.zeros_like(faces,dtype=bool);mask[valid]=owners[faces[valid]]==1
  assets=folder/'assets/item';assets.mkdir(parents=True);Image.fromarray(np.uint8(mask)*255).save(assets/'full_scene_mask.png');Image.new('RGB',(32,32)).save(folder/'source_front.png')
  return p,meshes
 def test_existing_support_is_reassessed_without_shape_or_camera_change(self):
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);p,m=self.scene(folder);m['item'].apply_translation([0,-.08,0]);camera=copy.deepcopy(p['front_alignment']);lengths=m['item'].edges_unique_length.copy();report=reassess(p,m,{},folder,budget_seconds=10)
   self.assertIn('item',report['resolved']);self.assertEqual(p['objects'][1]['support'],'base');self.assertAlmostEqual(m['item'].bounds[1,1],m['base'].bounds[0,1]);self.assertGreaterEqual(report['source_aggregate_after'],report['source_aggregate_before']);np.testing.assert_allclose(lengths,m['item'].edges_unique_length);self.assertEqual(p['front_alignment'],camera)
 def test_no_budget_does_not_force_support(self):
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);p,m=self.scene(folder);before=m['item'].vertices.copy();report=reassess(p,m,{},folder,budget_seconds=0);self.assertEqual(report['remaining'],['item']);np.testing.assert_array_equal(before,m['item'].vertices)

class PlacementStageTest(unittest.TestCase):
 def test_precontact_footprint_can_defer_without_disabling_room_checks(self):
  from worldgs.semantic_plan import validate_plan
  parent=dict(id='base',label='base',description='base',support='floor',yaw=0,dimensions=[1,.5,1],position=[0,1])
  child=dict(id='item',label='item',description='overhanging top with smaller contact base',support='base',yaw=0,dimensions=[1.2,.2,1.2],position=[0,1])
  plan=dict(style='test',room=dict(size=[6,3,6],floor='tile',walls='plaster',ceiling='plaster'),objects=[parent,child],requirements=[dict(text='base and item',object_ids=['base','item'])],relations=[],lighting=dict(power=1000,color=[1,1,1]),assumptions=[],unsupported=[])
  with self.assertRaisesRegex(ValueError,'footprint outside support'):validate_plan(plan,check_overlap=False)
  validate_plan(plan,check_overlap=False,check_support_footprint=False)
  parent['position']=[5,1]
  with self.assertRaisesRegex(ValueError,'outside room'):validate_plan(plan,check_overlap=False,check_support_footprint=False)
