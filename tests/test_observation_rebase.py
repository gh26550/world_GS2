import copy,tempfile,unittest
from pathlib import Path
import numpy as np,trimesh
from worldgs.geometry import intrinsics
from worldgs.room_calibration import camera_pose
from worldgs.observation_rebase import rebase
from worldgs.architecture_contract import require_architecture

class CommonFrameTest(unittest.TestCase):
 def scene(self,planes=True):
  pose=camera_pose([0,.2,-2],.05,-.1)
  objects=[dict(id='a',label='generic',description='first shape',support='floor',yaw=0,position=[-3,2],dimensions=[1,.7,.5]),dict(id='b',label='generic',description='second shape',support='floor',yaw=10,position=[-2,1],dimensions=[.6,.8,.5])]
  meshes=[trimesh.creation.box(extents=o['dimensions']) for o in objects]
  report=dict(active=True,original_size=[6,3,6],estimated_size=[6,3,6],planes=[dict(axis=0,side=-1,noise=.03,confidence=1),dict(axis=2,side=1,noise=.03,confidence=1)] if planes else [],floor=dict(distance=1),initial_yaw=-.1,initial_camera_x=0,ceiling_points_camera=[])
  plan=dict(room=dict(size=[10,3,10]),objects=objects,joint_room_calibration=report,front_alignment=dict(camera_to_world=pose.tolist(),joint_room_layout={}),reference_camera=dict(eye=pose[:3,3].tolist()),reference_intrinsics=intrinsics(64).tolist(),reference_image_size=[64,64])
  return plan,meshes
 def test_shrink_unobserved_extents_preserves_projection_and_object_relations(self):
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=self.scene();relative=np.subtract(plan['objects'][1]['position'],plan['objects'][0]['position']);edges=meshes[0].edges_unique_length.copy();report=rebase(plan,meshes,Path(t))
   self.assertLess(report['source_projection_max_error_pixels'],1e-6);self.assertLess(report['relative_geometry_max_error'],1e-8);self.assertAlmostEqual(plan['room']['size'][0],6.);self.assertAlmostEqual(plan['room']['size'][2],7.35)
   np.testing.assert_allclose(np.subtract(plan['objects'][1]['position'],plan['objects'][0]['position']),relative);np.testing.assert_allclose(meshes[0].edges_unique_length,edges);self.assertFalse(report['centering_target'])
 def test_absent_walls_use_prior_without_moving_objects_relative_to_camera(self):
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=self.scene(False);plan['objects'][0]['position']=[-2.2,2];plan['objects'][1]['position']=[-1.,1];report=rebase(plan,meshes,Path(t));self.assertEqual(plan['room']['size'],[6.,3.,6.]);self.assertLess(report['source_projection_max_error_pixels'],1e-6)
 def test_metric_object_dimensions_are_not_rescaled(self):
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=self.scene();plan['objects'][0]['size_locked']=True;pose=camera_pose([0,.5,-2],0,0);plan['front_alignment']['camera_to_world']=pose.tolist();dims=copy.deepcopy(plan['objects'][0]['dimensions']);report=rebase(plan,meshes,Path(t));self.assertEqual(report['common_scale'],1.);self.assertEqual(plan['objects'][0]['dimensions'],dims)
 def test_expansion_only_when_geometry_cannot_fit_prior_is_reported(self):
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=self.scene();plan['objects'][1]['position']=[4,1];report=rebase(plan,meshes,Path(t));self.assertTrue(report['feasibility_expansions']);self.assertGreater(plan['room']['size'][0],6.);self.assertLess(report['source_projection_max_error_pixels'],1e-6)
 def test_ceiling_attachment_is_preserved_when_no_ceiling_plane_is_detected(self):
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=self.scene();plan['joint_room_calibration']['original_size'][1]=2.7;obj=plan['objects'][1];obj['support_observation']=dict(decision='ceiling_contact',mandatory=False);report=rebase(plan,meshes,Path(t));self.assertAlmostEqual(plan['room']['size'][1],3.);self.assertLess(report['relative_geometry_max_error'],1e-8)

class OpeningContractTest(unittest.TestCase):
 def test_source_opening_on_side_wall_does_not_require_invented_back_window(self):
  plan=dict(room=dict(size=[6,3,6],openings=[dict(kind='window',axis=0,side=-1,horizontal=2,bounds=[[-1,-.8],[1,.8]])]))
  require_architecture(plan,'A room with a window')
 def test_source_opening_outside_room_remains_invalid(self):
  plan=dict(room=dict(size=[6,3,6],openings=[dict(kind='window',axis=0,side=-1,horizontal=2,bounds=[[-5,-.8],[1,.8]])]))
  with self.assertRaisesRegex(ValueError,'outside room'):require_architecture(plan,'A room with a window')

class LegacyApertureTest(unittest.TestCase):
 def test_legacy_opening_clearance_is_kept_without_clipping_window(self):
  from worldgs.window_geometry import window_bounds
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=CommonFrameTest().scene();plan['room']['window']=dict(x=0.,width=2.,sill=.7,height=1.)
   report=rebase(plan,meshes,Path(t));window_bounds(plan['room']);self.assertEqual(plan['room']['window']['width'],2.);self.assertLess(report['source_projection_max_error_pixels'],1e-6)
 def test_legacy_aperture_minimums_are_not_broken_by_unit_conversion(self):
  from worldgs.window_geometry import window_bounds
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=CommonFrameTest().scene();plan['room']['window']=dict(x=0.,width=.5,sill=.15,height=.5);plan['front_alignment']['camera_to_world']=camera_pose([0,-.1,-2],0,0).tolist()
   report=rebase(plan,meshes,Path(t));window_bounds(plan['room']);self.assertEqual(report['scale_basis'],'legacy_aperture_units');self.assertEqual(plan['room']['window']['sill'],.15)

class BoundaryEvidenceTest(unittest.TestCase):
 def test_right_only_wall_uses_mirrored_common_frame(self):
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=CommonFrameTest().scene();plan['joint_room_calibration']['planes'][0]['side']=1
   for obj in plan['objects']:obj['position'][0]*=-1
   report=rebase(plan,meshes,Path(t));self.assertAlmostEqual(plan['room']['size'][0],6.);self.assertAlmostEqual(plan['reference_camera']['eye'][0],-2.);self.assertLess(report['source_projection_max_error_pixels'],1e-6)
 def test_two_observed_side_walls_are_not_cropped_to_prior(self):
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=CommonFrameTest().scene();plan['joint_room_calibration']['planes'].append(dict(axis=0,side=1,noise=.03,confidence=1));report=rebase(plan,meshes,Path(t));self.assertAlmostEqual(plan['room']['size'][0],10.);self.assertLess(report['source_projection_max_error_pixels'],1e-6)
 def test_explicit_inactive_calibration_keeps_room_and_furniture(self):
  with tempfile.TemporaryDirectory() as t:
   plan,meshes=CommonFrameTest().scene();plan['joint_room_calibration']['active']=False;before=copy.deepcopy(plan);self.assertIsNone(rebase(plan,meshes,Path(t)));self.assertEqual(plan,before)
