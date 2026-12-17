import copy,tempfile,unittest,os
from unittest.mock import patch
from pathlib import Path
import numpy as np
import trimesh
from worldgs.mesh_interference import CollisionState
from worldgs.research_placement import CollisionDistance,ResearchPlacement
from worldgs.joint_object_placement import refine_joint
import test_mesh_interference as fixtures

class ResearchPlacementTest(unittest.TestCase):
 def test_bidirectional_distance_decreases_with_separation_and_detects_containment(self):
  a=trimesh.creation.box(extents=[2,2,2]);b=trimesh.creation.box(extents=[.5,.5,.5]);meshes=dict(a=a,b=b);metric=CollisionDistance(meshes)
  identity={k:np.eye(4) for k in meshes};row=dict(a='a',b='b',surface_contact_or_intersection=False,positive_containment_sample=True,declared_support_pair=False,correction_candidate=True)
  initial,details=metric.evaluate([row],meshes,identity);self.assertGreater(details[0]['sampled_max_inside'],.5)
  moved={k:v.copy() for k,v in identity.items()};moved['b'][0,3]=3
  cost,details=metric.evaluate([row],dict(a=a,b=b.copy().apply_transform(moved['b'])),moved)
  self.assertLess(cost,initial);self.assertEqual(details[0]['sampled_max_inside'],0)
 def test_collision_proxy_does_not_modify_open_render_mesh(self):
  mesh=trimesh.creation.box();mesh.update_faces(np.arange(len(mesh.faces)-1));vertices=mesh.vertices.copy();faces=mesh.faces.copy();metric=CollisionDistance(dict(open=mesh))
  np.testing.assert_array_equal(mesh.vertices,vertices);np.testing.assert_array_equal(mesh.faces,faces);self.assertTrue(metric.metadata['open']['approximate'])
 def test_topological_settling_preserves_shape_and_ground_plane(self):
  p=fixtures.MeshInterferenceTest().plan();m=fixtures.MeshInterferenceTest().meshes();m['a'].apply_translation([0,-.2,0]);m['child'].apply_translation([0,-.4,0]);strategy=ResearchPlacement(p,m)
  transforms=strategy.settle({k:np.eye(4) for k in m},m);result={k:v.copy().apply_transform(transforms[k]) for k,v in m.items()}
  self.assertAlmostEqual(result['a'].bounds[1,1],1.5);self.assertAlmostEqual(result['child'].bounds[1,1],result['a'].bounds[0,1])
  for k in m:np.testing.assert_allclose(m[k].edges_unique_length,result[k].edges_unique_length)
 def test_population_contains_simultaneous_global_group_updates(self):
  p=fixtures.MeshInterferenceTest().plan();m=fixtures.MeshInterferenceTest().meshes();s=ResearchPlacement(p,m,population=8);s.current_transforms={k:np.eye(4) for k in m};rows=CollisionState(m).inspect(p)
  proposals=s.proposals(rows,m,0);population=[x for x in proposals if x['kind']=='cem_joint_population'];self.assertEqual(len(population),8);self.assertTrue(all(len(x['motion'])==2 for x in population))
  for i,x in enumerate(population):s.observe(x,float(i))
  s.update_population();self.assertEqual(s.trace[0]['evaluated'],8)
 def test_trial_runs_without_changing_prompt_camera_scale_or_support(self):
  p=fixtures.MeshInterferenceTest().plan();p['original_prompt']='two boxes and a supported child';m=fixtures.MeshInterferenceTest().meshes();original=copy.deepcopy(p);lengths={k:v.edges_unique_length.copy() for k,v in m.items()};s=ResearchPlacement(p,m,population=4)
  from worldgs.rigid_interference import refine
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'WORLDGS_PLACEMENT_METHOD':'research_v1'}):report=refine(p,m,{},Path(tmp),budget_seconds=5,max_moves=2)
  self.assertEqual(report['method'],'research_support_distance_population_v1');self.assertFalse(report['research_details']['dynamics_simulation']);self.assertLessEqual(report['after_events'],report['before_events']);self.assertEqual(p['original_prompt'],original['original_prompt']);self.assertEqual(p['front_alignment'],original['front_alignment'])
  for k in m:np.testing.assert_allclose(m[k].edges_unique_length,lengths[k])
  self.assertEqual([o['support'] for o in p['objects']],[o['support'] for o in original['objects']])

 def test_complete_trial_repairs_floating_support_group_without_overlap(self):
  p=fixtures.MeshInterferenceTest().plan();m=fixtures.MeshInterferenceTest().meshes();m['b'].apply_translation([1,0,0]);m['a'].apply_translation([0,-.2,0]);m['child'].apply_translation([0,-.2,0]);s=ResearchPlacement(p,m,population=4)
  with tempfile.TemporaryDirectory() as tmp:report=refine_joint(p,m,{},Path(tmp),budget_seconds=5,max_moves=2,strategy=s)
  self.assertAlmostEqual(m['a'].bounds[1,1],1.5);self.assertAlmostEqual(m['child'].bounds[1,1],m['a'].bounds[0,1]);self.assertTrue(any(abs(move.get('translation_y',0))>0 for move in report['moves']))
