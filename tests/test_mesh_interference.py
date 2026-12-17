import unittest,tempfile,copy
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from worldgs.mesh_interference import CollisionState,record
from worldgs.rigid_interference import descendants,refine
class MeshInterferenceTest(unittest.TestCase):
 def mesh(self,extent,center):
  m=trimesh.creation.box(extents=extent);m.apply_translation(center);return m
 def plan(self):return dict(room=dict(size=[6,3,6]),objects=[dict(id='a',support='floor',evidence='inferred',position=[0,1.5],yaw=0,dimensions=[1,.4,1]),dict(id='b',support='floor',evidence='inferred',position=[.69,1.5],yaw=0,dimensions=[.4,.4,.4]),dict(id='child',support='a',evidence='inferred',position=[0,1.5],yaw=0,dimensions=[.1,.1,.1])],reference_image_size=[32,32],reference_intrinsics=[[20,0,15.5],[0,20,15.5],[0,0,1]],front_alignment=dict(camera_to_world=np.eye(4).tolist()),relations=[])
 def meshes(self):return dict(a=self.mesh([1,.4,1],[0,1.3,1.5]),b=self.mesh([.4,.4,.4],[.69,1.3,1.5]),child=self.mesh([.1,.1,.1],[0,1.05,1.5]))
 def test_support_contact_and_other_intersection_are_distinct(self):
  p=self.plan();rows=CollisionState(self.meshes()).inspect(p);support=next(x for x in rows if set([x['a'],x['b']])=={'a','child'});other=next(x for x in rows if set([x['a'],x['b']])=={'a','b'})
  self.assertTrue(support['declared_support_pair']);self.assertFalse(support['correction_candidate']);self.assertTrue(other['correction_candidate'])
 def test_support_group_search_works_with_nonfloor_child(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=self.plan();m=self.meshes();before={k:v.edges_unique_length.copy() for k,v in m.items()};relative=m['child'].bounds.mean(0)-m['a'].bounds.mean(0)
   report=refine(p,m,{},Path(tmp),budget_seconds=5,max_moves=3)
   self.assertTrue(report['moves']);self.assertLess(report['after_events'],report['before_events']);self.assertTrue(report['shape_and_size_preserved']);self.assertTrue(any(set(x['group'])=={'a','child'} for x in report['moves']))
   np.testing.assert_allclose(m['child'].bounds.mean(0)-m['a'].bounds.mean(0),relative,atol=1e-12)
   for key in m:np.testing.assert_allclose(before[key],m[key].edges_unique_length)
 def test_unresolved_is_recorded_without_forced_change(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=self.plan();m=self.meshes();before={k:v.vertices.copy() for k,v in m.items()};report=refine(p,m,{},Path(tmp),budget_seconds=0)
   self.assertTrue(report['remaining_pairs']);self.assertFalse(report['semantic_gate'])
   for key in m:np.testing.assert_array_equal(before[key],m[key].vertices)
 def test_inspection_runs_without_silhouette_flag(self):
  with tempfile.TemporaryDirectory() as tmp:
   report=record(Path(tmp),'after_front_fit',self.plan(),self.meshes(),{})
   self.assertTrue(report['inspection_always_on']);self.assertTrue((Path(tmp)/'interference/after_front_fit.json').exists());self.assertFalse((Path(tmp)/'generic_silhouette_fit.json').exists())
 def test_aabb_overlap_without_mesh_contact_is_not_candidate(self):
  # Two separated triangle sheets have intersecting axis-aligned boxes.
  a=trimesh.Trimesh(vertices=[[0,0,0],[1,1,0],[0,1,1]],faces=[[0,1,2]],process=False)
  b=a.copy();b.apply_translation([.15,-.15,.15]);p=dict(room=dict(size=[6,3,6]),objects=[dict(id='a'),dict(id='b')]);row=CollisionState(dict(a=a,b=b)).inspect(p)[0]
  self.assertTrue(row['aabb_overlap']);self.assertFalse(row['surface_contact_or_intersection']);self.assertFalse(row['correction_candidate'])

class SourcePreservationTest(unittest.TestCase):
 mesh=MeshInterferenceTest.mesh
 plan=MeshInterferenceTest.plan
 meshes=MeshInterferenceTest.meshes
 def test_joint_progress_preserves_aggregate_source_silhouette(self):
  from worldgs.mesh_scene import MeshRenderer
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p=self.plan();m=self.meshes();m['b'].apply_translation([-.14,0,0]);p['objects'][1]['position'][0]-=.14
   pose=np.eye(4);pose[1,3]=1.2;p['front_alignment']['camera_to_world']=pose.tolist();K=np.asarray(p['reference_intrinsics'])
   names=list(m);parts=[m[name] for name in names];owners=np.repeat(np.arange(len(parts)),[len(part.faces) for part in parts]);labels=[dict(name=name,material='generated_asset') for name in names]
   faces=MeshRenderer(trimesh.util.concatenate(parts),labels,owners).render(K,pose,32)['faces'];ids=np.full(faces.shape,-1,int);valid=faces>=0;ids[valid]=owners[faces[valid]]
   Image.new('RGB',(32,32)).save(root/'source_front.png')
   for i,obj in enumerate(p['objects']):
    obj['evidence']='front';folder=root/'assets'/obj['id'];folder.mkdir(parents=True);Image.fromarray(np.uint8(ids==i)*255).save(folder/'full_scene_mask.png')
   report=refine(p,m,{},root,budget_seconds=5,max_moves=2)
   for key in report['source_iou_before']:self.assertGreaterEqual(report['source_iou_after'][key]+1e-12,report['source_iou_before'][key])
   self.assertGreaterEqual(report['source_aggregate_after']+1e-12,report['source_aggregate_before'])
   self.assertLessEqual(report['objective_after'],report['objective_before'])
   self.assertGreaterEqual(report['source_equal_object_after']+1e-12,report['source_equal_object_before'])
   self.assertTrue(report['remaining_pairs']) # Pixel-equivalent small moves do not prove full separation.
   for update in report['joint_updates']:self.assertGreaterEqual(update['joint_object_count'],2)


class JointPlacementTest(unittest.TestCase):
 mesh=MeshInterferenceTest.mesh
 def test_both_objects_must_move_in_narrow_room(self):
  # Each object has only 0.06 clearance to its wall; overlap is 0.10.
  # Moving only one object cannot resolve the overlap inside this room.
  p=MeshInterferenceTest().plan();p['room']['size']=[3.02,3,3.02]
  p['objects'][0]['position']=[-.7,0];p['objects'][1]['position']=[.7,0]
  p['objects'][0]['dimensions']=[1.5,.4,2.8];p['objects'][1]['dimensions']=[1.5,.4,2.8]
  m=dict(a=self.mesh([1.5,.4,2.8],[-.7,1.3,0]),b=self.mesh([1.5,.4,2.8],[.7,1.3,0]),child=self.mesh([.1,.1,.1],[-.7,1.05,0]))
  child_relative=m['child'].bounds.mean(0)-m['a'].bounds.mean(0);original_camera=copy.deepcopy(p['front_alignment']);lengths={k:v.edges_unique_length.copy() for k,v in m.items()}
  with tempfile.TemporaryDirectory() as tmp:report=refine(p,m,{},Path(tmp),budget_seconds=5,max_moves=1)
  self.assertEqual(report['after_events'],0);self.assertEqual(len(report['joint_updates']),1)
  self.assertEqual({x['root'] for x in report['joint_updates'][0]['motions']},{'a','b'})
  self.assertLess(m['a'].bounds.mean(0)[0],-.7);self.assertGreater(m['b'].bounds.mean(0)[0],.7)
  np.testing.assert_allclose(m['child'].bounds.mean(0)-m['a'].bounds.mean(0),child_relative,atol=1e-12)
  self.assertEqual(p['front_alignment'],original_camera)
  for k in m:np.testing.assert_allclose(lengths[k],m[k].edges_unique_length)
 def test_connected_chain_includes_all_three_objects(self):
  from worldgs.joint_object_placement import connected_components,coupled_proposals
  p=MeshInterferenceTest().plan();p['objects']=[dict(id=k,support='floor') for k in ['a','b','c']]
  m={k:self.mesh([1,.4,1],[x,1.3,0]) for k,x in [('a',-.8),('b',0),('c',.8)]}
  rows=CollisionState(m).inspect(p);objects={o['id']:o for o in p['objects']}
  self.assertEqual(connected_components(rows,objects),[['a','b','c']])
  proposals=coupled_proposals(rows,m,objects)
  self.assertTrue(any(x['kind']=='component_joint_translation' and set(x['component'])=={'a','b','c'} and len(x['motion'])>=2 for x in proposals))
