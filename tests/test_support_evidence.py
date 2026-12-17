import copy,unittest,tempfile
from pathlib import Path
import numpy as np,trimesh
from worldgs.support_evidence import normalize,apply
from worldgs.placement_constraints import capture,resolve
from worldgs.research_placement import ResearchPlacement

class SupportEvidenceTest(unittest.TestCase):
 def fixtures(self):
  detections=[dict(detection_id='A',label='surface',box=[50,200,250,400]),dict(detection_id='B',label='thin object',box=[80,100,160,200])]
  plan=dict(room=dict(size=[6,3,6]),objects=[dict(id='base',label='surface',source_detection_id='A',support='floor',dimensions=[2,1,1],position=[0,2],yaw=0),dict(id='child',label='thin object',source_detection_id='B',support='floor',dimensions=[.6,.6,.05],position=[0,2],yaw=0)],original_prompt='a room',requirements=[],relations=[])
  data=dict(objects=[dict(detection_id='A',support_candidates=[dict(parent='floor',state='standing',contacts=[],confidence='observed',evidence='Bottom contacts floor')]),dict(detection_id='B',support_candidates=[dict(parent='A',state='leaning',contacts=['wall'],confidence='observed',evidence='Bottom on furniture top, back touches wall')])])
  return plan,detections,data
 def test_preserve_support_and_contact_as_different_fields(self):
  plan,dets,data=self.fixtures();apply(plan,normalize(data,dets),dets,[512,512]);resolve(plan);o=plan['objects'][1]
  self.assertEqual(o['support'],'base');self.assertEqual(o['support_observation']['contact_targets'],['wall']);self.assertEqual(o['support_observation']['selected']['state'],'leaning');self.assertAlmostEqual(o['bottom_y'],.5)
 def test_unknown_is_not_floor_contact(self):
  p,d,data=self.fixtures();data['objects'][1]['support_candidates']=[];apply(p,normalize(data,d),d,[512,512]);resolve(p);o=p['objects'][1]
  self.assertEqual(o['placement_spec']['basis'],'image_anchor');self.assertNotEqual(o['bottom_y'],1.5);self.assertTrue(o['support_observation']['legacy_coordinate_adapter'])
 def test_missing_evidence_cannot_certify_floor(self):
  p,d,data=self.fixtures();data['objects'][1]['support_candidates']=[dict(parent='floor',state='standing',confidence='observed',evidence='')]
  e=normalize(data,d);self.assertEqual(e['objects'][1]['support_candidates'][0]['parent'],'unknown')
 def test_cycle_is_recorded_as_unknown_without_forced_floor(self):
  p,d,data=self.fixtures();data['objects'][0]['support_candidates'][0]['parent']='B';data['objects'][1]['support_candidates'][0]['parent']='A';apply(p,normalize(data,d),d,[512,512]);resolve(p)
  self.assertTrue(any(o['placement_spec']['basis']=='image_anchor' for o in p['objects']))
 def test_explicit_height_and_prompt_requirements_unchanged(self):
  p,d,data=self.fixtures();p['original_prompt']='Put it 1 meter above floor';p['objects'][1].update(mount_height_locked=True,mount_bottom_height=1.,height_requirement_quote=p['original_prompt']);original=copy.deepcopy(p['requirements']);apply(p,normalize(data,d),d,[512,512]);capture(p,p['original_prompt'])
  self.assertEqual(p['objects'][1]['placement_spec']['basis'],'absolute_height');self.assertEqual(p['objects'][1]['mount_bottom_height'],1.);self.assertEqual(p['requirements'],original)
 def test_research_settling_does_not_snap_unknown_to_floor(self):
  p,d,data=self.fixtures();data['objects'][1]['support_candidates']=[];apply(p,normalize(data,d),d,[512,512]);resolve(p);meshes={}
  for o in p['objects']:
   m=trimesh.creation.box(extents=o['dimensions']);m.apply_translation([o['position'][0],o['bottom_y']-o['dimensions'][1]/2,o['position'][1]]);meshes[o['id']]=m
  strategy=ResearchPlacement(p,meshes,population=4);transforms=strategy.settle({k:np.eye(4) for k in meshes},meshes);self.assertEqual(transforms['child'][1,3],0.)

 def test_unique_exact_label_maps_to_id_but_ambiguous_label_does_not(self):
  p,d,data=self.fixtures();data['objects'][1]['support_candidates'][0]['parent']='surface';e=normalize(data,d)
  self.assertEqual(e['objects'][1]['support_candidates'][0]['parent'],'A');self.assertEqual(e['objects'][1]['support_candidates'][0]['parent_resolution'],'unique_exact_detection_label')
  d.append(dict(detection_id='C',label='surface',box=[1,1,2,2]));e=normalize(data,d);self.assertEqual(e['objects'][1]['support_candidates'][0]['parent'],'unknown')

 def test_inferred_support_chain_fits_before_mesh_generation(self):
  from worldgs.support_evidence import fit_inferred_priors
  p,d,data=self.fixtures();p['objects'][0]['dimensions']=[1,1.8,1];p['objects'][1]['dimensions']=[.3,1.4,.3];apply(p,normalize(data,d),d,[512,512]);capture(p)
  original={o['id']:np.array(o['dimensions']) for o in p['objects']};fit_inferred_priors(p)
  for o in p['objects']:
   self.assertGreaterEqual(o['bottom_y']-o['dimensions'][1],-1.5-1e-7);ratio=np.array(o['dimensions'])/original[o['id']];np.testing.assert_allclose(ratio,np.repeat(ratio[0],3))
  self.assertTrue(p['inferred_support_prior_adjustments'])
 def test_explicit_size_prior_is_not_scaled_to_hide_conflict(self):
  from worldgs.support_evidence import fit_inferred_priors
  p,d,data=self.fixtures();p['objects'][0]['dimensions']=[1,1.8,1];p['objects'][1]['dimensions']=[.3,1.4,.3];p['objects'][1]['size_locked']=True;apply(p,normalize(data,d),d,[512,512]);capture(p);before=copy.deepcopy([o['dimensions'] for o in p['objects']]);fit_inferred_priors(p);self.assertEqual([o['dimensions'] for o in p['objects']],before)

 def test_interior_shelf_contact_does_not_jump_to_cabinet_top(self):
  from worldgs.learned_scene import contact_height
  shelves=[]
  for y in [-.5,.5]:
   m=trimesh.creation.box(extents=[2,.1,2]);m.apply_translation([0,y,0]);shelves.append(m)
  parent=trimesh.util.concatenate(shelves);child=trimesh.creation.box(extents=[.2,.1,.2]);child.apply_translation([0,.4,0])
  self.assertAlmostEqual(contact_height(parent,child),-.55)
  self.assertAlmostEqual(contact_height(parent,child,target_height=.45),.45)

 def test_parent_surface_search_reaches_support_from_outside_initial_radius(self):
  from worldgs.learned_scene import settle_supported_accessory
  parent=trimesh.creation.box(extents=[1,.1,1]);child=trimesh.creation.box(extents=[.2,.4,.2]);child.apply_translation([0,-.25,1.3]);lengths=child.edges_unique_length.copy()
  height,shift=settle_supported_accessory(parent,child,target_height=child.bounds[1,1]);self.assertLess(shift[1],-.5);self.assertAlmostEqual(height,-.05);np.testing.assert_allclose(lengths,child.edges_unique_length)

 def test_geometrically_unresolved_support_is_not_certified_or_floor_snapped(self):
  from worldgs.support_evidence import mark_geometry_unresolved
  p,d,data=self.fixtures();apply(p,normalize(data,d),d,[512,512]);resolve(p);obj=p['objects'][1];mesh=trimesh.creation.box(extents=obj['dimensions']);mesh.apply_translation([0,obj['bottom_y']-obj['dimensions'][1]/2,2]);before=mesh.edges_unique_length.copy();mark_geometry_unresolved(p,obj,mesh,'No actual support surface')
  self.assertEqual(obj['placement_spec']['basis'],'image_anchor');self.assertEqual(obj['support_observation']['rejected_parent'],'base');self.assertFalse(p['unresolved_support_hypotheses'][0]['physical_support_verified']);self.assertNotEqual(mesh.bounds[1,1],1.5);np.testing.assert_allclose(before,mesh.edges_unique_length)

 def tiny_plan(self,dimensions):
  return dict(style='neutral',room=dict(size=[6,3,6],floor='wood',walls='paint',ceiling='paint',window=None),objects=[dict(id='detail',label='detail',description='Observed small component',support='floor',dimensions=dimensions,position=[0,2],yaw=0,geometry_dimensions_kind='measured_mesh')],requirements=[dict(text='observed component',object_ids=['detail'])],relations=[],lighting=dict(power=100,color=[1,1,1]),assumptions=[],unsupported=[])
 def test_measured_small_component_is_not_enlarged_to_semantic_prior_minimum(self):
  from worldgs.semantic_plan import validate_plan
  dims=[.039,.063,.041];p=self.tiny_plan(dims.copy());validate_plan(p);self.assertEqual(p['objects'][0]['dimensions'],dims)
 def test_measured_geometry_still_rejects_zero_negative_and_nonfinite(self):
  from worldgs.semantic_plan import validate_plan
  for x in [0,-.01,float('nan')]:
   with self.assertRaises(ValueError):validate_plan(self.tiny_plan([x,.063,.041]))
