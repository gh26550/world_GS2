import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from worldgs.scene_relations import normalize,apply
from worldgs.mask_handoff import file_sha,rgb_sha,read_original_mask,export_original_masks
from worldgs.mask_ownership import joint_ownership,prompt_points
from worldgs.support_evidence import apply as apply_support,normalize as normalize_support
from worldgs.placement_constraints import resolve


class SceneRelationsTest(unittest.TestCase):
 def fixture(self,folder):
  image=Image.new('RGB',(32,32),'grey');image.save(folder/'front.png');(folder/'planning').mkdir()
  masks={};objects=[]
  for key,ys in [('unit',slice(12,27)),('part',slice(5,13)),('other',slice(12,27))]:
   mask=np.zeros((32,32),bool);mask[ys,5:18 if key!='other' else 30]=True
   if key=='other':mask[:,:22]=False
   masks[key]=mask;d=folder/'assets'/key;d.mkdir(parents=True)
   path=folder/'planning'/(key+'.png');Image.fromarray(mask.astype('uint8')*255).save(path)
   record=dict(source_image='front.png',source_sha256=file_sha(folder/'front.png'),source_mask=str(path.relative_to(folder)),source_mask_sha256=file_sha(path),source_mask_rgb_sha256=rgb_sha(image),source_detection_id=key)
   (d/'source.json').write_text(json.dumps(record))
   objects.append(dict(id=key,label=key,description='visible '+key,evidence='front',support='floor',position=[0,2],yaw=0,dimensions=[1,1,1],source_box=[.1,.1,.6,.9]))
  return dict(objects=objects,room=dict(size=[6,3,6]),requirements=[dict(object_ids=['part'])],relations=[],original_prompt='original unchanged'),masks

 def test_component_union_keeps_originals_and_provenance(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);p,m=self.fixture(folder);original=(folder/'planning/part.png').read_bytes()
   e=normalize(dict(objects=[dict(id='part',parent='unit',kind='component_of',confidence='observed',evidence='Visible connected panel')]),p['objects'],m)
   apply(p,folder,e);self.assertEqual([o['id'] for o in p['objects']],['unit','other'])
   record=json.loads((folder/'assets/unit/source.json').read_text());_,union=read_original_mask(folder/'front.png',record,folder)
   np.testing.assert_array_equal(union,m['unit']|m['part']);self.assertEqual((folder/'planning/part.png').read_bytes(),original)
   self.assertEqual(p['requirements'][0]['object_ids'],['unit']);self.assertEqual(p['original_prompt'],'original unchanged')
   self.assertEqual(p['image_hierarchy']['aliases']['part'],'unit')
   export_original_masks([dict(id='unit',folder=str(folder/'assets/unit'))])
   Image.new('L',(32,32),0).save(folder/'planning/part.png')
   with self.assertRaisesRegex(ValueError,'Component mask changed'):read_original_mask(folder/'front.png',record,folder)

 def test_independent_or_remote_objects_not_grouped_by_label(self):
  with tempfile.TemporaryDirectory() as tmp:
   p,m=self.fixture(Path(tmp));raw=dict(objects=[dict(id='other',parent='unit',kind='component_of',confidence='observed',evidence='same category')])
   e=normalize(raw,p['objects'],m);self.assertFalse(e['objects']);self.assertEqual(e['rejected'][0]['reason'],'no_visible_image_adjacency')

 def test_cycle_and_unknown_id_rejected(self):
  masks={k:np.ones((8,8),bool) for k in ['a','b']};objects=[dict(id=k) for k in masks]
  rows=[dict(id=a,parent=b,kind='component_of',confidence='observed',evidence='connection') for a,b in [('a','b'),('b','a'),('z','a')]]
  e=normalize(dict(objects=rows),objects,masks);self.assertEqual(len(e['objects']),1);self.assertEqual(len(e['rejected']),2)

 def test_plausible_contact_cannot_replace_existing_floor_support(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);p,m=self.fixture(folder)
   row=dict(id='part',parent='unit',kind='attached_to',confidence='plausible',evidence='positioned beside it')
   apply(p,folder,normalize(dict(objects=[row]),p['objects'],m))
   self.assertEqual(p['objects'][1]['support'],'floor');self.assertFalse(p['objects'][1]['image_relation']['applied'])

 def test_attachment_is_not_top_surface_support(self):
  detections=[dict(detection_id='a',label='a',box=[0,0,200,200]),dict(detection_id='b',label='b',box=[50,40,150,100])]
  p=dict(room=dict(size=[6,3,6]),objects=[dict(id='a',source_detection_id='a',support='floor',dimensions=[2,1,1],position=[0,2],yaw=0),dict(id='b',source_detection_id='b',support='floor',dimensions=[.4,.4,.1],position=[0,2],yaw=0)],requirements=[],relations=[])
  raw=dict(objects=[dict(detection_id='b',support_candidates=[dict(parent='a',state='attached',confidence='observed',evidence='connected by bracket')])])
  apply_support(p,normalize_support(raw,detections),detections,[512,512]);resolve(p)
  self.assertEqual(p['objects'][1]['support_observation']['decision'],'image_attachment')
  self.assertEqual(p['objects'][1]['placement_spec']['basis'],'image_anchor')

 def test_joint_ownership_is_order_independent_and_preserves_coverage(self):
  a=np.zeros((8,8),bool);b=a.copy();a[1:6,1:5]=True;b[1:6,3:7]=True
  pa=a.copy();pa[:,3:]=False
  result,report=joint_ownership([a,b],[[pa,pa],[b,b]])
  np.testing.assert_array_equal(result[0]|result[1],a|b)
  self.assertEqual(report['shared_after'],0)
  reverse,_=joint_ownership([b,a],[[b,b],[pa,pa]])
  np.testing.assert_array_equal(result[0],reverse[1]);np.testing.assert_array_equal(result[1],reverse[0])
  unchanged,_=joint_ownership([a,b],[[a,a],[b,b]])
  np.testing.assert_array_equal(unchanged,[a,b])

 def test_projection_cannot_turn_other_object_into_positive_seed(self):
  a=np.zeros((10,10),bool);a[2:8,2:5]=True;b=np.zeros_like(a);b[2:8,5:8]=True
  points,labels=prompt_points(a,b,b)
  self.assertTrue(any(v==0 for v in labels))
  for (x,y),v in zip(points,labels):self.assertTrue((a & ~b)[y,x] if v else (b & ~a)[y,x])

 def test_nearby_surface_does_not_create_support_evidence(self):
  import trimesh
  from worldgs.support_reassessment import candidates
  from worldgs.geometry import intrinsics
  base=trimesh.creation.box(extents=[1,.1,1]);base.apply_translation([0,.6,2])
  item=trimesh.creation.box(extents=[.1,.2,.1]);item.apply_translation([0,.4,2])
  obj=dict(id='item',position=[0,2],support='floor',source_box=[.4,.4,.6,.6],support_observation=dict(selected=dict(parent_object='unknown',state='unknown'),candidates=[]))
  p=dict(objects=[dict(id='base',support='floor'),obj],room=dict(size=[6,3,6]),reference_intrinsics=intrinsics(32).tolist(),front_alignment=dict(camera_to_world=np.eye(4).tolist()))
  class Agreement:
   size=[32,32]
   targets={}
  with tempfile.TemporaryDirectory() as tmp:
   self.assertEqual(list(candidates(p,obj,dict(base=base,item=item),Path(tmp),Agreement())),[])

 def test_attached_children_move_with_parent_but_plausible_neighbors_do_not(self):
  from worldgs.rigid_interference import descendants
  objects=dict(a=dict(support='floor'),b=dict(support='floor',image_relation=dict(kind='attached_to',parent='a',applied=True)),c=dict(support='floor',image_relation=dict(kind='attached_to',parent='a',applied=False)))
  self.assertEqual(descendants(objects,'a'),{'a','b'})

 def test_unknown_or_explicit_part_is_not_absorbed(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);p,m=self.fixture(folder);p['objects'][1]['size_locked']=True
   e=normalize(dict(objects=[dict(id='part',parent='unit',kind='component_of',confidence='observed',evidence='visible connection')]),p['objects'],m)
   apply(p,folder,e);self.assertEqual(len(p['objects']),3);self.assertEqual(p['image_hierarchy']['aliases']['part'],'part')

 def test_layout_guard_rejects_individual_drift_despite_global_score(self):
  from worldgs.source_layout_guard import preserves
  a=dict(center_error=1.,box_error=1.,center=[.2,.5],target=[.1,.2,.3,.8])
  b=dict(center_error=1.,box_error=1.,center=[.8,.5],target=[.7,.2,.9,.8])
  before=dict(a=a,b=b);after=copy.deepcopy(before);after['a']['center_error']=20
  self.assertFalse(preserves(before,after,[512,512]))
  after=copy.deepcopy(before);after['a']['center']=[.9,.5]
  self.assertFalse(preserves(before,after,[512,512]))
  self.assertTrue(preserves(before,copy.deepcopy(before),[512,512]))

 def test_conflicting_observed_parent_does_not_override_source_anchor(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);p,m=self.fixture(folder)
   p['objects'][1]['support_observation']=dict(selected=dict(parent_object='floor',confidence='observed',evidence='visible bottom on floor'))
   row=dict(id='part',parent='unit',kind='resting_on',confidence='observed',evidence='part overlaps another surface')
   apply(p,folder,normalize(dict(objects=[row]),p['objects'],m))
   obj=p['objects'][1];self.assertEqual(obj['support'],'floor');self.assertFalse(obj['image_relation']['applied']);self.assertIn('conflict_with_previous_observation',obj['image_relation'])

 def test_identical_union_replay_keeps_verified_inputs(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);p,m=self.fixture(folder);original=copy.deepcopy(p)
   e=normalize(dict(objects=[dict(id='part',parent='unit',kind='component_of',confidence='observed',evidence='visible connection')]),p['objects'],m)
   apply(p,folder,e);entry=dict(id='unit',folder=str(folder/'assets/unit'));export_original_masks([entry])
   asset=folder/'assets/unit/asset.json';asset.write_text('{"cache":"valid"}')
   source_before=(folder/'assets/unit/source.json').read_bytes();seg_before=(folder/'assets/unit/segmentation.json').read_bytes()
   apply(original,folder,e);export_original_masks([entry])
   self.assertEqual((folder/'assets/unit/source.json').read_bytes(),source_before);self.assertEqual((folder/'assets/unit/segmentation.json').read_bytes(),seg_before);self.assertTrue(asset.exists())

 def test_full_mesh_audit_uses_reconstruction_units_not_archived_parts(self):
  import trimesh
  from worldgs.front_alignment import audit_front
  from worldgs.geometry import intrinsics
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'planning').mkdir();(p/'assets/unit').mkdir(parents=True)
   original=dict(objects=[dict(id=k,evidence='front') for k in ['unit','part']])
   (p/'planning/image_room_plan.json').write_text(json.dumps(original))
   (p/'planning/aligned_scene_plan.json').write_text(json.dumps(dict(scene_relation_version=1,objects=[dict(id='unit',evidence='front')],image_hierarchy=dict(aliases=dict(unit='unit',part='unit')))))
   m=trimesh.creation.box(extents=[.5,.5,.5]);m.apply_translation([0,0,2])
   np.savez(p/'mesh_geometry.npz',vertices=m.vertices,faces=m.faces,owners=np.zeros(len(m.faces),int))
   (p/'layout.json').write_text(json.dumps(dict(components=[dict(name='unit',material='generated_asset')])))
   K=intrinsics(32).tolist();(p/'scene.json').write_text(json.dumps(dict(size=32,K=K,frames=[dict(transform_matrix=np.eye(4).tolist(),K=K)],mesh_digest='fixture')))
   Image.new('L',(32,32),255).save(p/'assets/unit/full_scene_mask.png');Image.new('RGB',(32,32)).save(p/'source_front.png')
   report=audit_front(p)
   self.assertEqual([row['id'] for row in report['objects']],['unit']);self.assertEqual(report['reconstruction_aliases']['part'],'unit')


if __name__=='__main__':unittest.main()
