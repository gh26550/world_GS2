import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from worldgs.relation_transport import payload,validate,collect,cache_valid,scene_schema,RelationTransportError


def row(key,parent='floor',kind='standing_on'):
 return dict(id=key,parent=parent,kind=kind,confidence='observed',evidence='Visible contact')


class RelationTransportTest(unittest.TestCase):
 def test_array_and_wrapper_and_fence_preserve_entire_payload(self):
  rows=[row('a'),row('b')]
  for text in [json.dumps(rows),json.dumps(dict(objects=rows)),'```json\n'+json.dumps(rows)+'\n```']:
   self.assertEqual(payload(text),rows)
 def test_truncated_payload_does_not_salvage_first_object(self):
  with self.assertRaises(RelationTransportError):payload('[{"id":"a"}, {"id":"b"')
  with self.assertRaises(RelationTransportError):payload('{"id":"a"}')
 def test_ids_and_duplicates_are_not_silently_accepted(self):
  valid,audit=validate([row('a'),row('a'),row('z')],['a','b'],'id',lambda x:scene_schema(x,{'a','b'}))
  self.assertFalse(audit['complete']);self.assertEqual(valid,{});self.assertEqual(audit['missing_ids'],['a','b'])
 def test_unknown_is_valid_semantics_not_failed_transport(self):
  a=dict(id='a',parent='unknown',kind='unknown',confidence='unknown',evidence='Contact is hidden')
  values,audit=validate([a],['a'],'id',lambda x:scene_schema(x,{'a'}));self.assertTrue(audit['complete']);self.assertEqual(values['a']['parent'],'unknown')
 def test_retry_only_missing_records_and_split_bad_batches(self):
  calls=[]
  def ask(batch,n):
   calls.append(batch.copy());return '[{' if len(batch)>1 else json.dumps([row(batch[0])])
  with tempfile.TemporaryDirectory() as tmp:
   rows,audit=collect(['a','b'],'id',lambda x:scene_schema(x,{'a','b'}),ask,Path(tmp))
   self.assertTrue(audit['complete']);self.assertEqual({x['id'] for x in rows},{'a','b'});self.assertEqual(calls,[['a','b'],['a','b'],['a'],['b']])
 def test_valid_partial_record_is_retained(self):
  calls=[]
  with tempfile.TemporaryDirectory() as tmp:
   def ask(batch,n):calls.append(batch.copy());return json.dumps([row(k) for k in batch])
   rows,audit=collect(['a','b'],'id',lambda x:scene_schema(x,{'a','b'}),ask,Path(tmp),cached_raw=json.dumps([row('a')]))
   self.assertEqual(calls,[['b']]);self.assertEqual(len(rows),2)
 def test_unrecoverable_response_does_not_get_complete_cache(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)
   with self.assertRaises(RelationTransportError):collect(['a'],'id',lambda x:scene_schema(x,{'a'}),lambda b,n:'[',p)
   self.assertFalse(json.loads((p/'transport.json').read_text())['complete'])
   self.assertFalse(cache_valid(dict(objects=[]),['a'],'id',lambda x:None))
 def test_current_raw_array_36_records_is_processed_without_loss(self):
  text=(Path(__file__).parent/'fixtures/relation_array_36.json').read_text();rows=payload(text);known={x['id'] for x in rows}
  values,audit=validate(rows,known,'id',lambda x:scene_schema(x,known));self.assertEqual(len(values),36);self.assertTrue(audit['complete'])
 def test_current_truncated_support_output_is_not_unknown_observation(self):
  with self.assertRaises(RelationTransportError):payload((Path(__file__).parent/'fixtures/support_response_truncated.txt').read_text())
 def test_real_payload_relations_reach_placement_specs(self):
  from worldgs.scene_relations import normalize,apply
  from worldgs.placement_constraints import resolve
  raw=payload((Path(__file__).parent/'fixtures/relation_array_36.json').read_text());objects=[]
  for x in raw:objects.append(dict(id=x['id'],label=x['id'],description='observed independent object',evidence='front',support='floor',dimensions=[.3,.3,.1],position=[0,1],yaw=0,source_box=[.2,.2,.8,.8],support_observation=dict(decision='image_anchor',selected=dict(parent_object='unknown',confidence='unknown'))))
  plan=dict(objects=objects,room=dict(size=[6,3,6]),requirements=[],relations=[]);masks={x['id']:np.ones((16,16),bool) for x in raw}
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'planning').mkdir();e=normalize(dict(objects=raw),objects,masks);apply(plan,p,e);resolve(plan)
  self.assertEqual(len(plan['objects']),36);by_id={x['id']:x for x in plan['objects']}
  self.assertEqual(by_id['blackboard_00']['support_observation']['selected']['parent_object'],'wall')
  self.assertEqual(by_id['blackboard_00']['placement_spec']['basis'],'image_anchor')
  self.assertEqual(by_id['book_01']['support'],'desk_12');self.assertEqual(by_id['book_01']['placement_spec']['basis'],'support_surface')
  self.assertEqual(by_id['desk_00']['placement_spec']['basis'],'floor_contact')


class AttachmentGeometryTest(unittest.TestCase):
 def fixture(self):
  walls={}
  for axis in range(3):
   for side in [-1,1]:
    ext=np.array([6.,3.,6.]);ext[axis]=.08;m=trimesh.creation.box(extents=ext);delta=np.zeros(3);delta[axis]=side*(np.array([3.,1.5,3.])[axis]+.04);m.apply_translation(delta);walls[str(axis)+'_'+str(side)]=m
  return walls
 def test_thick_wall_inner_face_is_measured(self):
  from worldgs.attachment_placement import contact_probe
  m=trimesh.creation.box(extents=[1,1,.05]);m.apply_translation([0,0,2.975]);self.assertTrue(contact_probe(m,self.fixture(),2,1,3.)['verified'])
  m.apply_translation([0,0,.1]);self.assertFalse(contact_probe(m,self.fixture(),2,1,3.)['verified'])
 def test_ceiling_contact_is_not_floor_support(self):
  from worldgs.attachment_placement import contact_probe
  m=trimesh.creation.box(extents=[.5,.05,.5]);m.apply_translation([0,-1.475,0]);self.assertTrue(contact_probe(m,self.fixture(),1,-1,-1.5)['verified'])
 def test_mounting_moves_mesh_while_preserving_source_projection(self):
  from worldgs.attachment_placement import refine
  from worldgs.mesh_scene import MeshRenderer,look_at
  from worldgs.geometry import intrinsics
  walls=self.fixture();m=trimesh.creation.box(extents=[1.2,.8,.05]);m.apply_translation([0,0,1.5]);meshes=dict(walls,panel=m);parts=list(meshes.values());names=list(meshes);owners=np.repeat(np.arange(len(parts)),[len(v.faces) for v in parts]);K=intrinsics(96);pose=look_at([0,-.5,-2.],[0,0,1.5])
  hit=MeshRenderer(trimesh.util.concatenate(parts),[dict(name=k,material='generated_asset') for k in names],owners).render(K,pose,96);valid=hit['faces']>=0;mask=np.zeros((96,96),bool);mask[valid]=owners[hit['faces'][valid]]==names.index('panel');y,x=np.where(mask)
  obj=dict(id='panel',evidence='front',support='floor',position=[0,1.5],yaw=0,dimensions=m.extents.tolist(),source_box=(np.r_[x.min(),y.min(),x.max()+1,y.max()+1]/96).tolist(),support_observation=dict(selected=dict(state='attached',parent_object='wall'),decision='image_attachment'))
  plan=dict(objects=[obj],room=dict(size=[6,3,6]),reference_intrinsics=K.tolist(),reference_image_size=[96,96],front_alignment=dict(camera_to_world=pose.tolist()))
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'assets/panel').mkdir(parents=True);Image.fromarray(mask.astype('uint8')*255).save(p/'assets/panel/full_scene_mask.png');Image.new('RGB',(96,96)).save(p/'source_front.png')
   record=refine(plan,dict(panel=m),walls,p)
   self.assertTrue(record[0]['verified']);self.assertAlmostEqual(m.bounds[1,2],3.,places=5);self.assertTrue(obj['physical_attachment']['source_layout_guard'])


if __name__=='__main__':unittest.main()
