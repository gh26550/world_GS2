import unittest,base64
import numpy as np
from worldgs.scene_contract import relation_prefix,permits_relation_token,identify_grounding,bind_evidence
from worldgs.visible_inventory import missing_objects
from worldgs.semantic_plan import validate_plan
class SceneContractTest(unittest.TestCase):
 def test_relation_enum_rejects_unsupported_values(self):
  self.assertEqual(relation_prefix('{"relation": "un'),'un')
  self.assertFalse(permits_relation_token('','under"'))
  self.assertFalse(permits_relation_token('','between"'))
  self.assertTrue(permits_relation_token('next_','to"'))
 def test_later_relations_are_constrained_too(self):
  self.assertEqual(relation_prefix('{"relation":"on"},{"relation": "un'),'un')
 def test_value_and_quote_in_one_token(self):
  self.assertEqual(relation_prefix('{"relation": '),'@await_quote')
  self.assertFalse(permits_relation_token('@await_quote',' "under"'))
  self.assertTrue(permits_relation_token('@await_quote',' "on"'))
 def grounding(self,shared=True,masks=True):
  a=np.ones((4,4),bool);b=a if shared else np.zeros((4,4),bool)
  rows=[]
  for label,mask in [('cabinet',a),('sideboard',b)]:
   row=dict(label=label,box=[0,0,10,10],score=.9)
   if masks:row['mask_bits']=base64.b64encode(np.packbits(mask)).decode()
   rows.append(row)
  items=[dict(label=x,confirmed_count=1,count_policy='estimate_not_verified_count') for x in ['cabinet','sideboard']]
  return identify_grounding(dict(detections=rows,items=items))
 def test_visual_aliases_share_id_and_coverage(self):
  g=self.grounding();self.assertEqual(len(g['detections']),1)
  plan=dict(objects=[dict(id='cab',label='cabinet',source_detection_id=g['detections'][0]['detection_id'])])
  bind_evidence(plan,g['items']);self.assertEqual(missing_objects(plan,g['items']),[])
 def test_identity_survives_cache_roundtrip(self):
  g=self.grounding();again=identify_grounding(g)
  self.assertEqual(g['detections'],again['detections']);self.assertEqual(g['items'],again['items'])
 def test_bound_image_provides_explicit_provenance_only(self):
  g=self.grounding();key=g['detections'][0]['detection_id'];p=dict(objects=[dict(id='cab',label='cabinet',source_detection_id=key),dict(id='unknown',label='chair')])
  bind_evidence(p,g['items']);self.assertEqual(p['requirements'][0]['object_ids'],['cab']);self.assertEqual(p['requirements'][0]['source_detection_id'],key)
 def test_same_name_family_not_enough_to_merge(self):
  self.assertEqual(len(self.grounding(False)['detections']),2)
  self.assertEqual(len(self.grounding(masks=False)['detections']),2)
 def test_unknown_or_duplicate_evidence_rejected(self):
  g=self.grounding();key=g['detections'][0]['detection_id']
  for keys in [['invented'],[key,key]]:
   with self.assertRaises(ValueError):bind_evidence(dict(objects=[dict(id=str(i),label='cabinet',source_detection_id=k) for i,k in enumerate(keys)]),g['items'])
 def test_missing_entity_stays_missing(self):
  g=self.grounding();self.assertTrue(missing_objects(dict(objects=[]),g['items']))
 def test_wrong_semantic_evidence_rejected(self):
  g=self.grounding()
  with self.assertRaises(ValueError):bind_evidence(dict(objects=[dict(id='bed',label='bed',source_detection_id=g['detections'][0]['detection_id'])]),g['items'])

class MountedFixtureTest(unittest.TestCase):
 def plan(self,mounted=True):
  obj=dict(id='outlet_00',label='power outlet',description='Wall mounted outlet',support='floor',yaw=0,dimensions=[.04543243845916689,.17522983730412633,.04295633049791814],position=[1.9333401570799529,1.8265995148927736])
  if mounted:obj['mount_bottom_height']=1.1
  return dict(style='test',room=dict(size=[6,3,6],floor='tile',walls='plaster',ceiling='plaster'),objects=[obj],requirements=[dict(text='outlet',object_ids=['outlet_00'])],relations=[],lighting=dict(power=1000,color=[1,1,1]),assumptions=[],unsupported=[])
 def test_real_failed_outlet_dimensions_pass_without_scaling(self):
  p=self.plan();before=list(p['objects'][0]['dimensions']);validate_plan(p);self.assertEqual(before,p['objects'][0]['dimensions'])
 def test_floor_furniture_minimum_unchanged(self):
  with self.assertRaises(ValueError):validate_plan(self.plan(False))
 def test_invalid_mounted_geometry_still_fails(self):
  for dimensions in [[0,.1,.03],[float('nan'),.1,.03],[-.1,.1,.03]]:
   p=self.plan();p['objects'][0]['dimensions']=dimensions
   with self.assertRaises(ValueError):validate_plan(p)
 def test_outside_room_still_fails(self):
  p=self.plan();p['objects'][0]['position']=[100,0]
  with self.assertRaises(ValueError):validate_plan(p)

class RelationDecodingTest(unittest.TestCase):
 def test_logits_mask_blocks_unsupported_relation_tokens(self):
  import torch
  from worldgs.scene_contract import relation_logits_processor
  class Tokenizer:
   def decode(self,ids,skip_special_tokens=False):
    if len(ids)>1:return '{"relation":"on"},{"relation": "'
    return ['under"','between"','next_to"','on"'][int(ids[0])]
  processor=relation_logits_processor(Tokenizer(),0)
  result=processor(torch.tensor([[0,1]]),torch.zeros(1,4))
  self.assertTrue(torch.isneginf(result[0,0]));self.assertTrue(torch.isneginf(result[0,1]));self.assertTrue(torch.isfinite(result[0,2]));self.assertTrue(torch.isfinite(result[0,3]))
