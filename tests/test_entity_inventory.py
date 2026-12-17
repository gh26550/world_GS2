import unittest,base64
import numpy as np
from worldgs.entity_inventory import canonical,classify,merge_detections,attach_parts
from worldgs.visible_inventory import missing_objects

def row(label,box,mask=None,score=.9):
 r=dict(label=label,box=box,score=score)
 if mask is not None:r.update(mask_bits=base64.b64encode(np.packbits(mask)).decode(),mask_size=4)
 return r
class EntityInventoryTest(unittest.TestCase):
 def test_alias_plural(self):
  for label in ['lamps','floor lamps','pendant light']:self.assertEqual(canonical(label),'lamp')
  self.assertEqual(canonical('wooden cabinets'),'cabinet')
 def test_floor_material_context(self):
  self.assertEqual(classify('carpet',set(),'light gray carpet flooring')[0],'architecture')
  self.assertEqual(classify('carpet',set(),'a carpet under the table')[0],'object')
  self.assertEqual(classify('tatami mats',set())[0],'architecture')
 def test_entities_and_parts(self):
  labels={'chair','plant'}
  self.assertEqual(classify('chair legs',labels)[0],'part')
  self.assertEqual(classify('plant pot',labels)[0],'part')
  self.assertEqual(classify('floor cushion',labels)[0],'object')
  self.assertEqual(classify('plant stand',labels)[0],'object')
 def test_hallucinated_attributes(self):
  self.assertEqual(classify('chair radius',{'chair'})[0],'attribute')
  self.assertEqual(classify('furniture',set())[0],'unresolved')
 def test_partial_mask_bbox_dedup_is_symmetric(self):
  rows=[row('chair',[0,0,10,10],score=.99),row('dining chair',[0,0,10,30],score=.8)]
  merged,_=merge_detections(rows);self.assertEqual(len(merged),1);self.assertEqual(merged[0]['box'],[0,0,10,30])
 def test_disjoint_masks_survive_overlapping_boxes(self):
  a=np.zeros((4,4),bool);a[:,:2]=1;b=~a
  merged,_=merge_detections([row('chair',[0,0,4,4],a),row('chair',[0,0,4,4],b)])
  self.assertEqual(len(merged),2)
 def test_parent_mask_ownership(self):
  a=np.zeros((4,4),bool);a[:,:2]=1;b=~a
  objects,parts=attach_parts([row('bookcase',[0,0,4,4],a),row('book',[0,0,4,4],b)])
  self.assertEqual(len(objects),2);self.assertEqual(parts,[])
 def test_parented_pot_and_standalone_pot(self):
  objects,parts=attach_parts([row('plant',[0,0,10,30]),row('pot',[0,20,10,30]),row('pot',[20,0,30,10])])
  self.assertEqual(len(objects),2);self.assertEqual(len(parts),1)
 def test_noisy_count_does_not_become_verified_requirement(self):
  items=[dict(label='chair',confirmed_count=8,count_policy='estimate_not_verified_count')]
  plan=dict(objects=[dict(label='chair') for _ in range(4)])
  self.assertEqual(missing_objects(plan,items),[])
  self.assertTrue(missing_objects(dict(objects=[]),items))
 def test_legacy_verified_counts_remain_required(self):
  self.assertTrue(missing_objects(dict(objects=[dict(label='chair')]),[dict(label='chair',confirmed_count=2)]))
