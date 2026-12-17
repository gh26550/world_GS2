import unittest
from worldgs.scene_contract import bind_evidence
class EvidenceSpecificityTest(unittest.TestCase):
 def inventory(self,label):return [dict(inventory_id='i',instances=[dict(detection_id='d',labels=[label],box=[0,0,1,1])])]
 def test_specific_observation_retained(self):
  for broad,specific in [('lamp','desk lamp shade'),('chair','chair armrest'),('cabinet','wall cabinet')]:
   p=dict(requirement_policy='original_prompt_only_v1',objects=[dict(id='x',label=broad,source_detection_id='d')])
   bind_evidence(p,self.inventory(specific));self.assertEqual(p['objects'][0]['label'],specific);self.assertEqual(p['objects'][0]['source_detection_id'],'d');self.assertNotIn('requirements',p)
 def test_unrelated_identity_still_rejected(self):
  with self.assertRaises(ValueError):bind_evidence(dict(objects=[dict(id='x',label='bed',source_detection_id='d')]),self.inventory('cabinet'))
 def test_no_broadening_part_to_whole(self):
  with self.assertRaises(ValueError):bind_evidence(dict(objects=[dict(id='x',label='chair armrest',source_detection_id='d')]),self.inventory('chair'))
