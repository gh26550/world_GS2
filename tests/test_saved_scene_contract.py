import unittest,json,copy
from pathlib import Path
from worldgs.scene_contract import identify_grounding,bind_evidence
from worldgs.visible_inventory import missing_objects
from worldgs.semantic_plan import extract_json,normalize_support_relations,normalize_window,repair_layout,validate_plan
class SavedSceneContractTest(unittest.TestCase):
 def load(self):
  root=Path(__file__).parent/'fixtures/scene_contract'
  plan=normalize_support_relations(extract_json((root/'office_plan.json').read_text()))
  for o in plan['objects']:
   o['dimensions']=[o['size'][k] for k in ('width','height','depth')];o['position']=[o['x'],o['z']]
  normalize_window(plan)
  return plan,identify_grounding(json.loads((root/'office_grounding.json').read_text()))
 def test_real_model_output_inventory_to_layout(self):
  p,g=self.load();bind_evidence(p,g['items']);self.assertEqual(missing_objects(p,g['items']),[])
  before={o['id']:o['dimensions'][:] for o in p['objects']};repair_layout(p);validate_plan(p)
  self.assertEqual(before,{o['id']:o['dimensions'] for o in p['objects']})
 def test_saved_metadata_cannot_hide_removed_evidence(self):
  p,g=self.load();bind_evidence(p,g['items']);p['objects'][0]['source_detection_id']=None
  bind_evidence(p,g['items']);self.assertTrue(missing_objects(p,g['items']))
