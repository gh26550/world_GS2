import unittest
import numpy as np
from worldgs.visible_inventory import validate_inventory,missing_objects,merge_detections
from worldgs.semantic_plan import resolve_supports
from worldgs.instance_assignment import assign
class VisibleInventoryTest(unittest.TestCase):
 def test_unrequested_curtain_is_required_but_unconfirmed_guess_is_not(self):
  items=[dict(label='curtain',confirmed_count=1),dict(label='teapot',confirmed_count=0)]
  self.assertEqual(missing_objects({'objects':[dict(label='bed')]},items),[dict(label='curtain',visible_instances=1,planned_instances=0)])
 def test_alias_and_crop_detections_do_not_inflate_bed_count(self):
  rows=[dict(label='bed',box=[0,0,20,20],score=.95),dict(label='twin bed',box=[0,0,21,20],score=.8),dict(label='bed',box=[30,0,50,20],score=.9)]
  merged,_=merge_detections(rows);self.assertEqual(len(merged),2)
 def test_parent_furniture_does_not_suppress_nested_accessory(self):
  rows=[dict(label='bookcase',box=[0,0,100,100],score=.9),dict(label='book',box=[10,10,20,30],score=.8)]
  self.assertEqual(len(merge_detections(rows)[0]),2)
 def test_parts_recorded_and_curtain_is_not_architecture(self):
  result=validate_inventory({'items':[{'label':'pillow'},{'label':'curtain'},{'label':'window'}]})
  self.assertEqual([x['label'] for x in result['items']],['curtain']);self.assertEqual(result['grouped_parts'][0]['label'],'pillow')
 def test_shelf_level_and_wall_attachment(self):
  plan={'room':{'size':[6,3,6]},'objects':[dict(id='shelf',support='floor',dimensions=[1,2,.4]),dict(id='book',support='shelf',support_fraction=.5,dimensions=[.1,.2,.1]),dict(id='blind',support='floor',mount_bottom_height=2.,dimensions=[1,.5,.02])]}
  resolve_supports(plan);self.assertEqual(plan['objects'][1]['bottom_y'],.5);self.assertEqual(plan['objects'][2]['bottom_y'],-.5)
 def test_hierarchical_masks_can_be_selected_without_weakening_unrelated_conflicts(self):
  parent=np.ones((10,10),bool);child=np.zeros_like(parent);child[3:7,3:7]=True
  selected,_=assign(np.array([[.9,-1],[-1,.9]]),[parent,child],related_objects=[(0,1)]);self.assertEqual(selected,{0:0,1:1})


class CompletenessAuditTest(unittest.TestCase):
 def test_window_retained_as_architecture(self):
  from worldgs.visible_inventory import validate_inventory
  value=validate_inventory(dict(items=[dict(label='window'),dict(label='window frame'),dict(label='curtain')]))
  self.assertEqual({x['label'] for x in value['architecture_items']},{'window','window frame'})
  self.assertEqual([x['label'] for x in value['items']],['curtain'])
 def test_unmodeled_window_fails_even_if_all_furniture_exists(self):
  import tempfile,json
  from pathlib import Path
  from worldgs.visible_inventory import audit_scene_elements
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'planning').mkdir()
   plan=dict(room={},architecture_inventory=[dict(label='window',confirmed_count=1)])
   with self.assertRaisesRegex(ValueError,'no scene representation'):audit_scene_elements(plan,[dict(name='room_2_1')],root)
   self.assertEqual(json.loads((root/'planning/scene_element_coverage.json').read_text())['missing'],['window'])
 def test_window_requires_both_plan_and_mesh(self):
  import tempfile
  from pathlib import Path
  from worldgs.visible_inventory import audit_scene_elements
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'planning').mkdir()
   plan=dict(room=dict(window=dict(width=1)),architecture_inventory=[dict(label='window frame',confirmed_count=1)])
   with self.assertRaises(ValueError):audit_scene_elements(plan,[],root)
   self.assertTrue(audit_scene_elements(plan,[dict(name='window_frame')],root)['passed'])
