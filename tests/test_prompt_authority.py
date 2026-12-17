import unittest,copy
from worldgs.prompt_authority import apply,validate_authority,normalize_audit
from worldgs.room_method import whole_room_prompt
class PromptAuthorityTest(unittest.TestCase):
 def plan(self):
  return dict(objects=[dict(id='chair',label='chair'),dict(id='desk',label='desk')],relations=[dict(subject='chair',relation='in_front_of',object='desk',frame='object')],requirements=[dict(text='chair in front of desk',object_ids=['chair','desk'],source='image_observation')],unsupported=[],assumptions=[])
 def test_original_prompt_is_not_augmented(self):
  text='A room with a chair.  '
  self.assertEqual(whole_room_prompt(text),text)
 def test_inferred_relation_is_not_a_mandatory_condition(self):
  p=apply(self.plan(),'A room with one chair and one desk.')
  self.assertEqual(p['relations'],[]);self.assertEqual(len(p['requirements']),1);self.assertEqual(p['requirements'][0]['text'],'A room with one chair and one desk.');validate_authority(p)
 def test_exact_quote_can_authorize_a_relation(self):
  p=self.plan();p['relations'][0]['source_quote']='chair in front of desk'
  apply(p,'A chair in front of desk.');self.assertEqual(len(p['relations']),1);validate_authority(p)
 def test_fabricated_or_irrelevant_quote_is_not_enough(self):
  p=self.plan();p['relations'][0]['source_quote']='chair and desk'
  apply(p,'A chair and desk.');self.assertEqual(p['relations'],[])
 def test_injection_of_a_new_requirement_is_rejected(self):
  p=apply(self.plan(),'A room.');p['requirements'].append(dict(text='four plants',source='original_prompt',object_ids=[]))
  with self.assertRaises(ValueError):validate_authority(p)
 def test_string_and_dictionary_existing_ids_are_not_missing(self):
  p=self.plan();a=normalize_audit(dict(missing=['chair',dict(id='desk'),'another object'],contradictions=[]),p)
  self.assertEqual(a['missing'],['another object']);self.assertEqual(len(a['rejected_existing_ids']),2);self.assertFalse(a['generation_gate'])
 def test_real_prompt_discrepancy_is_visible_not_claimed_pass(self):
  a=normalize_audit(dict(missing=[],contradictions=['Prompt says two; observed four']),self.plan());self.assertTrue(a['contradictions']);self.assertFalse(a['prompt_adherence_guaranteed']);self.assertFalse(a['generation_gate'])
 def test_evidence_does_not_become_a_requirement(self):
  from worldgs.scene_contract import bind_evidence
  p=apply(dict(objects=[dict(id='chair',label='chair',source_detection_id='det')],relations=[],requirements=[],unsupported=[]),'A room.')
  inventory=[dict(label='chair',inventory_id='inv',instances=[dict(detection_id='det',box=[0,0,2,2],labels=['chair'])])]
  bind_evidence(p,inventory);self.assertEqual(len(p['requirements']),1);self.assertTrue(any(o.get('kind')=='image_evidence' for o in p['observations']));validate_authority(p)
 def test_original_prompt_cannot_change_after_capture(self):
  p=apply(self.plan(),'first')
  with self.assertRaises(ValueError):apply(p,'second')

class InitialPromptHandoffTest(unittest.TestCase):
 def test_production_front_generation_receives_exact_original_prompt(self):
  import tempfile
  from pathlib import Path
  from unittest.mock import patch,MagicMock
  from PIL import Image
  from worldgs.local_room import create_local_proxy
  class Checked(Exception):pass
  text='A simple room with a chair.'
  with tempfile.TemporaryDirectory() as tmp:
   runtime=MagicMock();runtime.__enter__.return_value=runtime
   def generate(*args,**kwargs):
    self.assertEqual(args[2],text);self.assertEqual(kwargs['kind'],'front');Image.new('RGB',(64,64)).save(args[4])
   runtime.generate.side_effect=generate
   with patch('worldgs.local_room.LocalRuntime',return_value=runtime),patch('worldgs.learned_scene.generate_learned_scene',side_effect=Checked),self.assertRaises(Checked):create_local_proxy(text,Path(tmp)/'scene',size=64)
