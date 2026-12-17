import unittest
from worldgs.semantic_plan import complete_json_object,extract_json
class PlannerOutputTest(unittest.TestCase):
 def test_string_braces_are_not_end(self):
  self.assertFalse(complete_json_object('{"description":"brace }", "objects":['))
 def test_closed_fenced_json(self):
  self.assertTrue(complete_json_object('```json\n{"objects":[],"description":"brace }"}'))
 def test_truncation_is_not_repaired(self):
  text='{"objects":[{"label":"chair'
  self.assertFalse(complete_json_object(text))
  with self.assertRaises(ValueError):extract_json(text)
 def test_invalid_control_character_still_fails(self):
  with self.assertRaises(ValueError):extract_json('{"text":"bad\ntext"}')
