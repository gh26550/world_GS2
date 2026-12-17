import unittest
from worldgs.semantic_plan import normalize_support_relations
class SupportNormalizationTest(unittest.TestCase):
 def plan(self,support='floor',target='shelf'):
  return dict(objects=[dict(id='lamp',support=support),dict(id='shelf',support='floor')],relations=[dict(subject='lamp',relation='on',object=target)])
 def test_on_is_explicit_contact(self):
  p=normalize_support_relations(self.plan());self.assertEqual(p['objects'][0]['support'],'shelf');self.assertEqual(p['relations'],[])
 def test_conflicting_parent_rejected(self):
  with self.assertRaises(ValueError):normalize_support_relations(self.plan('desk'))
 def test_unknown_target_rejected(self):
  with self.assertRaises(ValueError):normalize_support_relations(self.plan(target='unknown'))
 def test_self_support_rejected(self):
  with self.assertRaises(ValueError):normalize_support_relations(self.plan(target='lamp'))
 def test_other_relations_retained(self):
  p=self.plan();p['relations'].append(dict(subject='lamp',relation='next_to',object='shelf'))
  self.assertEqual(len(normalize_support_relations(p)['relations']),1)

class SupportHeightTest(unittest.TestCase):
 def plan(self):
  return dict(room=dict(size=[6,3,6]),objects=[dict(id='shelf',support='floor',dimensions=[1,.9,.35]),dict(id='book',support='shelf',dimensions=[.2,.03,.28],mount_bottom_height=.45)])
 def test_absolute_shelf_level_is_preserved(self):
  from worldgs.semantic_plan import resolve_supports
  p=self.plan();resolve_supports(p);self.assertAlmostEqual(p['objects'][1]['support_fraction'],.5);self.assertAlmostEqual(p['objects'][1]['bottom_y'],1.05)
 def test_inconsistent_relative_height_rejected(self):
  from worldgs.semantic_plan import resolve_supports
  p=self.plan();p['objects'][1]['support_fraction']=.8
  with self.assertRaisesRegex(ValueError,'Conflicting'):resolve_supports(p)
