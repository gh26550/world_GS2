import unittest,copy,json
from worldgs.architecture_contract import require_architecture,recover_architecture
class ArchitectureContractTest(unittest.TestCase):
 def plan(self):return dict(room=dict(size=[6,3,6],floor='tile',walls='paint',ceiling='plaster'),objects=[dict(id='table')],requirements=[dict(text='one large window',object_ids=[],kind='architecture')])
 def test_ledger_without_geometry_is_not_enough(self):
  with self.assertRaisesRegex(ValueError,'Window geometry missing'):require_architecture(self.plan(),'a large window')
 def test_recovery_changes_only_missing_architecture(self):
  p=self.plan();before=copy.deepcopy(p['objects']);calls=[]
  def ask(messages,limit):calls.append(messages);return json.dumps(dict(window=dict(x=.3,width=2.1,sill=.7,height=1.8)))
  recover_architecture(p,'one large window',[],'window on back wall',ask)
  self.assertEqual(p['objects'],before);self.assertEqual(p['room']['window']['x'],.3);self.assertEqual(len(calls),1);self.assertIn('room.window',p['requirements'][0]['architecture'])
 def test_existing_geometry_does_not_get_regenerated(self):
  p=self.plan();p['room']['window']=dict(x=0,width=2,sill=.7,height=1.8)
  def forbidden(*args):raise AssertionError('Redundant planning')
  recover_architecture(p,'one large window',[],None,forbidden)
 def test_invalid_repair_is_rejected_without_clipping(self):
  p=self.plan()
  with self.assertRaises(ValueError):recover_architecture(p,'one large window',[],None,lambda *args:'{"window":{"x":100,"width":2,"sill":0.7,"height":1.8}}')
  self.assertNotIn('window',p['room'])
 def test_no_window_requirement_adds_no_window(self):
  p=self.plan();recover_architecture(p,'a windowless room',[],None,lambda *args:(_ for _ in ()).throw(AssertionError('invented window')));self.assertNotIn('window',p['room'])
 def test_unsupported_representation_stays_a_failure(self):
  with self.assertRaises(ValueError):recover_architecture(self.plan(),'one window',[],None,lambda *args:'{"unsupported":"multiple required wall openings"}')
 def test_confirmed_image_window_requires_geometry(self):
  with self.assertRaises(ValueError):require_architecture(self.plan(),'a room',[dict(label='window',confirmed_count=1)])
