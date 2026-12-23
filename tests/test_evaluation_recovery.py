import json,tempfile,unittest
from pathlib import Path
from experiments.evaluate_generality import recover_inputs
class RecoveryTest(unittest.TestCase):
 def test_copy_preserves_binary_inputs_and_rebases_metadata_only(self):
  with tempfile.TemporaryDirectory() as t:
   source=Path(t)/'old';out=Path(t)/'new';source.mkdir();(out/'results').mkdir(parents=True);cases=[dict(id='a',prompt='prompt')];settings=dict(seed=1)
   (source/'protocol.json').write_text(json.dumps(dict(cases=cases,settings=settings)));folder=source/'results/a_proposals_front';folder.mkdir(parents=True);(folder/'source.png').write_bytes(b'unchanged image');(folder/'record.json').write_text(json.dumps(dict(path=str(source/'x'))))
   result=recover_inputs(source,out,cases,settings);self.assertEqual(len(result['cases']),1);self.assertEqual((out/'results/a_proposals_front/source.png').read_bytes(),b'unchanged image');self.assertEqual(json.loads((out/'results/a_proposals_front/record.json').read_text())['path'],str(out/'x'));self.assertEqual(json.loads((folder/'record.json').read_text())['path'],str(source/'x'))
