import unittest,tempfile
from pathlib import Path
from experiments.evaluate_generality import hashes; from experiments.evaluate_generality import progress
from experiments.generality_metrics import camera_key
class GeneralityEvaluationTest(unittest.TestCase):
 def test_config_mutation_invalidates_fingerprint(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'config.py').write_text('SEED=1');before=hashes(p);(p/'config.py').write_text('SEED=2');self.assertNotEqual(before,hashes(p))
 def test_static_templates_are_included_in_freeze_manifest(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'worldgs3').mkdir();(p/'worldgs3/camera_review_template.html').write_text('template')
   self.assertIn('worldgs3/camera_review_template.html',hashes(p))
 def test_camera_identity_checks_intrinsics_as_well_as_pose(self):
  a=dict(K=[[1,0,0],[0,1,0],[0,0,1]],transform_matrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
  b=dict(a,K=[[2,0,0],[0,2,0],[0,0,1]])
  self.assertNotEqual(camera_key(a),camera_key(b))
 def test_progress_reports_scaffold_failure_not_starting(self):
  import json
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp)/'case';s=Path(str(out)+'_proposals_scaffold');s.mkdir();(s/'status.json').write_text(json.dumps(dict(stage='failed',error='missing mask')))
   self.assertEqual(progress(out)['stage'],'failed')
