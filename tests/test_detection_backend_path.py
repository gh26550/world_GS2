import json,os,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from worldgs.modern_detection import detect
class DetectionBackendPathTest(unittest.TestCase):
 def test_request_uses_configured_backend(self):
  def worker(command,**kwargs):
   request=json.loads(Path(command[-1]).read_text());self.assertEqual(request['root'],'/tmp/worldgs3-test-runtime');Path(request['output']).write_text('[]')
  with patch.dict(os.environ,{'WORLDGS_LOCAL_BACKEND':'/tmp/worldgs3-test-runtime'}),patch('worldgs.modern_detection.subprocess.run',side_effect=worker):
   self.assertEqual(detect(Image.new('RGB',(16,16)),['bed']),[])
 def test_default_points_to_this_project(self):
  def worker(command,**kwargs):
   request=json.loads(Path(command[-1]).read_text());self.assertEqual(request['root'],str((Path(__file__).resolve().parent.parent/'backends/runtime').resolve()));Path(request['output']).write_text('[]')
  with patch.dict(os.environ,{},clear=True),patch('worldgs.modern_detection.subprocess.run',side_effect=worker):
   self.assertEqual(detect(Image.new('RGB',(16,16)),['bed']),[])
