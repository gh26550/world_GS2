import unittest,tempfile,json,sys,importlib.util,builtins
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image
from worldgs.mask_handoff import pack_mask,persist_masks,export_original_masks,file_sha,rgb_sha,reconstruction_signature
from worldgs.front_alignment import source_mask
class MaskHandoffTest(unittest.TestCase):
 def setup_case(self,root):
  image=Image.fromarray(np.arange(73*91*3,dtype=np.uint8).reshape(73,91,3));image.save(root/'source_front.png')
  mask=np.zeros((73,91),bool);mask[10:61,20:70]=True;mask[15:55,30:60]=False;mask[2:70,80]=True
  row=dict(detection_id='det_original',**pack_mask(mask,image,'books'))
  g=persist_masks(dict(detections=[row]),image,root/'planning');d=g['detections'][0]
  folder=root/'assets/book_00';folder.mkdir(parents=True)
  record=dict(source_image='source_front.png',source_sha256=file_sha(root/'source_front.png'),source_box=[.2,.1,.9,.97],source_detection_id=d['detection_id'],source_mask='planning/'+d['mask_path'],source_mask_sha256=d['mask_sha256'],source_mask_rgb_sha256=d['source_rgb_sha256'],source_detection_query='books',mask_handoff_required=True)
  (folder/'source.json').write_text(json.dumps(record))
  return mask,folder,dict(id='book_00',label='book group',folder=str(folder)),record
 def test_lossless_handoff_including_thin_features(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);mask,folder,entry,_=self.setup_case(root);export_original_masks([entry])
   self.assertTrue(np.array_equal(np.asarray(Image.open(folder/'full_scene_mask.png'))>127,mask))
   self.assertTrue(np.array_equal(source_mask(root,dict(id='book_00'),(91,73)),mask))
   meta=json.loads((folder/'segmentation.json').read_text());self.assertEqual(meta['detection_query'],'books')
 def test_segment_worker_never_loads_model_for_original_masks(self):
  with tempfile.TemporaryDirectory() as tmp:
   _,_,entry,_=self.setup_case(Path(tmp));path=Path(__file__).parents[1]/'worldgs/asset_worker.py'
   spec=importlib.util.spec_from_file_location('isolated_asset_worker',path);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
   original=builtins.__import__
   def guarded(name,*a,**k):
    if name=='torch' or name.startswith('sam3'):raise AssertionError('Redundant model call')
    return original(name,*a,**k)
   with patch.dict(sys.modules,{'mask_handoff':sys.modules['worldgs.mask_handoff']}),patch('builtins.__import__',side_effect=guarded):worker.segment(dict(objects=[entry]),Path('/unused/backend'))
 def test_changed_image_is_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);_,_,entry,_=self.setup_case(root);Image.new('RGB',(91,73)).save(root/'source_front.png')
   with self.assertRaisesRegex(ValueError,'Source image changed'):export_original_masks([entry])
 def test_changed_mask_is_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);_,_,entry,record=self.setup_case(root);Image.new('L',(91,73)).save(root/record['source_mask'])
   with self.assertRaisesRegex(ValueError,'Original mask changed'):export_original_masks([entry])
 def test_missing_original_does_not_fall_back_to_box(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);_,folder,entry,record=self.setup_case(root);record.pop('source_mask');(folder/'source.json').write_text(json.dumps(record))
   with self.assertRaisesRegex(ValueError,'handoff missing'):export_original_masks([entry])
 def test_old_comparison_masks_are_not_upsampled(self):
  with tempfile.TemporaryDirectory() as tmp:
   with self.assertRaisesRegex(ValueError,'Original-resolution'):persist_masks(dict(detections=[dict(detection_id='old',mask_bits='')]),Image.new('RGB',(91,73)),Path(tmp))
 def test_duplicate_detection_id_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   _,_,entry,_=self.setup_case(Path(tmp))
   with self.assertRaisesRegex(ValueError,'reused original'):export_original_masks([entry,dict(entry,id='other')])
 def test_signature_tracks_inputs_and_seed(self):
  with tempfile.TemporaryDirectory() as tmp:
   _,folder,entry,_=self.setup_case(Path(tmp));export_original_masks([entry]);a=reconstruction_signature(folder,1)
   self.assertNotEqual(a,reconstruction_signature(folder,2));Image.new('RGB',(30,30)).save(folder/'image.png');self.assertNotEqual(a,reconstruction_signature(folder,1))

class HandoffFollowupTest(unittest.TestCase):
 setup_case=MaskHandoffTest.setup_case
 def test_full_mask_tampering_fails_alignment(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);_,folder,entry,_=self.setup_case(root);export_original_masks([entry]);Image.new('L',(91,73)).save(folder/'full_scene_mask.png')
   with self.assertRaisesRegex(ValueError,'changed after handoff'):source_mask(root,dict(id='book_00'),(91,73))
 def test_outer_cache_rejects_changed_inputs(self):
  from worldgs.mask_handoff import asset_inputs_current
  with tempfile.TemporaryDirectory() as tmp:
   _,folder,entry,_=self.setup_case(Path(tmp));export_original_masks([entry]);(folder/'generated.glb').write_bytes(b'fixture');(folder/'reconstruction_pose.json').write_text('{}')
   (folder/'asset.json').write_text(json.dumps(dict(input_signature=reconstruction_signature(folder,42))))
   self.assertTrue(asset_inputs_current(folder,42,True));self.assertFalse(asset_inputs_current(folder,43,True))
   Image.new('RGB',(20,20)).save(folder/'image.png');self.assertFalse(asset_inputs_current(folder,42,True))
 def test_signature_tracks_original_image_and_mask(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);_,folder,entry,record=self.setup_case(root);export_original_masks([entry]);before=reconstruction_signature(folder,1)
   Image.new('RGB',(91,73),'red').save(root/'source_front.png');self.assertNotEqual(before,reconstruction_signature(folder,1))
 def test_architecture_masks_reused_without_loading_model(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);mask,_,_,record=self.setup_case(root);ref=dict(record,source_mask=str(root/record['source_mask']))
   path=Path(__file__).parents[1]/'worldgs/architecture_masks_worker.py';spec=importlib.util.spec_from_file_location('isolated_architecture_worker',path);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
   def forbidden(_):raise AssertionError('Redundant architecture segmentation')
   request=dict(image=str(root/'source_front.png'),output=str(root/'structure'),existing_masks={key:[ref] for key in ['floor','wall','ceiling','window']})
   with patch.dict(sys.modules,{'mask_handoff':sys.modules['worldgs.mask_handoff']}):report=worker.run(request,model_loader=forbidden)
   self.assertTrue(np.array_equal(np.asarray(Image.open(root/'structure/window.png'))>127,mask));self.assertEqual(report['window']['origin'],'initial detection masks')

class DepthHandoffTest(unittest.TestCase):
 def test_same_source_reuses_depth_and_pointmap(self):
  from worldgs.front_alignment import ensure_front_geometry
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);Image.new('RGB',(16,16),'white').save(folder/'source_front.png')
   def fake(request):
    np.save(request['output'],np.ones((16,16)));np.savez(request['pointmap'],depth=np.ones((16,16)))
   with patch('worldgs.local_depth_worker.run',side_effect=fake) as run:
    ensure_front_geometry(folder);ensure_front_geometry(folder);self.assertEqual(run.call_count,1)
    Image.new('RGB',(16,16),'red').save(folder/'source_front.png');ensure_front_geometry(folder);self.assertEqual(run.call_count,2)
 def test_changed_model_invalidates_depth(self):
  from worldgs.front_alignment import ensure_front_geometry
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);Image.new('RGB',(16,16)).save(folder/'source_front.png')
   def fake(request):
    np.save(request['output'],np.ones((16,16)));np.savez(request['pointmap'],depth=np.ones((16,16)))
   with patch('worldgs.local_depth_worker.run',side_effect=fake) as run:
    ensure_front_geometry(folder)
    with patch.dict('os.environ',{'WORLDGS_DEPTH_MODEL':'test/different'}):ensure_front_geometry(folder)
    self.assertEqual(run.call_count,2)
