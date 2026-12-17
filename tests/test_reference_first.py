import asyncio,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from worldgs.scene_policy import reference_snapshot
class ReferenceFirstTest(unittest.TestCase):
 def test_handoff_keeps_mesh_and_floor_bytes(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);src=root/'src';src.mkdir();(src/'materials').mkdir();(src/'materials/floor.png').write_bytes(b'original carpet material');(src/'scene_mesh.glb').write_bytes(b'image grounded mesh')
   dst=reference_snapshot(src,root/'dst')
   self.assertEqual((dst/'scene_mesh.glb').read_bytes(),b'image grounded mesh')
   self.assertEqual((dst/'materials/floor.png').read_bytes(),b'original carpet material')
   (src/'scene_mesh.glb').write_bytes(b'changed')
   with self.assertRaisesRegex(ValueError,'changed'):reference_snapshot(src,dst)
 def test_missing_architecture_is_reported_without_gate(self):
  from worldgs.visible_inventory import audit_scene_elements
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'planning').mkdir()
   result=audit_scene_elements(dict(room={},architecture_inventory=[dict(label='window',confirmed_count=1)]),[],p,raise_on_missing=False)
   self.assertFalse(result['passed']);self.assertEqual(result['missing'],['window'])
 def test_actual_separated_graph_does_not_reintroduce_proxy_latent(self):
  from worldgs import local_flux_worker
  local_flux_worker._UPLOAD_CACHE.clear()
  import types,sys
  comfy_client=types.ModuleType("worldgs3.comfy_client")
  root=Path(local_flux_worker.__file__).resolve().parent.parent
  workflow=root/'backends/workflows/image_flux2_klein_image_edit_9b_base_iterative.json'
  captured={};uploads=[]
  class Client:
   base_url='mock://reference-first'
   def __init__(self,**kw):pass
   async def __aenter__(self):return self
   async def __aexit__(self,*a):pass
   async def upload_image(self,path):uploads.append(path.name);return path.name
   async def generate(self,graph,timeout):captured.update(graph);return [Image.new('RGB',(64,64))]
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)
   for name in ['guide','style','depth','edges']:Image.new('RGB',(64,64),(len(name)*20,0,0)).save(p/(name+'.png'))
   request=dict(workflow=str(workflow),profile='base',kind='structure',size=64,port=0,guide=str(p/'guide.png'),style=str(p/'style.png'),depth_guide=str(p/'depth.png'),edge_guide=str(p/'edges.png'),prompt='A room with carpet',seed=1,output=str(p/'out.png'),generation_options=dict(conditioning='geometry_appearance_v1',sampling_steps=20,denoise=.65))
   comfy_client.ComfyUIClient=Client
   with patch.dict(sys.modules,{'worldgs3.comfy_client':comfy_client}):asyncio.run(local_flux_worker.run(request))
   self.assertEqual(captured['92:104']['inputs']['latent_image'],['92:113',0])
   self.assertEqual(captured['92:104']['inputs']['sigmas'],['92:102',0])
   self.assertNotIn('guide.png',uploads);self.assertNotIn('76',captured)
   self.assertIn('worldgs_depth_guide_positive',captured);self.assertIn('worldgs_edge_guide_positive',captured)

 def test_target_camera_graph_anchors_the_requested_camera(self):
  from worldgs import local_flux_worker
  local_flux_worker._UPLOAD_CACHE.clear()
  import types,sys
  comfy_client=types.ModuleType("worldgs3.comfy_client")
  root=Path(local_flux_worker.__file__).resolve().parent.parent
  workflow=root/'backends/workflows/image_flux2_klein_image_edit_9b_base_iterative.json'
  captured={};uploads=[]
  class Client:
   base_url='mock://reference-first'
   def __init__(self,**kw):pass
   async def __aenter__(self):return self
   async def __aexit__(self,*a):pass
   async def upload_image(self,path):uploads.append(path.name);return path.name
   async def generate(self,graph,timeout):captured.update(graph);return [Image.new('RGB',(64,64))]
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)
   for name in ['guide','style','depth','edges']:Image.new('RGB',(64,64),(len(name)*20,0,0)).save(p/(name+'.png'))
   request=dict(workflow=str(workflow),profile='base',kind='structure',size=64,port=0,guide=str(p/'guide.png'),style=str(p/'style.png'),depth_guide=str(p/'depth.png'),edge_guide=str(p/'edges.png'),prompt='A room with carpet',seed=1,output=str(p/'out.png'),generation_options=dict(conditioning='target_camera_v1',sampling_steps=20,denoise=.65))
   comfy_client.ComfyUIClient=Client
   with patch.dict(sys.modules,{'worldgs3.comfy_client':comfy_client}):asyncio.run(local_flux_worker.run(request))
   self.assertEqual(captured['92:104']['inputs']['latent_image'],['92:127',0])
   self.assertEqual(captured['92:104']['inputs']['sigmas'],['worldgs_sigmas',1])
   self.assertIn('guide.png',uploads);self.assertIn('76',captured)
   self.assertIn('UNORDERED shuffled atlas',captured['92:109']['inputs']['text'])
   self.assertIn('worldgs_depth_guide_positive',captured);self.assertIn('worldgs_edge_guide_positive',captured)

 def test_material_atlas_keeps_pixels_but_removes_original_order(self):
  import numpy as np
  from worldgs.appearance_reference import appearance_atlas
  pixels=np.arange(64*64*3,dtype=np.uint32).reshape(64,64,3).astype(np.uint8)
  # Make every source tile a distinct color so a shuffle changes layout.
  for y in range(8):
   for x in range(8):pixels[y*8:(y+1)*8,x*8:(x+1)*8]=[y*30,x*30,(y+x)*15]
  atlas=np.asarray(appearance_atlas(Image.fromarray(pixels),11010))
  self.assertFalse(np.array_equal(atlas,pixels))
  self.assertEqual(sorted(map(tuple,atlas.reshape(-1,3))),sorted(map(tuple,pixels.reshape(-1,3))))

 def test_teacher_context_excludes_initial_camera_and_hidden_furniture(self):
  import numpy as np
  from worldgs3.conditioning import target_camera_context
  plan=dict(prompt='A room, wide angle from the doorway',room=dict(floor='oak'),objects=[dict(id='chair',label='chair',description='A blue chair'),dict(id='bed',label='bed',description='A hidden bed')])
  context=target_camera_context(plan,[dict(name='chair'),dict(name='bed')],np.array([0,1]),np.array([[0,-1]]))
  self.assertIn('blue chair',context);self.assertIn('oak',context)
  self.assertNotIn('doorway',context);self.assertNotIn('hidden bed',context)
