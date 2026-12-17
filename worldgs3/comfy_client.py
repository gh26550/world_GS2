"""Minimal local ComfyUI HTTP client. No third-party private method folder."""
import asyncio,io,time,uuid
from PIL import Image
import aiohttp
class ComfyUIClient:
 def __init__(self,host='127.0.0.1',port=8197):self.base_url=f'http://{host}:{port}';self.session=None
 async def __aenter__(self):self.session=aiohttp.ClientSession();return self
 async def __aexit__(self,*args):await self.session.close()
 async def upload_image(self,path):
  data=aiohttp.FormData();data.add_field('image',path.read_bytes(),filename=uuid.uuid4().hex+'.png',content_type='image/png');data.add_field('overwrite','false')
  async with self.session.post(self.base_url+'/upload/image',data=data) as response:
   response.raise_for_status();value=await response.json();return (value.get('subfolder','')+'/' if value.get('subfolder') else '')+value['name']
 async def generate(self,workflow,timeout=1800):
  async with self.session.post(self.base_url+'/prompt',json={'prompt':workflow,'client_id':uuid.uuid4().hex}) as response:
   value=await response.json()
   if response.status!=200:raise RuntimeError('ComfyUI rejected workflow: '+str(value))
   prompt_id=value['prompt_id']
  start=time.monotonic()
  while time.monotonic()-start<timeout:
   async with self.session.get(self.base_url+'/history/'+prompt_id) as response:response.raise_for_status();history=await response.json()
   if prompt_id in history:
    record=history[prompt_id];status=record.get('status',{})
    if status.get('status_str')=='error':raise RuntimeError('ComfyUI execution failed: '+str(status.get('messages')))
    images=[]
    for node in record.get('outputs',{}).values():
     for image in node.get('images',[]):
      async with self.session.get(self.base_url+'/view',params={k:image[k] for k in ['filename','subfolder','type'] if k in image}) as response:
       response.raise_for_status();images.append(Image.open(io.BytesIO(await response.read())).copy())
    if images:return images
    if status.get('completed'):raise RuntimeError('ComfyUI completed without output images')
   await asyncio.sleep(.3)
  raise TimeoutError('ComfyUI generation timeout')
