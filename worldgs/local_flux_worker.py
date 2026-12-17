"""Worker in the local ComfyUI environment. Never routes to hosted nodes."""
import asyncio,importlib.util,json,sys,hashlib

_UPLOAD_CACHE={}

async def upload_cached(client,path):
    path=Path(path)
    key=(client.base_url,hashlib.sha256(path.read_bytes()).hexdigest())
    if key not in _UPLOAD_CACHE:_UPLOAD_CACHE[key]=await client.upload_image(path)
    return _UPLOAD_CACHE[key]

from PIL import Image
from pathlib import Path

def geometry_appearance_start(workflow,request):
    # No rendered RGB image contributes to initial latent or conditioning.
    size=int(request['size'])
    workflow['92:113']['inputs']['width']=size
    workflow['92:113']['inputs']['height']=size
    workflow['92:102']['inputs']['width']=size
    workflow['92:102']['inputs']['height']=size
    workflow['92:104']['inputs']['latent_image']=['92:113',0]
    workflow['92:104']['inputs']['sigmas']=['92:102',0]
    for side,conditioning in [('positive','92:109'),('negative','92:86')]:
        workflow['worldgs_style_'+side]={'class_type':'ReferenceLatent',
            'inputs':{'conditioning':[conditioning,0],'latent':['92:130',0]}}
    return 'worldgs_style_positive','worldgs_style_negative'


def prune_graph(workflow,output='122'):
    used=set()
    def visit(key):
        if key in used:return
        used.add(key)
        for value in workflow[key].get('inputs',{}).values():
            if isinstance(value,list) and len(value)==2 and isinstance(value[0],str) and value[0] in workflow:visit(value[0])
    visit(output)
    return {k:v for k,v in workflow.items() if k in used}


def configure_sampling(workflow,request):
    options=request.get('generation_options') or {}
    if 'sampling_steps' in options:
        steps=int(options['sampling_steps'])
        if not 1<=steps<=50:raise ValueError('sampling_steps must be between 1 and 50')
        workflow['92:102']['inputs']['steps']=steps


def constrain_structure(workflow, request):
    """Use the rendered guide as the image-to-image initial condition."""
    if request.get('kind') != 'structure':
        return
    options=request.get('generation_options') or {}
    denoise=float(options.get('denoise',.35))
    if not .05<=denoise<=1.:
        raise ValueError('Structure denoise must be between .05 and 1.')
    steps=int(workflow['92:102']['inputs']['steps'])
    skip=min(steps-1,max(0,round(steps*(1-denoise))))
    workflow['worldgs_sigmas']={
        'class_type':'SplitSigmas',
        'inputs':{'sigmas':['92:102',0],'step':skip}}
    workflow['92:104']['inputs']['sigmas']=['worldgs_sigmas',1]
    workflow['92:104']['inputs']['latent_image']=['92:127',0]


async def run(request):
    from worldgs3 import comfy_client as module
    workflow=json.loads(Path(request['workflow']).read_text())
    if request.get('profile')=='base':
        remap={'81':'121','94':'122','92:102':'92:101','92:115':'92:102','92:114':'92:103','92:103':'92:104','92:104':'92:105','92:105':'92:106','92:106':'92:107','92:111':'92:108','92:113':'92:109','92:107':'92:110','92:110':'92:111','92:108':'92:114','92:109':'92:113','92:126':'92:127','92:125':'92:126','92:127':'92:128','92:128':'92:129','92:129':'92:130','92:130':'92:131','92:87':'92:86'}
        converted={}
        for key,node in workflow.items():
            for name,value in node['inputs'].items():
                if isinstance(value,list) and len(value)==2 and isinstance(value[0],str):node['inputs'][name]=[remap.get(value[0],value[0]),value[1]]
            converted[remap.get(key,key)]=node
        workflow=converted
    allowed={'LoadImage','SaveImage','KSamplerSelect','Flux2Scheduler','CFGGuider','SamplerCustomAdvanced','VAEDecode','RandomNoise','UNETLoader','CLIPLoader','CLIPTextEncode','ConditioningZeroOut','EmptyFlux2LatentImage','GetImageSize','VAEEncode','ReferenceLatent','VAELoader','ImageScaleToTotalPixels','SplitSigmas','ImageToMask','SetLatentNoiseMask'}
    if any(n['class_type'] not in allowed for n in workflow.values()):raise ValueError('Only the audited local FLUX graph is allowed')
    separated=(request.get('generation_options') or {}).get('conditioning')=='geometry_appearance_v1'
    if separated and not (request.get('depth_guide') and request.get('edge_guide')):raise ValueError('Separated conditioning requires both depth and boundaries')
    async with module.ComfyUIClient(host='127.0.0.1',port=request['port']) as client:
        guide=await upload_cached(client,Path(request['guide'])) if not separated else None
        style=await upload_cached(client,Path(request['style']))
        workflow['76']['inputs']['image']=guide;workflow['121']['inputs']['image']=style;workflow['92:109']['inputs']['text']=('Refine Image 1 into a realistic photograph of the SAME camera view. Keep all silhouettes, perspective, object positions, orientations and occlusions of Image 1. Image 2 is the room identity and material reference from another viewpoint. Image 3, when present, is depth geometry, never a color reference. Do not copy the camera of Image 2. '+request['prompt']+' '+(request.get('appearance') or ''));workflow['92:106']['inputs']['noise_seed']=request['seed']
        workflow['92:111']['inputs']['megapixels']=request['size']**2/1e6;workflow['92:85']['inputs']['megapixels']=request['size']**2/1e6
        previous_positive='92:131';previous_negative='92:129'
        if (request.get('generation_options') or {}).get('conditioning')=='target_camera_v1':
            workflow['92:109']['inputs']['text']=('Edit Image 1 into one realistic photograph, at EXACTLY the camera and composition of Image 1. Image 1 is the target-camera reconstruction; preserve its perspective, visible object positions, silhouettes, orientation and occlusion. Image 2 is an UNORDERED shuffled atlas of material patches from the original photograph, NOT a room view: use colors and materials only, never render a collage or rearrange objects. Image 3 is target-camera depth and Image 4 is target-camera boundaries. Improve surface detail, contact shadows and lighting while preserving the target camera. '+request['prompt'])
        if separated:
            previous_positive,previous_negative=geometry_appearance_start(workflow,request)
            workflow['92:109']['inputs']['text']=('Create one photorealistic interior photograph. Image 1 is the original room photograph: use ONLY its observed materials, surface finishes, color palette and illumination. Do NOT copy its camera or framing. Image 2 is the target-camera mesh DEPTH MAP: obey its perspective, planes, object positions, scale, silhouettes and occlusion. Image 3 is the target-camera BOUNDARY MAP: obey the spatial boundaries. The depth and edge images describe geometry ONLY; their gray or black colors are not appearance. Render the actual materials, lighting gradients and contact shadows present in the source photograph; no flat CG shader, procedural stripes or diagrams. Keep every floor/wall boundary and furniture footprint aligned with the geometry maps. Output exactly one RGB photograph. '+request['prompt']+' '+(request.get('appearance') or ''))
        workflow['92:103']['inputs']['positive']=[previous_positive,0];workflow['92:103']['inputs']['negative']=[previous_negative,0]
        for role in (['depth_guide','edge_guide'] if separated else ['depth_guide','edge_guide','previous']):
            if not request.get(role):continue
            filename=await upload_cached(client,Path(request[role]));prefix='worldgs_'+role
            workflow[prefix+'_load']={'class_type':'LoadImage','inputs':{'image':filename}}
            workflow[prefix+'_scale']={'class_type':'ImageScaleToTotalPixels','inputs':{'image':[prefix+'_load',0],'upscale_method':'lanczos','megapixels':request['size']**2/1e6,'resolution_steps':1}}
            workflow[prefix+'_encode']={'class_type':'VAEEncode','inputs':{'pixels':[prefix+'_scale',0],'vae':['92:110',0]}}
            for side,base in [('positive',previous_positive),('negative',previous_negative)]:
                key=prefix+'_'+side;workflow[key]={'class_type':'ReferenceLatent','inputs':{'conditioning':[base,0],'latent':[prefix+'_encode',0]}};workflow['92:103']['inputs'][side]=[key,0]
            previous_positive=prefix+'_positive';previous_negative=prefix+'_negative'
        if request.get('kind')=='front':
            workflow['92:103']['inputs']['positive']=['92:109',0];workflow['92:103']['inputs']['negative']=['92:86',0]
        if request.get('kind')=='front':
            workflow['92:109']['inputs']['text']=request['prompt']
        configure_sampling(workflow,request)
        if not separated:constrain_structure(workflow,request)
        options=request.get('generation_options') or {}
        if options.get('region_noise_mask'):
            if not options.get('edit_mask'):raise ValueError('Region noise requires an edit mask')
            filename=await upload_cached(client,Path(options['edit_mask']))
            workflow['worldgs_region_load']={'class_type':'LoadImage','inputs':{'image':filename}}
            workflow['worldgs_region_mask']={'class_type':'ImageToMask','inputs':{'image':['worldgs_region_load',0],'channel':'red'}}
            workflow['worldgs_region_latent']={'class_type':'SetLatentNoiseMask','inputs':{'samples':workflow['92:104']['inputs']['latent_image'],'mask':['worldgs_region_mask',0]}}
            workflow['92:104']['inputs']['latent_image']=['worldgs_region_latent',0]
        workflow['122']['inputs']['filename_prefix']='worldgs_room_local'
        if separated:workflow=prune_graph(workflow)
        Path(request['output']+'.workflow.json').write_text(json.dumps(workflow,indent=2))
        images=await client.generate(workflow,timeout=1800)
        if len(images)!=1:raise RuntimeError('Expected exactly one local photograph')
        result=images[0].convert('RGB')
        if result.size!=(request['size'],request['size']):
            raise ValueError('FLUX changed requested image calibration')
        options=request.get('generation_options') or {}
        if separated:result.save(str(Path(request['output']).with_suffix(''))+'_raw.png')
        if options.get('preserve_observed') and options.get('edit_mask'):
            import numpy as np
            pixels=np.asarray(result).copy()
            known=np.asarray(Image.open(options['edit_mask']))==0
            guide=np.asarray(Image.open(request['guide']).convert('RGB'))
            pixels[known]=guide[known]
            result=Image.fromarray(pixels)
        result.save(request['output'])

if __name__=='__main__':asyncio.run(run(json.loads(Path(sys.argv[1]).read_text())))
