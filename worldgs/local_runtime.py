"""Local FLUX.2 editing plus isolated Depth Anything 3 inference."""
import json,os,socket,subprocess,time,urllib.request
from pathlib import Path

class LocalRuntime:
    def __init__(self,folder,backend_root=None,port=8197,image_model="base"):
        self.root=Path(backend_root or os.environ.get('WORLDGS_LOCAL_BACKEND',str(Path(__file__).resolve().parent.parent/'backends/runtime'))).resolve();self.folder=Path(folder);self.port=port;self.proc=None;self.log=None
        self.comfy_python=Path(os.environ.get('WORLDGS_COMFY_PYTHON',str(Path.home()/'miniforge/envs/worldmesh-comfy/bin/python')));self.depth_python=Path(os.environ.get('WORLDGS_DEPTH_PYTHON',str(Path.home()/'.venvs/world-gs2-models/bin/python')))
        if image_model not in ['controlnet','base','distilled']:raise ValueError('Use controlnet, base or distilled local profile')
        self.image_model=image_model
        self.model_workers={}
        self.layout_device=os.environ.get('WORLDGS_LAYOUT_DEVICE','cpu')
        self.workflow=self.root/('comfyui/scenes_workflows/image_flux2_klein_image_edit_9b_base_iterative.json' if image_model=='base' else 'comfyui/scenes_workflows/image_flux2_klein_image_edit_9b_distilled_iterative_api.json')
    def preflight(self):
        if self.image_model=='controlnet':
            raise ValueError('World-GS 2 uses the FLUX.2 image backend')
        required=[self.comfy_python,self.depth_python,self.workflow,self.root/'comfyui/main.py',self.root/('comfyui/models/diffusion_models/flux-2-klein-base-9b-fp8.safetensors' if self.image_model=='base' else 'comfyui/models/diffusion_models/flux-2-klein-9b-fp8.safetensors'),self.root/'comfyui/models/text_encoders/qwen_3_8b_fp8mixed.safetensors',self.root/'comfyui/models/vae/flux2-vae.safetensors']
        missing=[str(p) for p in required if not p.is_file()]
        if missing:raise FileNotFoundError('Missing local dependencies: '+str(missing))
        return dict(image_model=('black-forest-labs/FLUX.2-klein-base-9b-fp8' if self.image_model=='base' else 'black-forest-labs/FLUX.2-klein-9b-fp8'),depth_model='depth-anything/DA3-LARGE',runtime='local FLUX.2 ComfyUI + DA3',memory_management=os.environ.get('WORLDGS_COMFY_VRAM','low'),model_files=[dict(path=str(p),bytes=p.stat().st_size) for p in required[-4:]],workflow=str(self.workflow),host='127.0.0.1',port=self.port)
    def start(self):
        self.preflight();self.folder.mkdir(parents=True,exist_ok=True)
        if self.image_model=='controlnet':return
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);sock.bind(('127.0.0.1',self.port))
        vram=os.environ.get('WORLDGS_COMFY_VRAM','low')
        if vram not in ('low','normal'):raise ValueError('Use low or normal VRAM management')
        self.log=(self.folder/'comfyui.log').open('a');self.proc=subprocess.Popen([str(self.comfy_python),str(self.root/'comfyui/main.py'),'--listen','127.0.0.1','--port',str(self.port),'--normalvram' if vram=='normal' else '--lowvram'],cwd=self.root/'comfyui',stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(120):
            if self.proc.poll() is not None:raise RuntimeError('Local ComfyUI stopped; inspect '+str(self.folder/'comfyui.log'))
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/system_stats',timeout=2):return
            except (OSError,TimeoutError):time.sleep(1)
        raise TimeoutError('Local ComfyUI startup timed out')
    def free(self):
        if self.image_model=='controlnet':return
        req=urllib.request.Request(f'http://127.0.0.1:{self.port}/free',data=b'{"unload_models":true,"free_memory":true}',headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=30):pass
    def worker(self,python,script,request,record):
        record=Path(record);record.write_text(json.dumps(request,indent=2));env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
        started=time.monotonic()
        with record.with_suffix('.log').open('w') as log:subprocess.run([str(python),str(Path(__file__).with_name(script)),str(record)],cwd=self.root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        self.timing(script,time.monotonic()-started,str(record))
    def persistent_worker(self,python,script,request,record):
        record=Path(record);record.write_text(json.dumps(request,indent=2));done=record.with_suffix('.done.json')
        if done.exists():done.unlink()
        if script not in self.model_workers:
            self.folder.mkdir(parents=True,exist_ok=True);log=(self.folder/(script+'.server.log')).open('a');env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
            env['WORLDGS_KEEP_MODELS_ON_GPU']='1'
            proc=subprocess.Popen([str(python),str(Path(__file__).with_name('local_image_server.py' if script=='local_flux_worker.py' else 'local_model_server.py')),str(Path(__file__).with_name(script))],cwd=self.root,env=env,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True)
            self.model_workers[script]=(proc,log)
        proc,_=self.model_workers[script]
        if proc.poll() is not None:raise RuntimeError('Local model worker stopped: '+script)
        proc.stdin.write(json.dumps(dict(request=str(record),done=str(done)))+'\n');proc.stdin.flush();started=time.monotonic()
        while not done.exists():
            if proc.poll() is not None:raise RuntimeError('Local model worker stopped: '+script)
            if time.monotonic()-started>1800:raise TimeoutError('Local model request timed out: '+script)
            time.sleep(.1)
        result=json.loads(done.read_text())
        self.timing(script,time.monotonic()-started,str(record))
        if not result.get('success'):raise RuntimeError(result.get('error','Local model failed'))
    def generate(self,guide,style,prompt,seed,output,size,kind='edit',previous=None,depth_guide=None,visible_labels=None,appearance=None,edge_guide=None,generation_options=None):
        request=dict(generation_policy='mesh_i2i_v2',backend_root=str(self.root),workflow=str(self.workflow),port=self.port,guide=str(guide),style=str(style),prompt=prompt,seed=seed,output=str(output),size=size,visible_labels=visible_labels,appearance=appearance,edge_guide=str(edge_guide) if edge_guide else None,profile=self.image_model,kind=kind,previous=str(previous) if previous else None,depth_guide=str(depth_guide) if depth_guide else None)
        options=dict(generation_options or {})
        if kind=='structure':
            noise_key='WORLDGS_TEACHER_DENOISE' if self.image_model==os.environ.get('WORLDGS_TEACHER_PROFILE') else 'WORLDGS_STRUCTURE_DENOISE'
            options.setdefault('denoise',float(os.environ.get(noise_key,os.environ.get('WORLDGS_STRUCTURE_DENOISE','.35'))))
            if self.image_model==os.environ.get('WORLDGS_TEACHER_PROFILE') and os.environ.get('WORLDGS_TEACHER_STEPS'):
                options.setdefault('sampling_steps',int(os.environ['WORLDGS_TEACHER_STEPS']))
        if options:request['generation_options']=options
        import hashlib
        inputs=[guide,style,depth_guide,edge_guide,(generation_options or {}).get('edit_mask')]
        request['input_sha256']={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in inputs if p and Path(p).is_file()}
        record=Path(output).with_suffix('.request.json')
        done=record.with_suffix('.done.json')
        persistent_images=os.environ.get('WORLDGS_PERSISTENT_IMAGES','0')=='1'
        complete=(self.image_model!='controlnet' and not persistent_images) or (done.is_file() and json.loads(done.read_text()).get('success',False))
        if Path(output).is_file() and record.is_file() and complete and json.loads(record.read_text())==request:return
        if self.image_model=='controlnet':
            import sys
            self.persistent_worker(sys.executable,'local_control_worker.py',request,record)
        elif persistent_images:self.persistent_worker(self.comfy_python,'local_flux_worker.py',request,record)
        else:self.worker(self.comfy_python,'local_flux_worker.py',request,record)
    def timing(self,stage,seconds,record):
        self.folder.mkdir(parents=True,exist_ok=True)
        with (self.folder/'timings.jsonl').open('a') as log:
            log.write(json.dumps(dict(stage=stage,seconds=seconds,request=record))+'\n')

    def depth(self,image,focal_px,output):
        import hashlib
        request=dict(image=str(image),focal_px=float(focal_px),output=str(output),device='cuda',
                     model='depth-anything/DA3-LARGE',
                     image_sha256=hashlib.sha256(Path(image).read_bytes()).hexdigest())
        record=Path(output).with_suffix('.request.json')
        done=record.with_suffix('.done.json')
        if Path(output).is_file() and record.is_file() and done.is_file():
            if json.loads(record.read_text())==request and json.loads(done.read_text()).get('success'):
                return
        # Keep FLUX resident. DA3 fits alongside the FP8 generator on this GPU.
        self.persistent_worker(self.depth_python,'local_depth_worker.py',request,record)

    def layout(self,image,objects,output):
        python=Path(os.environ.get('WORLDGS_SAM3_PYTHON',str(Path.home()/'miniforge/envs/worldmesh-sam3/bin/python')))
        visible=[o['label'] for o in objects]
        focused=os.environ.get('WORLDGS_FOCUSED_LABELS','0')=='1'
        labels=list(dict.fromkeys(visible+([] if focused else ['sofa','chair','table','bookshelf','bed','cabinet','rug','window'])))
        request=dict(detector_policy='class_aware_nms_v2',root=str(self.root),image=str(image),labels=labels,
                     confidence=.35,max_detections=32,device=self.layout_device,output=str(output))
        try:
            self.persistent_worker(python,'sam_detection_worker.py',request,
                                   Path(output).with_suffix('.request.json'))
        except RuntimeError as error:
            if self.layout_device!='cuda' or 'out of memory' not in str(error).lower():raise
            # Other GPU users can change free memory between frames. Release
            # only this runtime's detector and continue explicitly on CPU.
            worker=self.model_workers.pop('sam_detection_worker.py',None)
            if worker:
                proc,log=worker
                if proc.poll() is None:proc.kill();proc.wait()
                log.close()
            self.layout_device='cpu';request['device']='cpu'
            print('GPU detector ran out of memory; continuing detection on CPU',flush=True)
            self.persistent_worker(python,'sam_detection_worker.py',request,
                                   Path(output).with_suffix('.request.json'))
        path=Path(output)
        detections=json.loads(path.read_text())
        path.write_text(json.dumps(dict(detections=detections,conflicts=[],device=self.layout_device,labels=labels),indent=2))
    def close(self):
        for proc,log in self.model_workers.values():
            if proc.poll() is None:
                proc.stdin.close()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            log.close()
        self.model_workers.clear()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        if self.log:self.log.close()
    def __enter__(self):
        try:self.start()
        except BaseException:self.close();raise
        return self
    def __exit__(self,*args):self.close()


def np_box(box):return [float(v) for v in box]
