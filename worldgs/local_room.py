from .scene_relations import load_reconstruction_plan
import os
"""Local camera-centred room reference generation with depth verification."""
import gc,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from scipy.ndimage import binary_erosion
from .mesh_scene import MeshRenderer
from .room_cameras import room_camera_plan,augment_coverage,rotational_order
from .room_verification import verify_depth,verify_layout,camera_context,instance_boundaries
from .appearance_geometry import depth_condition,transfer_appearance
from .local_runtime import LocalRuntime
from .reference_config import DEFAULT_CAMERA_COUNT,DEFAULT_RGB_TARGET


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(path,value):Path(path).write_text(json.dumps(value,indent=2))

def load_proxy(src):
    g=np.load(src/'mesh_geometry.npz');layout=json.loads((src/'layout.json').read_text());mesh=trimesh.Trimesh(g['vertices'],g['faces'],process=False);colors=[]
    for c in layout['components']:
        part=trimesh.load(src/'meshes'/(c['name']+'.glb'),force='mesh',process=False)
        if part.visual.kind=='texture':part.visual=part.visual.to_color()
        colors.append(part.visual.face_colors)
    mesh.visual.face_colors=np.concatenate(colors);return mesh,layout,g['owners']

def create_local_proxy(prompt,output,size=512,views=16,seed=0,front_image=None,room_size=None,resume=False,planner_model=None):
    from .learned_scene import generate_learned_scene
    from .proxy_completion import complete_proxy
    folder=Path(output).resolve();front_folder=folder.with_name(folder.name+'_front');scaffold=folder.with_name(folder.name+'_scaffold');completed=folder.with_name(folder.name+'_proxy')
    if not front_image:
        front_folder.mkdir(parents=True,exist_ok=True);front_image=front_folder/'source.png';front_request=dict(prompt=prompt,prompt_policy='original_prompt_only_v1',seed=seed,size=size,model='black-forest-labs/FLUX.2-klein-base-9b-fp8')
        if front_image.exists():
            if not resume or json.loads((front_folder/'request.json').read_text())!=front_request:raise FileExistsError('Existing initial image requires identical --resume')
        else:
            Image.new('RGB',(size,size),'white').save(front_folder/'size_canvas.png')
            with LocalRuntime(front_folder/'logs') as runtime:
                runtime.generate(front_folder/'size_canvas.png',front_folder/'size_canvas.png',prompt,seed,front_image,size,kind='front')
            write(front_folder/'request.json',front_request)
    if resume and os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')=='reference_first_v1' and (completed/'reference_first_snapshot.json').is_file():
        from .scene_policy import resume_reference_snapshot
        from .image_room import image_digest
        expected=dict(prompt=prompt,size=size,views=views,seed=seed,room_size=list(room_size) if room_size else None,planner_model=planner_model,
          mode='image-room',geometry_pipeline_version=21,reconstruction_policy='reference_first_v1',front_image_sha256=image_digest(front_image))
        return resume_reference_snapshot(completed,expected,folder/'source_snapshot.json')
    generate_learned_scene(prompt,scaffold,size,views,seed,room_size,resume,planner_model,image_room=True,front_image=front_image)
    if os.environ.get('WORLDGS_RECONSTRUCTION_POLICY')=='reference_first_v1':
        from .scene_policy import reference_snapshot
        return reference_snapshot(scaffold,completed)
    if not (completed/'scene.json').exists():complete_proxy(scaffold,completed)
    return completed
