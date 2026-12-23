import gc
import json
from worldgs.geometry import intrinsics; from worldgs.geometry import camera; from worldgs.geometry import mesh; from worldgs.geometry import render_mesh; from worldgs.geometry import align_depth; from worldgs.geometry import write_obj
"""Adapters for the World-GS 2 local model stack."""
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image


class Models:
    def __init__(self, seed=0):
        self.seed = seed

    def detect(self, image, prompt, labels=None, confidence=.3, text_confidence=.25, max_detections=32):
        from worldgs.modern_detection import detect
        return detect(image, labels or ['bed','chair','table','cabinet','sofa','plant'],
                      confidence,max_detections)

    def depth(self, image):
        from worldgs.local_depth_worker import run
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory)
            image.save(directory/'rgb.png')
            run(dict(image=str(directory/'rgb.png'),output=str(directory/'depth.npy'),focal_px=image.width))
            return np.load(directory/'depth.npy')

    def front(self, prompt, size):
        return self.controlled_complete(prompt,np.full((size,size,3),255,np.uint8),
                                        np.ones((size,size),bool),np.ones((size,size)),0,kind='front')

    def controlled_complete(self, prompt, rgb, missing, depth, index,
                            negative_prompt='', control_strength=1., kind='structure'):
        from worldgs.local_runtime import LocalRuntime
        from worldgs.appearance_geometry import depth_condition
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory)
            Image.fromarray(rgb).save(directory/'guide.png')
            Image.fromarray(depth_condition(depth)).save(directory/'depth.png')
            Image.fromarray(np.uint8(missing)*255).save(directory/'mask.png')
            with LocalRuntime(directory/'logs',image_model='base') as runtime:
                runtime.generate(directory/'guide.png',directory/'guide.png',prompt,
                    self.seed+index,directory/'output.png',rgb.shape[0],kind=kind,
                    depth_guide=directory/'depth.png',
                    generation_options=dict(edit_mask=str(directory/'mask.png'),preserve_observed=True))
            return Image.open(directory/'output.png').convert('RGB').copy()

    def complete(self,prompt,rgb,missing,index):
        return self.controlled_complete(prompt,rgb,missing,np.ones(missing.shape),index)


def generate_legacy(prompt, output, size=512, views=24, seed=0, demo=False):
    if size < 64 or size % 8 or views < 8:
        raise ValueError('size must be >=64 and divisible by 8; views must be >=8')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Use an empty output directory to preserve existing results')
    models = None if demo else Models(seed)
    K = intrinsics(size)
    if demo:
        y, x = np.indices((size, size))
        image = Image.fromarray(np.uint8(np.stack([x/size*200+30, y/size*180+40, np.full_like(x, 110)], -1)))
        depth = np.full((size, size), 3.)
    else:
        image = models.front(prompt, size)
        depth = models.depth(image)
    image.save(output/'front.png')
    np.save(output/'front_depth.npy', depth)
    vertices, faces = mesh(depth, K, camera(0))
    colors = np.asarray(image)[::4, ::4].reshape(-1, 3)
    write_obj(output/'proxy_front.obj', vertices, faces, colors)
    frames = []
    for i in range(views):
        pose = camera(i*360/views)
        if i == 0:
            current = image
            reference = depth
            missing = np.zeros_like(depth, bool)
        else:
            rgb, reference = render_mesh(vertices, faces, colors, K, pose, size)
            missing = reference == 0
            Image.fromarray(rgb).save(output/f'guide_{i:03d}.png')
            if demo:
                # Explicit synthetic geometry for integration testing only.
                current = Image.fromarray(np.where(missing[..., None], np.asarray(image), rgb).astype('uint8'))
                aligned = np.full_like(reference, 3.)
            else:
                current = models.complete(prompt, rgb, missing, i)
                aligned = align_depth(models.depth(current), reference)
            fused = np.where(missing, aligned, reference)
            v, f = mesh(fused, K, pose)
            c = np.asarray(current)[::4, ::4].reshape(-1, 3)
            # Add only newly observed triangles; preserve the existing surface.
            new = missing[::4, ::4].ravel()
            f = f[new[f].all(-1)]
            faces = np.concatenate([faces, f+len(vertices)])
            vertices = np.concatenate([vertices, v])
            colors = np.concatenate([colors, c])
            reference = fused
        name = f'view_{i:03d}.png'
        current.save(output/name)
        np.save(output/f'depth_{i:03d}.npy', reference)
        Image.fromarray(np.uint8(missing)*255).save(output/f'mask_{i:03d}.png')
        frames.append({'file_path': name, 'transform_matrix': pose.tolist(), 'yaw': i*360/views, 'generated_fraction': float(missing.mean())})
    # Use referenced mesh vertices only and quantize to limit duplicate seeds.
    used = np.unique(faces)
    xyz, rgb = vertices[used], colors[used]
    _, indices = np.unique(np.round(xyz/0.02), axis=0, return_index=True)
    np.savez_compressed(output/'points.npz', xyz=xyz[indices].astype('float32'), rgb=rgb[indices])
    write_obj(output/'proxy_scene.obj', vertices, faces, colors)
    metadata = {'prompt': prompt, 'seed': seed, 'demo': demo, 'size': size, 'K': K.tolist(), 'convention': 'OpenCV camera-to-world; x right, y down, z forward', 'frames': frames, 'limitations': ['relative scale', 'rotation-only views constrain parallax poorly', 'unseen geometry is hallucinated', 'no semantic object separation']}
    (output/'scene.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def generate(prompt, output, size=512, views=24, seed=0, demo=False, mode='room-local', front_image=None, room_size=None, layout_file=None, resume=False, planner_model=None,rgb_target=None,camera_count=None):
    if rgb_target is not None and mode!='room-local':raise ValueError('RGB target is supported by room-local only')
    if camera_count is not None and mode!='room-local':raise ValueError('Camera count is supported by room-local only')
    if mode == 'room-local':
        if demo or layout_file:raise ValueError('room-local requires image-based room reconstruction')
        from experiments.legacy.local_room_views import generate_local_scene
        options={}
        if rgb_target is not None:options['rgb_target']=rgb_target
        if camera_count is not None:options['camera_count']=camera_count
        return generate_local_scene(prompt,output,size,views,seed,front_image,room_size,resume,planner_model,**options)
    if mode == 'photo-room':
        if demo or layout_file:
            raise ValueError('photo-room requires real image and mesh generation')
        from worldgs.learned_scene import generate_learned_scene
        from worldgs.appearance import synthesize_appearance
        scaffold=Path(output).with_name(Path(output).name+'_scaffold')
        generate_learned_scene(prompt,scaffold,size,views,seed,room_size,resume,planner_model,image_room=True,front_image=front_image)
        return synthesize_appearance(scaffold,output,size=size,resume=resume)
    if mode == 'image-room':
        if demo or layout_file:
            raise ValueError('image-room requires real room images; demo/layout overrides are not supported')
        from worldgs.learned_scene import generate_learned_scene
        return generate_learned_scene(prompt,output,size,views,seed,room_size,resume,planner_model,
                                      image_room=True,front_image=front_image)
    if mode=='learned':
        if demo or layout_file or front_image:
            raise ValueError('learned mode uses prompt-only generation; demo/layout/front-image overrides are not supported')
        from worldgs.learned_scene import generate_learned_scene
        return generate_learned_scene(prompt,output,size,views,seed,room_size,resume,planner_model)
    if resume or planner_model:
        raise ValueError('--resume/--planner-model require --mode learned')
    if layout_file and mode != 'mesh':
        raise ValueError('--layout-file requires --mode mesh')
    room_size = room_size or ((8., 3., 8.) if mode in ('scene', 'mesh', 'expand') else (6., 3., 6.))
    if mode == 'scene':
        from experiments.legacy.worldgs.prompt_scene import generate_prompt_scene
        return generate_prompt_scene(prompt,output,size,views,seed,demo,front_image,room_size)
    if mode == 'expand':
        from worldgs.expansion import generate_expanded_scene
        from worldgs.mesh_fusion import rebuild_mesh_scene
        folder = Path(output)
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError('Use an empty output directory')
        observations = folder/'observations'
        generate_expanded_scene(prompt, observations, size, views, seed, demo, front_image, room_size)
        return rebuild_mesh_scene(observations, folder, allow_observations=True)
    if mode == 'mesh':
        from experiments.legacy.worldgs.mesh_pipeline import generate_mesh_scene
        return generate_mesh_scene(prompt, output, size, views, seed, demo, front_image, room_size, layout_file)
    if mode == 'legacy':
        if front_image is not None:
            raise ValueError('--front-image is not supported in legacy mode')
        return generate_legacy(prompt, output, size, views, seed, demo)
    from experiments.legacy.worldgs.room_pipeline import generate_room
    return generate_room(prompt, output, size, views, seed, demo, front_image, room_size)
