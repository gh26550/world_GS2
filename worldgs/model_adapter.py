"""Shared production helper; implementation moved unchanged from worldgs/pipeline.py."""
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

class Models:
    def __init__(self, seed=0):
        self.seed = seed

    def detect(self, image, prompt, labels=None, confidence=.3, text_confidence=.25, max_detections=32):
        from .modern_detection import detect
        return detect(image, labels or ['bed','chair','table','cabinet','sofa','plant'],
                      confidence,max_detections)

    def depth(self, image):
        from .local_depth_worker import run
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
        from .local_runtime import LocalRuntime
        from .appearance_geometry import depth_condition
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
