"""Image dimensions belong to the image, not the camera principal point."""
from pathlib import Path
import numpy as np
from PIL import Image

def reference_image_size(plan,folder=None):
    declared=plan.get('reference_image_size');actual=None
    if folder is not None:
        path=Path(folder)/'source_front.png'
        if path.is_file():
            with Image.open(path) as image:actual=list(image.size)
    if declared is not None:
        values=np.asarray(declared)
        if values.shape!=(2,) or not np.isfinite(values.astype(float)).all() or (values.astype(float)<=0).any() or not np.equal(values.astype(float),values.astype(int)).all():raise ValueError('Invalid reference image dimensions')
        declared=values.astype(int).tolist()
        if actual is not None and actual!=declared:raise ValueError('Reference image size metadata differs from source image')
    result=actual if actual is not None else declared
    if result is None:raise ValueError('Reference image dimensions missing; do not infer dimensions from camera principal point')
    return np.asarray(result,int)
