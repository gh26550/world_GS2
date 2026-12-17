"""Run SAM3 in its own compatible Python environment."""
import json,os,subprocess,tempfile
from pathlib import Path
from PIL import Image
import numpy as np


def detect(image,labels,confidence=.25,max_detections=32):
    if isinstance(image,np.ndarray):image=Image.fromarray(image)
    with tempfile.TemporaryDirectory() as directory:
        directory=Path(directory)
        image.save(directory/'image.png')
        request=dict(root=str(Path(os.environ.get('WORLDGS_LOCAL_BACKEND',str(Path(__file__).resolve().parent.parent/'backends/runtime'))).resolve()),
                     image=str(directory/'image.png'),labels=labels,
                     confidence=confidence,max_detections=max_detections,
                     output=str(directory/'detections.json'))
        (directory/'request.json').write_text(json.dumps(request))
        python=os.environ.get('WORLDGS_SAM3_PYTHON',str(Path.home()/'miniforge/envs/worldmesh-sam3/bin/python'))
        subprocess.run([python,str(Path(__file__).with_name('sam_detection_worker.py')),
                        str(directory/'request.json')],check=True)
        return json.loads((directory/'detections.json').read_text())
