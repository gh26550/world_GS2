"""Screen-space layout evidence guards for coupled, fixed-camera transforms."""
import numpy as np


def measure(plan,meshes):
    from .front_alignment import projection
    size=np.asarray(plan['reference_image_size'],float)
    K=np.asarray(plan['reference_intrinsics']);pose=np.asarray(plan['front_alignment']['camera_to_world'])
    rows={}
    for obj in plan['objects']:
        if obj.get('evidence')!='front' or obj.get('source_box') is None:continue
        box,_=projection(meshes[obj['id']].vertices,K,pose,size)
        target=np.asarray(obj['source_box']);pixels=np.tile(size,2)
        rows[obj['id']]=dict(center_error=float(np.linalg.norm(((box[:2]+box[2:]-target[:2]-target[2:])/2)*size)),
                             box_error=float(np.mean(np.abs((box-target)*pixels))),
                             center=((box[:2]+box[2:])/2).tolist(),target=target.tolist())
    return rows


def preserves(before,after,size):
    # Pixel uncertainty only, independent of room type and object labels.
    tolerance=max(1.,max(size)*.004)
    for key,a in before.items():
        b=after[key]
        if not np.isfinite([b['center_error'],b['box_error']]).all():return False
        if b['center_error']>a['center_error']+tolerance or b['box_error']>a['box_error']+tolerance:return False
    for a,x in before.items():
        for b,y in before.items():
            if a>=b:continue
            for axis in [0,1]:
                # Enforce ordering only when source boxes do not overlap.
                if x['target'][axis+2]<y['target'][axis] and after[a]['center'][axis]>after[b]['center'][axis]:return False
                if y['target'][axis+2]<x['target'][axis] and after[b]['center'][axis]>after[a]['center'][axis]:return False
    return True
