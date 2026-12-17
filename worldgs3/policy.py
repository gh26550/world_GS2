"""Explicit appearance policy; no semantic or confidence rejection."""
import numpy as np

def geometric_support(hit):
    depth=np.asarray(hit['depth'])
    return (np.asarray(hit['faces'])>=0)&np.isfinite(depth)&(depth>0)

def rgb_objective(prediction,target,valid):
    # Every usable pixel has equal weight. Real black pixels remain valid.
    if not bool(valid.any()):raise ValueError('No finite mesh-visible RGB pixels')
    return (prediction[valid]-target[valid]).square().mean()

def fixed_digest(arrays):
    import hashlib
    h=hashlib.sha256()
    for name in sorted(arrays):
        a=np.ascontiguousarray(arrays[name]);h.update(name.encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()

POLICY=dict(semantic_gate=False,confidence_gate=False,depth_agreement_gate=False,
 teacher_weight=1.,reference_weight=1.,surface_smoothness=0.,initial_color_prior=0.,
 explicit_unobserved_freeze=False,geometry_fixed=True,
 invalid_pixel_policy='Only finite positive mesh-ray depth, valid face and finite RGB. Black is not rejected.',
 caveat='No photometric information exists for truly unseen Gaussians; removing a freeze does not invent observations.')
