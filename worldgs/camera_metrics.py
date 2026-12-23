"""Shared production helper; implementation moved unchanged from worldgs/controlled_revision.py."""
import numpy as np
from scipy.ndimage import binary_erosion

def camera_quality(hit, owners, components):
    valid=hit['faces']>=0;ids=owners[np.maximum(hit['faces'],0)];size=valid.shape[0]
    border=np.zeros(valid.shape,bool);w=max(2,size//64);border[:w]=True;border[-w:]=True;border[:,:w]=True;border[:,-w:]=True
    rows=[]
    for group in sorted({c['group'] for c in components if c.get('material')=='generated_asset'}):
        own=[i for i,c in enumerate(components) if c.get('group')==group];m=valid&np.isin(ids,own)
        if m.sum()<size*size*.005:continue
        outline=m&~binary_erosion(m);crop=float((outline&border).sum()/max(outline.sum(),1));near=float(np.quantile(hit['depth'][m],.05))
        mask_area=float(m.mean())
        rows.append(dict(group=group,pixels=int(m.sum()),clipped_outline_fraction=crop,depth_p05=near,unsafe=bool(near<.55 or (crop>.5 and near<1.5 and mask_area>.08))))
    return dict(safe=not any(r['unsafe'] for r in rows),objects=rows,score=sum(r['clipped_outline_fraction']+max(0,.65-r['depth_p05']) for r in rows))
