"""Per-camera appearance context, without the initial prompt's camera directions."""
import numpy as np

def target_camera_context(plan,components,owners,faces):
    visible=np.asarray(faces)>=0
    indices=np.unique(np.asarray(owners)[np.asarray(faces)[visible]]) if visible.any() else []
    names={components[int(i)]['name'] for i in indices}
    objects=[o for o in plan.get('objects',[]) if o['id'] in names]
    descriptions='; '.join(o.get('description',o['label']) for o in objects)
    materials='; '.join(k+': '+str(plan.get('room',{}).get(k,'')) for k in ('floor','walls','ceiling'))
    return ('Use the target-camera reconstruction as the layout. Keep all visible silhouettes and occlusions, including clipped objects. Only depict objects visible in this guide; do not force other room furniture into the image. Visible object appearance: '+descriptions+'. Source room materials: '+materials+'. Shuffled source patches supply appearance only. Replace coarse shading with photographic surface detail and illumination. Do not redesign the scene or copy another camera.')
