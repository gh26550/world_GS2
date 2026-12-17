"""Whole-image evidence audits. Never invent occlusion from mask overlap."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label, binary_dilation


def collect(entries):
    groups = {}
    for entry in entries:
        folder = Path(entry['folder'])
        path = folder/'source.json'
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        mask = folder/'full_scene_mask.png'
        if not mask.exists():
            continue
        source = (folder.parent.parent/record['source_image']).resolve()
        groups.setdefault(source, []).append((entry['id'], np.asarray(Image.open(mask).convert('L')) > 127, record, folder))
    return groups


def mask_report(rows):
    objects, pairs = [], []
    for identity, mask, record, folder in rows:
        _, count = label(mask)
        objects.append(dict(id=identity, pixels=int(mask.sum()), components=count,
                            mask_sha256=hashlib.sha256((folder/'full_scene_mask.png').read_bytes()).hexdigest(),
                            source_detection_id=record.get('source_detection_id'),
                            disconnected_components_are_not_automatically_errors=True))
    for i, (a, ma, _, _) in enumerate(rows):
        for b, mb, _, _ in rows[i+1:]:
            overlap = int((ma & mb).sum())
            boundary = int((binary_dilation(ma) & mb).sum())
            if overlap or boundary:
                pairs.append(dict(objects=[a,b], shared_pixels=overlap, adjacent_pixels=boundary,
                                  overlap_fraction_of_smaller=overlap/max(1,min(ma.sum(),mb.sum())),
                                  front_back='unknown', action='review_shared_ownership' if overlap else 'preserve_visible_boundary'))
    return dict(version=1, objects=objects, pairs=pairs, original_masks_preserved=True,
                policy='Evidence only; no semantic requirement, deletion, hole filling or inferred depth order',
                needs_review=any(p['shared_pixels'] for p in pairs))


def audit_masks(entries):
    reports = []
    for source, rows in collect(entries).items():
        report = mask_report(rows)
        report['source_image'] = str(source)
        report['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        path = rows[0][3].parent.parent/'planning'/('mask_scene_audit_'+report['source_sha256'][:12]+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(report,indent=2))
        reports.append(str(path))
    return reports


def compare_visible(rows, owner_names, visible):
    result=[]
    for identity, mask, _, _ in rows:
        predicted = visible == owner_names.index(identity) if identity in owner_names else np.zeros_like(mask)
        wrong = {}
        for index in np.unique(visible[mask]):
            if index >= 0 and owner_names[index] != identity:
                wrong[owner_names[index]] = int((mask & (visible == index)).sum())
        result.append(dict(id=identity, source_pixels=int(mask.sum()), visible_mesh_pixels=int(predicted.sum()),
                           intersection_pixels=int((predicted & mask).sum()),
                           source_recall=float((predicted & mask).sum()/max(1,mask.sum())),
                           visible_iou=float((predicted & mask).sum()/max(1,(predicted | mask).sum())),
                           wrong_front_surface=wrong, unrendered_source_pixels=int((mask & (visible<0)).sum()),
                           visible_outside_source_pixels=int((predicted & ~mask).sum())))
    return result


def audit_mesh(plan, folder, mesh, components, owners):
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    from .mesh_scene import look_at
    folder=Path(folder)
    entries=[dict(id=o['id'],folder=str(folder/'assets'/o['id'])) for o in plan['objects']]
    audit_masks(entries)
    groups=collect(entries)
    source=(folder/'source_front.png')
    if not source.exists() or not plan.get('reference_intrinsics') or not plan.get('reference_camera'):
        raise ValueError('Source reprojection audit requires the fitted source camera and image')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    rows=[row for path,group in groups.items() if hashlib.sha256(path.read_bytes()).hexdigest()==digest for row in group]
    if not rows:
        raise ValueError('Source reprojection audit has no matching full-resolution masks')
    width,height=Image.open(source).size
    K=np.asarray(plan['reference_intrinsics'])
    camera=plan['reference_camera'];pose=look_at(np.asarray(camera['eye']),np.asarray(camera['target']))
    y,x=np.indices((height,width))
    directions=(np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T@pose[:3,:3].T).reshape(-1,3)
    rays=RayMeshIntersector(mesh)
    locations,indices,faces=rays.intersects_location(np.tile(pose[:3,3],(len(directions),1)),directions,multiple_hits=False)
    good=((locations-pose[:3,3])@pose[:3,:3])[:,2]>.03
    visible=np.full(width*height,-1,np.int32);visible[indices[good]]=owners[faces[good]];visible=visible.reshape(height,width)
    np.savez_compressed(folder/'source_visible_ownership.npz',owners=visible,names=np.asarray([c['name'] for c in components]))
    result=dict(version=1,source_sha256=digest,objects=compare_visible(rows,[c['name'] for c in components],visible),
                policy='Nearest surface only. Wrong ownership is a disagreement, not proof that mesh or mask alone is wrong.',
                hidden_geometry='Not compared to visible masks; use separate 3D contact/interference reports',
                automatic_semantic_stop=False,geometry_modified=False)
    (folder/'source_mesh_consistency.json').write_text(json.dumps(result,indent=2))
    return result
