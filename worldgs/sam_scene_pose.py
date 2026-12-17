"""Convert SAM3D canonical GLB vertices into the shared camera/world frame."""
import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation


def camera_mesh(mesh, record):
    quaternion = np.asarray(record['rotation'], float).reshape(-1, 4)[0]
    scale = np.asarray(record['scale'], float).reshape(-1, 3)[0]
    translation = np.asarray(record['translation'], float).reshape(-1, 3)[0]
    if not np.isfinite(np.r_[quaternion, scale, translation]).all() or (scale <= 0).any():
        raise ValueError('Invalid SAM3D scene transform')
    if np.linalg.norm(quaternion) < 1e-8:
        raise ValueError('Invalid SAM3D quaternion')
    # Undo to_glb's z-up -> y-up conversion before applying the local pose.
    glb_rotation = np.array([[1,0,0],[0,0,-1],[0,1,0]])
    canonical = mesh.vertices @ glb_rotation.T
    rotation = Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix()
    # SAM3D uses PyTorch3D camera coordinates: x left, y up, z forward.
    result = mesh.copy()
    result.vertices = ((canonical * scale) @ rotation + translation) * [-1,-1,1]
    return result


def initialize(plan, folder):
    records = {}
    for obj in plan['objects']:
        asset = folder/'assets'/obj['id']
        path = asset/'reconstruction_pose.json'
        if path.exists():
            record = json.loads(path.read_text())
            if record.get('input_coordinates') == 'full_scene_image':
                records[obj['id']] = (record, camera_mesh(
                    trimesh.load(asset/'generated.glb', force='mesh', process=False), record))
    front = [(o, records[o['id']][1]) for o in plan['objects']
             if o.get('evidence') == 'front' and o['id'] in records]
    if not front:
        raise ValueError('Full-image SAM3D poses are required; reconstruct assets first')
    # One metric conversion for all objects from the same source camera.
    metric = float(np.median([o['dimensions'][1]/m.extents[1] for o,m in front]))
    floor_anchors=[(o,m) for o,m in front if o.get('placement_spec',{}).get('basis')=='floor_contact']
    floor = float(np.median([m.bounds[1,1]*metric for _,m in floor_anchors])) if floor_anchors else float(np.median([m.bounds[1,1]*metric for _,m in front]))
    calibration=plan.get('joint_room_calibration',{});yaw=calibration.get('initial_yaw',0.) if calibration.get('active') else 0.
    yaw_rotation=trimesh.transformations.rotation_matrix(yaw,[0,1,0])[:3,:3]
    gravity_rotation=np.eye(3);floor_observation=calibration.get('floor')
    if floor_observation and floor_observation.get('normal') is not None:
        from .multicontact_grounding import align_normals
        normal=np.asarray(floor_observation['normal'],float)
        if normal.shape!=(3,) or not np.isfinite(normal).all() or np.linalg.norm(normal)<1e-8:raise ValueError('Invalid observed floor normal')
        if normal[1]<0:normal=-normal
        gravity_rotation=align_normals(normal,[0,1,0])
    shared_rotation=yaw_rotation@gravity_rotation
    # Compute anchor levels AFTER the same observed-gravity transform as meshes.
    floor = float(np.median([(m.vertices@shared_rotation.T)[:,1].max()*metric for _,m in floor_anchors])) if floor_anchors else float(np.median([(m.vertices@shared_rotation.T)[:,1].max()*metric for _,m in front]))
    x_offset=calibration.get('initial_camera_x',0.) if calibration.get('active') else 0.
    z_offset = -plan['room']['size'][2]/2 + .35
    prepared = {}
    report = []
    from .room import pose_at
    for obj in plan['objects']:
        if obj['id'] not in records:
            raise ValueError('Missing full-image SAM3D pose: '+obj['id'])
        record, mesh = records[obj['id']]
        source = record['source_image']
        if source.endswith('/front.png'):
            pose = np.eye(4)
        else:
            yaw = int(Path(source).stem.rsplit('_',1)[-1])
            pose = pose_at(yaw)
        mesh.vertices = mesh.vertices @ gravity_rotation.T
        mesh.vertices = mesh.vertices @ pose[:3,:3].T + pose[:3,3]
        mesh.vertices = mesh.vertices@yaw_rotation.T*metric
        mesh.apply_translation([x_offset,plan['room']['size'][1]/2-floor,z_offset])
        center = mesh.bounds.mean(0)
        obj['position'] = center[[0,2]].tolist()
        obj['yaw'] = 0.
        # Orientation is baked into vertices, avoiding a second yaw application.
        obj['dimensions'] = mesh.extents.tolist()
        obj['bottom_y'] = float(mesh.bounds[1,1])
        mesh.apply_translation(-center)
        prepared[obj['id']] = mesh
        report.append(dict(id=obj['id'],source=source,position=obj['position'],
                           dimensions=obj['dimensions'],rotation_baked=True))
    (folder/'sam_scene_initialization.json').write_text(json.dumps(
        dict(metric_scale=metric,floor_camera_y=floor,gravity_rotation=gravity_rotation.tolist(),floor_normal_observed=bool(floor_observation),shared_rotation=shared_rotation.tolist(),floor_anchor_ids=[o['id'] for o,_ in floor_anchors],floor_estimate_uncertain=not bool(floor_anchors),objects=report),indent=2))
    return prepared

