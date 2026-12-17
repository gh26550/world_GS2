"""Unity export contract v1: source OpenCV Y-down -> Unity Y-up.

Training arrays remain untouched. Export ONLY from scene.ply to avoid double flips.
PLY rotations are wxyz; Unity camera quaternions are xyzw.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from worldgs.ply import read_gaussian_ply,write_gaussian_ply

C=np.diag([1.,-1.,1.])
VERSION='unity_y_up_v1'

def convert_values(values,fields):
    result=values.copy()
    for name in ['y','ny']:
        if name in fields:result[:,fields.index(name)]*=-1
    # C R(q) C is a proper rotation and preserves C Sigma C^T.
    for name in ['rot_1','rot_3']:result[:,fields.index(name)]*=-1
    # Real SH in 3DGS: sin(m*phi), i.e. negative-m basis terms, change sign.
    for channel in range(3):
        for k in [0,3,4,8,9,10]:
            name='f_rest_'+str(channel*15+k)
            if name in fields:result[:,fields.index(name)]*=-1
    return result

def camera_record(frame):
    pose=np.asarray(frame['transform_matrix'],float)
    rotation=C@pose[:3,:3]@C
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(rotation),1,atol=1e-5):
        raise ValueError('Camera must have a proper orthonormal source pose: '+frame['id'])
    result=dict(id=frame['id'],position=(C@pose[:3,3]).tolist(),rotation_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(),K=frame['K'])
    result['intrinsics']=[frame['K'][0][0],frame['K'][1][1],frame['K'][0][2],frame['K'][1][2]]
    return result

def export(out):
    out=Path(out);fields,source=read_gaussian_ply(out/'scene.ply')
    write_gaussian_ply(out/'scene_unity.ply',convert_values(source,fields),fields)
    data=json.loads((out/'dataset.json').read_text())
    cameras=dict(coordinate_system=VERSION,width=data['width'],height=data['height'],cameras=[camera_record(f) for f in data['frames']])
    (out/'cameras_unity.json').write_text(json.dumps(cameras,indent=2),encoding='utf-8')
    import shutil
    for script in ['WorldGSCameraImport.cs','WorldGSCameraIntrinsics.cs']:
        shutil.copyfile(Path(__file__).with_name(script),out/script)
    contract=dict(version=VERSION,source='scene.ply: X right, Y down, Z forward; camera OpenCV',unity='scene_unity.ply: X unchanged, Y negated, Z unchanged; camera local X right, Y up, Z forward',world_matrix=C.tolist(),camera_rotation='C @ source_rotation @ C',gaussian_quaternion_wxyz='[w,-x,y,-z]',normals='C @ normal',spherical_harmonics='negative-m real SH terms reflected',model_transform='identity position, identity rotation, unit scale; also identity parent transforms',unity_runtime_tested=False)
    (out/'coordinate_system.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    (out/'UNITY_IMPORT.md').write_text("""# Unity import (unity_y_up_v1)
1. Re-create the Gaussian asset from scene_unity.ply (do not reuse the old imported asset).
2. Place the renderer at Position (0,0,0), Rotation (0,0,0), Scale (1,1,1), with no transformed parents. Remove previous axis correction rotations or negative scales.
3. Copy WorldGSCameraImport.cs, WorldGSCameraIntrinsics.cs and cameras_unity.json into Unity Assets. Attach the script to a separate empty GameObject, assign the JSON TextAsset, then use its Import cameras context menu. Cameras are created disabled at world poses; enable exactly one to compare the corresponding HTML image.
4. Keep the renderer SH degree setting consistent with the source. This export transforms SH1-3 as well as Gaussian covariance.
5. scene.ply, scene_mesh.glb, dataset.json and training arrays retain INTERNAL coordinates. Do not mix scene_mesh.glb with Unity-export cameras without the same world conversion. camera_review.html uses the Unity export coordinate contract; its oblique map screen-right is not camera-image-right.
6. This conversion requires no new teachers or GS retraining. Generated PNGs are not flipped. Unity runtime visual verification remains a separate check.
""",encoding='utf-8')
    return cameras

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args();export(a.output)
