import tempfile,unittest
from pathlib import Path
import numpy as np,trimesh
from PIL import Image
from worldgs.mesh_scene import MeshRenderer
from worldgs.geometry import intrinsics
from worldgs.room_calibration import prepare,camera_pose
from worldgs.front_alignment import fit_front

class RoomProjectionRegressionTest(unittest.TestCase):
 def test_depth_and_plane_constraints_preserve_synthetic_source_layout(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);size=96;K=intrinsics(size,75);room=[5.,3.,6.];pose=camera_pose([0,.2,-2.65],0,0)
   # Independent synthetic observations of two differently shaped objects.
   walls=[]
   for axis in range(3):
    for sign in [-1,1]:
     extent=np.array(room);extent[axis]=.01;m=trimesh.creation.box(extents=extent);translation=np.zeros(3);translation[axis]=sign*room[axis]/2;m.apply_translation(translation);walls.append(m)
   normalized=[trimesh.creation.box(extents=[.75,.9,.6]),trimesh.creation.box(extents=[.65,1.05,.55])]
   objects=[];parts=walls.copy()
   for i,(m,x,z) in enumerate(zip(normalized,[-1.05,.5],[.2,.8])):
    objects.append(dict(id='generic_'+str(i),label='synthetic',support='floor',evidence='front',yaw=0.,position=[x,z],dimensions=m.extents.tolist(),placement_spec=dict(basis='floor_contact',parent='floor',numeric_locked=False)))
    placed=m.copy();placed.apply_translation([x,room[1]/2-placed.bounds[1,1],z]);parts.append(placed)
   owners=np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts]);hit=MeshRenderer(trimesh.util.concatenate(parts),[dict(name=str(i),material='generated_asset') for i in range(len(parts))],owners).render(K,pose,size)
   valid=hit['faces']>=0;face=hit['faces']
   for i,obj in enumerate(objects):
    mask=np.zeros((size,size),bool);mask[valid]=owners[face[valid]]==6+i
    asset=folder/'assets'/obj['id'];asset.mkdir(parents=True);Image.fromarray(np.uint8(mask)*255).save(asset/'full_scene_mask.png')
   Image.new('RGB',(size,size)).save(folder/'source_front.png')
   points=(hit['xyz']-pose[:3,3])@pose[:3,:3];normalized_K=K.copy();normalized_K[:2]/=size
   np.savez(folder/'front_pointmap.npz',points=points,depth=hit['depth'],mask=valid,intrinsics=normalized_K)
   plan=dict(room=dict(size=room.copy()),objects=objects,relations=[])
   prepare(plan,folder)
   objects[0]['position']=[-.8,.5];objects[1]['position']=[.35,1.05]
   fit_front(plan,normalized,folder,max_nfev=55)
   self.assertGreater(plan['front_alignment']['mean_box_iou_after'],.85)
   self.assertGreater(objects[1]['position'][0],objects[0]['position'][0])
   self.assertGreater(plan['room']['size'][2],3.)
   self.assertIn('robust log median',plan['front_alignment']['depth_consistency'])
