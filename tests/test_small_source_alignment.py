import tempfile,unittest,json
from pathlib import Path
import numpy as np,trimesh
from PIL import Image
from scipy.sparse import eye
from worldgs.front_alignment import source_observability,fit_front
from worldgs.alignment_solver import sparsity,solve
from worldgs.mesh_scene import MeshRenderer
from worldgs.geometry import intrinsics
from worldgs.room_calibration import camera_pose,prepare


class SmallSourceAlignmentTest(unittest.TestCase):
    def test_25_pixels_locate_object_without_shape_measurement(self):
        d=source_observability(np.ones((5,5),bool),'any_label')
        self.assertEqual(d['pixels'],25);self.assertFalse(d['shape_observable']);self.assertEqual(d['mode'],'image_center_with_shape_prior')
    def test_empty_mask_is_not_relaxed(self):
        with self.assertRaisesRegex(ValueError,'Degenerate'):source_observability(np.zeros((8,8),bool),'a')
    def test_one_pixel_and_thin_mask_still_require_repair(self):
        for mask in [np.ones((1,1),bool),np.ones((2,9),bool)]:
            with self.assertRaises(ValueError):source_observability(mask,'a')
    def test_resolved_observation_keeps_shape_fit(self):
        self.assertTrue(source_observability(np.ones((8,8),bool),'a')['shape_observable'])
    def test_weak_scale_is_not_shared_room_scale_evidence(self):
        objects=[dict(id=k,support='floor') for k in ['a','b']];p=dict(objects=objects,relations=[])
        old=sparsity(p,list(enumerate(objects)),True,12,[None,None],0)
        new=sparsity(p,list(enumerate(objects)),True,12,[None,None],0,shape_observable=[False,True]).toarray()
        self.assertEqual(new.shape[0],old.shape[0]-1);self.assertFalse(new[-4,6]);self.assertTrue(new[-4,10])
    def test_fixed_small_object_yaw_is_not_researched(self):
        with tempfile.TemporaryDirectory() as tmp:
            initial=np.zeros(8);target=np.full(8,.05);target[6:]=0;lower=np.full(8,-1.);upper=np.ones(8);lower[6:]=-1e-7;upper[6:]=1e-7
            obj=dict(id='generic',support='floor')
            result,_,info=solve(residual=lambda x:x-target,initial=initial,lower=lower,upper=upper,pattern=eye(8,format='csr'),observed=[(0,obj)],plan=dict(objects=[obj]),points=lambda j,x:np.array([[.2,.2,1],[.3,.3,1]]),camera=lambda x:(np.eye(3),np.eye(4)),targets=[np.array([.6,.6,.8,.8])],size=[1,1],max_nfev=30,fingerprint='weak-prior',folder=Path(tmp))
            self.assertEqual(info['local_solves'],0);self.assertLess(abs(result.x[6:]).max(),1e-6)
    def test_mixed_scene_retains_tiny_object_through_actual_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);size=128;room=[5.,3.,6.];K=intrinsics(size,75);pose=camera_pose([0,.2,-2.65],0,0)
            walls=[]
            for axis in range(3):
                for sign in [-1,1]:
                    extent=np.array(room);extent[axis]=.01;m=trimesh.creation.box(extents=extent);t=np.zeros(3);t[axis]=sign*room[axis]/2;m.apply_translation(t);walls.append(m)
            meshes=[trimesh.creation.box(extents=e) for e in [[.75,.9,.6],[.65,1.05,.55],[.13,.13,.10]]]
            objects=[];parts=walls.copy()
            for i,(mesh,x,z) in enumerate(zip(meshes,[-.9,.25,1.3],[.8,1.3,.3])):
                obj=dict(id='object_'+str(i),label='generic',support='floor',position=[x,z],dimensions=mesh.extents.tolist(),yaw=0,evidence='front',placement_spec=dict(basis='floor_contact',parent='floor',numeric_locked=False));objects.append(obj)
                placed=mesh.copy();placed.apply_translation([x,room[1]/2-placed.bounds[1,1],z]);parts.append(placed)
            owners=np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts]);hit=MeshRenderer(trimesh.util.concatenate(parts),[dict(name=str(i),material='generated_asset') for i in range(len(parts))],owners).render(K,pose,size)
            valid=hit['faces']>=0
            for i,obj in enumerate(objects):
                mask=np.zeros((size,size),bool);mask[valid]=owners[hit['faces'][valid]]==6+i;directory=folder/'assets'/obj['id'];directory.mkdir(parents=True);Image.fromarray(np.uint8(mask)*255).save(directory/'full_scene_mask.png')
                y,x=np.where(mask);obj['source_box']=(np.r_[x.min(),y.min(),x.max()+1,y.max()+1]/size).tolist()
            self.assertLess(mask.sum(),30);self.assertTrue(source_observability(mask,'small')['pixels']>0)
            Image.new('RGB',(size,size)).save(folder/'source_front.png');normalized_K=K.copy();normalized_K[:2]/=size;np.savez(folder/'front_pointmap.npz',points=(hit['xyz']-pose[:3,3])@pose[:3,:3],depth=hit['depth'],mask=valid,intrinsics=normalized_K)
            plan=dict(room=dict(size=room),objects=objects,relations=[]);prepare(plan,folder);fit_front(plan,meshes,folder,max_nfev=30)
            self.assertEqual(len(plan['objects']),3);row=next(r for r in plan['front_alignment']['objects'] if r['id']=='object_2')
            self.assertEqual(row['source_observability']['mode'],'image_center_with_shape_prior');self.assertAlmostEqual(objects[2]['front_fit_uniform_scale'],1.,places=5);self.assertAlmostEqual(objects[2]['yaw'],0.,places=4)

if __name__=='__main__':unittest.main()
