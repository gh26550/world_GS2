import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import numpy as np
from PIL import Image
from worldgs import reconstruction_preflight as pf
from worldgs.mask_handoff import file_sha,rgb_sha,reconstruction_signature,asset_inputs_current


class ReconstructionPreflightTest(unittest.TestCase):
    def fixture(self,base,masks,parents=None,cached=()):
        (base/'assets').mkdir();(base/'planning').mkdir();(base/'masks').mkdir()
        image=Image.new('RGB',(24,24),'gray');image.save(base/'source.png');objects=[];entries=[]
        for i,(name,mask) in enumerate(masks.items()):
            d=base/'assets'/name;d.mkdir();src=base/'masks'/(name+'.png');Image.fromarray(np.uint8(mask)*255).save(src)
            rec=dict(source_image='source.png',source_sha256=file_sha(base/'source.png'),source_mask='masks/'+name+'.png',source_mask_sha256=file_sha(src),source_mask_rgb_sha256=rgb_sha(image),source_detection_id='det_'+name,source_box=[4/24,4/24,14/24,14/24])
            (d/'source.json').write_text(json.dumps(rec));image.save(d/'image.png')
            for n in ['mask.png','full_scene_mask.png']:Image.fromarray(np.uint8(mask)*255).save(d/n)
            (d/'segmentation.json').write_text('{}')
            obj=dict(id=name,label='category_'+str(i),support='floor',position=[i,2],dimensions=[1,1,1],source_detection_id='det_'+name,support_observation=dict(selected=dict(parent_object=(parents or {}).get(name,'ceiling'),state='attached',confidence='observed')))
            objects.append(obj);entries.append(dict(id=name,label=obj['label'],folder=str(d)))
            if name in cached:
                (d/'generated.glb').write_bytes(b'unchanged-cache-fixture');(d/'reconstruction_pose.json').write_text('{"input_coordinates":"full_scene_image"}')
                (d/'asset.json').write_text(json.dumps(dict(input_signature=reconstruction_signature(d,7))))
        plan=dict(objects=objects,requirements=[],relations=[],original_prompt='An indoor room.')
        (base/'planning/scene_plan.json').write_text(json.dumps(plan));return plan,dict(seed=7,objects=entries)
    def masks(self):
        good=np.zeros((24,24),bool);good[4:14,4:14]=1;tiny=np.zeros_like(good);tiny[5,5]=1;return good,tiny
    def test_native_backend_span_requirement(self):
        self.assertFalse(pf.mask_stats(np.ones((1,1),bool))['valid'])
        self.assertFalse(pf.mask_stats(np.ones((2,2),bool))['valid'])
        self.assertTrue(pf.mask_stats(np.ones((3,3),bool))['valid'])
    def test_resegment_duplicate_preserves_cached_mesh_and_inputs(self):
        good,tiny=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);plan,job=self.fixture(p,{'first':good,'other_name':tiny},cached=['first']);d=p/'assets/first';before={f.name:f.read_bytes() for f in d.iterdir()}
            report=pf.repair(job,p,lambda row:[(good,.99)])
            self.assertEqual(report['aliases'],{'other_name':'first'})
            self.assertEqual(before,{f.name:f.read_bytes() for f in d.iterdir()});self.assertTrue(asset_inputs_current(d,7,require_pose=True))
            next_job=pf.apply_result(plan,job,report);self.assertEqual([o['id'] for o in next_job['objects']],['first'])
            self.assertEqual(plan['image_hierarchy']['aliases']['other_name'],'first');self.assertEqual(len(plan['image_hierarchy']['original_objects']),2)
            pf.validate_inputs(next_job)
    def test_different_names_valid_duplicate_requires_no_model(self):
        good,_=self.masks();ask=Mock(side_effect=AssertionError('Should not infer'))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);plan,job=self.fixture(p,{'a':good,'b':good})
            report=pf.repair(job,p,ask);self.assertEqual(report['aliases'],{'b':'a'});ask.assert_not_called()
    def test_same_box_disjoint_masks_are_not_merged(self):
        a,b=self.masks();b[:]=0;b[14:20,14:20]=1
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);_,job=self.fixture(p,{'a':a,'b':b});report=pf.repair(job,p)
            self.assertEqual(report['aliases'],{})
    def test_conflicting_support_stays_unresolved(self):
        good,_=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);_,job=self.fixture(p,{'a':good,'b':good},parents={'b':'floor'})
            with self.assertRaisesRegex(ValueError,'unresolved'):pf.repair(job,p)
    def test_unique_tiny_mask_is_resegmented_not_filled(self):
        good,tiny=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);_,job=self.fixture(p,{'small':tiny});report=pf.repair(job,p,lambda row:[(good,.99)])
            self.assertEqual(report['aliases'],{});pf.validate_inputs(job)
            np.testing.assert_array_equal(np.asarray(Image.open(p/'assets/small/full_scene_mask.png'))>0,good)
            self.assertEqual(int((np.asarray(Image.open(p/'masks/small.png'))>0).sum()),1)
    def test_invalid_candidate_is_not_expanded_or_accepted(self):
        _,tiny=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);_,job=self.fixture(p,{'small':tiny})
            with self.assertRaisesRegex(ValueError,'small'):pf.repair(job,p,lambda row:[(np.ones((24,24),bool),1.)])
            self.assertFalse((p/'assets/small/repaired_scene_mask.png').exists())
    def test_apply_is_idempotent_and_does_not_change_geometry(self):
        good,_=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);plan,job=self.fixture(p,{'a':good,'b':good});before=copy.deepcopy(plan['objects'][0]);report=pf.repair(job,p)
            job=pf.apply_result(plan,job,report);again=copy.deepcopy(plan);pf.apply_result(plan,job,report)
            self.assertEqual(plan,again);self.assertEqual(plan['objects'][0],before)
    def test_batch_invalid_inputs_stop_before_loading_sam3d(self):
        from worldgs.asset_worker import reconstruct
        _,tiny=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);_,job=self.fixture(p,{'bad_first':tiny,'bad_second':tiny})
            with patch.dict('sys.modules',{'reconstruction_preflight':pf}),self.assertRaisesRegex(ValueError,'bad_first, bad_second'):
                reconstruct(job,p)
            report=json.loads((p/'reconstruction_input_validation.json').read_text());self.assertEqual(len(report['invalid']),2)
    def test_cache_is_preferred_over_uncached_duplicate(self):
        good,_=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);_,job=self.fixture(p,{'uncached_first':good,'cached_second':good},cached=['cached_second']);report=pf.repair(job,p)
            self.assertEqual(report['aliases'],{'uncached_first':'cached_second'})
    def test_same_source_candidate_is_reused_without_model(self):
        good,tiny=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);_,job=self.fixture(p,{'a':good,'b':tiny});pf.repair(job,p,lambda row:[(good,.99)])
            model=Mock(side_effect=AssertionError('Unnecessary repeated segmentation'))
            again=pf.repair(job,p,model);self.assertEqual(again['aliases'],{'b':'a'});model.assert_not_called()
    def test_explicit_geometry_constraints_are_not_merged(self):
        good,_=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);plan,job=self.fixture(p,{'a':good,'b':good});plan['objects'][1]['size_locked']=True
            (p/'planning/scene_plan.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'unresolved'):pf.repair(job,p)
    def test_explicit_asset_instance_does_not_require_independent_mask(self):
        good,_=self.masks()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);_,job=self.fixture(p,{'prototype':good})
            job['objects'].append(dict(id='instance',folder=str(p/'assets/instance'),instance_of='prototype'))
            self.assertEqual(len(pf.validate_inputs(job)),1)

if __name__=='__main__':unittest.main()
