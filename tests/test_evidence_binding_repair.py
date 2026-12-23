import copy,json,tempfile,unittest
from unittest.mock import Mock
from worldgs.evidence_binding_repair import bind_or_repair


class EvidenceBindingRepairTest(unittest.TestCase):
    def case(self):
        plan=dict(requirement_policy='original_prompt_only_v1',objects=[dict(id='a',label='chair',source_detection_id='d1',position=[0,2],dimensions=[.5,.8,.5],support='floor'),dict(id='b',label='chair',source_detection_id='d1',position=[1,2],dimensions=[.5,.8,.5],support='floor'),dict(id='table',label='table',source_detection_id='t1',position=[0,3],support='floor')])
        inv=[dict(inventory_id='chairs',instances=[dict(detection_id=k,box=[i*10,0,i*10+9,9],labels=['chair']) for i,k in enumerate(['d1','d2'])]),dict(inventory_id='tables',instances=[dict(detection_id='t1',box=[0,10,30,20],labels=['table'])])]
        return plan,inv
    def answer(self,index=0,**extra):return json.dumps(dict(candidate_index=index,evidence='Matching image box and associated furniture',**extra))
    def test_repairs_only_ids_and_keeps_all_objects_geometry(self):
        plan,inv=self.case();before=copy.deepcopy(plan);ask=Mock(return_value=self.answer())
        with tempfile.TemporaryDirectory() as d:bind_or_repair(plan,inv,ask,d)
        self.assertEqual(len(plan['objects']),3);self.assertEqual([o['source_detection_id'] for o in plan['objects']],['d1','d2','t1'])
        for a,b in zip(before['objects'],plan['objects']):
            for key in ['id','label','position','dimensions','support']:self.assertEqual(a.get(key),b.get(key))
        self.assertEqual(plan['requirement_policy'],before['requirement_policy'])
    def test_valid_bindings_never_call_model(self):
        p,inv=self.case();p['objects'][1]['source_detection_id']='d2';ask=Mock()
        with tempfile.TemporaryDirectory() as d:bind_or_repair(p,inv,ask,d)
        ask.assert_not_called()
    def test_unknown_or_locked_ids_are_rejected_without_mutation(self):
        for key in [99,'t1']:
            p,inv=self.case();before=copy.deepcopy(p);ask=Mock(return_value=self.answer(key))
            with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,'unresolved'):bind_or_repair(p,inv,ask,d)
            self.assertEqual(p,before);self.assertEqual(ask.call_count,2)
    def test_repeated_index_still_cannot_duplicate_or_steal_instance(self):
        p,inv=self.case();ask=Mock(return_value=self.answer())
        with tempfile.TemporaryDirectory() as d:bind_or_repair(p,inv,ask,d)
        self.assertEqual([o['source_detection_id'] for o in p['objects']],['d1','d2','t1'])
        first=json.loads(ask.call_args_list[0].args[0][1]['content']);second=json.loads(ask.call_args_list[1].args[0][1]['content'])
        self.assertNotIn('t1',[r['detection_id'] for r in first['candidates']])
        self.assertNotIn('d1',[r['detection_id'] for r in second['candidates']])
    def test_geometry_fields_in_reply_are_rejected(self):
        p,inv=self.case();before=copy.deepcopy(p)
        with tempfile.TemporaryDirectory() as d,self.assertRaises(ValueError):bind_or_repair(p,inv,Mock(return_value=self.answer(objects=[])),d)
        self.assertEqual(p,before)
    def test_unresolved_identity_is_not_guessed(self):
        p,inv=self.case();before=copy.deepcopy(p);answer=json.dumps(dict(candidate_index=None,evidence='Ambiguous'))
        with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,'Ambiguous'):bind_or_repair(p,inv,Mock(return_value=answer),d)
        self.assertEqual(p,before)
    def test_bounded_retry_can_accept_valid_second_reply(self):
        p,inv=self.case();ask=Mock(side_effect=['not json',self.answer(),self.answer()])
        with tempfile.TemporaryDirectory() as d:bind_or_repair(p,inv,ask,d)
        self.assertEqual(ask.call_count,3)
    def test_other_validation_errors_are_not_suppressed(self):
        p,inv=self.case();p['objects'][0]['source_detection_id']='invalid';ask=Mock()
        with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,'Unknown source'):bind_or_repair(p,inv,ask,d)
        ask.assert_not_called()

if __name__=='__main__':unittest.main()
