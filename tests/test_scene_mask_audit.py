import unittest,tempfile,json
from pathlib import Path
import numpy as np
from PIL import Image
from worldgs.scene_mask_audit import audit_masks,compare_visible

class SceneMaskAuditTest(unittest.TestCase):
 def test_reuse_audits_all_objects_without_changing_masks(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);Image.new('RGB',(8,6)).save(root/'front.png');entries=[];before=[]
   for i in range(2):
    f=root/'assets'/str(i);f.mkdir(parents=True)
    mask=np.zeros((6,8),np.uint8);mask[1:5,2+i:5+i]=255
    Image.fromarray(mask).save(f/'full_scene_mask.png');before.append((f/'full_scene_mask.png').read_bytes())
    (f/'source.json').write_text(json.dumps(dict(source_image='front.png',source_detection_id=str(i))))
    entries.append(dict(id=str(i),folder=str(f)))
   reports=audit_masks(entries);report=json.loads(Path(reports[0]).read_text())
   self.assertEqual(len(report['objects']),2);self.assertTrue(report['needs_review'])
   self.assertEqual(report['pairs'][0]['front_back'],'unknown')
   for entry,original in zip(entries,before):self.assertEqual((Path(entry['folder'])/'full_scene_mask.png').read_bytes(),original)
 def test_visible_owner_disagreement_not_hidden_silhouette(self):
  mask=np.array([[True,False],[False,False]])
  rows=[('a',mask,{},Path('.'))]
  r=compare_visible(rows,['a','b'],np.array([[1,0],[-1,-1]]))[0]
  self.assertEqual(r['wrong_front_surface'],{'b':1})
  self.assertEqual(r['visible_outside_source_pixels'],1)
  self.assertEqual(r['source_recall'],0.)
 def test_absent_owner_is_not_silently_skipped(self):
  r=compare_visible([('missing',np.ones((2,2),bool),{},Path('.'))],['room'],np.zeros((2,2),int))[0]
  self.assertEqual(r['wrong_front_surface'],{'room':4})

if __name__=='__main__':unittest.main()
