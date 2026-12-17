"""Reuse original structure masks; infer only labels without existing masks."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image

def run(r,model_loader=None):
    from mask_handoff import read_original_mask,file_sha
    image=Image.open(r['image']).convert('RGB');height,width=image.height,image.width
    out=Path(r['output']);out.mkdir(parents=True,exist_ok=True);report={};processor=None
    for label in ['floor','wall','ceiling','window']:
        refs=r.get('existing_masks',{}).get(label,[])
        if refs:
            masks=[read_original_mask(r['image'],ref,Path('/'))[1] for ref in refs];mask=np.logical_or.reduce(masks);count=len(masks);origin='initial detection masks'
        else:
            if processor is None:
                if model_loader is None:
                    from sam_detection_worker import load_model
                    model_loader=load_model
                model,processor=model_loader(r);state=processor.set_image(image)
            processor.reset_all_prompts(state);state=processor.set_text_prompt(label,state);m=state.get('masks');scores=state.get('scores')
            if m is None:mask=np.zeros((height,width),bool);count=0
            else:
                candidates=m.detach().cpu().numpy().reshape(-1,height,width)>.5;scores=scores.detach().cpu().numpy().reshape(-1);keep=scores>=.35;mask=candidates[keep].any(0) if keep.any() else np.zeros((height,width),bool);count=int(keep.sum())
            origin='new segmentation: no prior mask for this label'
        Image.fromarray(mask.astype(np.uint8)*255).save(out/(label+'.png'));report[label]=dict(instances=count,pixels=int(mask.sum()),origin=origin)
    report.update(_source_sha256=file_sha(r['image']),_handoff_version=1)
    (out/'mask_report.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':print(run(json.loads(Path(sys.argv[1]).read_text())),flush=True)
