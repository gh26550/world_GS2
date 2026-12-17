"""SAM3 concept masks as full-image instance detections."""
import json,sys,base64
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def load_model(request):
    root=Path(request['root'])
    source=root/'sam3'
    if not (source/'sam3/model_builder.py').is_file():raise FileNotFoundError('SAM3 source is missing from configured backend: '+str(source))
    vocab=source/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'
    if not vocab.is_file():raise FileNotFoundError('SAM3 tokenizer vocabulary missing: '+str(vocab))
    checkpoint=source/'checkpoints/sam3.pt'
    if not checkpoint.is_file():raise FileNotFoundError('SAM3 checkpoint missing: '+str(checkpoint))
    sys.path.insert(0,str(source))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    device=request.get('device','cuda')
    if device=='cpu':
        torch.set_num_threads(8)
    model=build_sam3_image_model(checkpoint_path=str(root/'sam3/checkpoints/sam3.pt'),device=device,eval_mode=True)
    # SAM3 initializes decoder coordinate caches on CUDA even for CPU models.
    # Recreate these unregistered caches on the inference device on first use.
    if device=='cpu':
        for module in model.modules():
            if hasattr(module,'coord_cache'):
                module.coord_cache={}
            if hasattr(module,'compilable_cord_cache'):
                module.compilable_cord_cache=None
    processor=Sam3Processor(model,confidence_threshold=request['confidence'],device=device)
    return model,processor


def run(request,bundle=None):
    model,processor=bundle if bundle is not None else load_model(request)
    image=Image.open(request['image']).convert('RGB')
    rows=[]
    for region_index,region in enumerate(request.get('regions',[[0,0,1,1]])):
        box=np.rint(np.asarray(region)*[image.width,image.height,image.width,image.height]).astype(int)
        crop=image.crop(tuple(box));original_size=crop.size
        if region_index:
            scale=960/max(crop.size);crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.LANCZOS)
        state=processor.set_image(crop)
        for label in request['labels']:
            processor.reset_all_prompts(state)
            state=processor.set_text_prompt(label,state)
            masks=state.get('masks')
            if masks is None:continue
            masks=masks.detach().cpu().numpy().reshape(-1,crop.height,crop.width)>.5
            scores=state['scores'].detach().cpu().numpy().reshape(-1)
            for mask,score in zip(masks,scores):
                y,x=np.where(mask)
                if len(x)<16:continue
                if region_index and (x.min()<=1 or y.min()<=1 or x.max()>=crop.width-2 or y.max()>=crop.height-2):continue
                sx=original_size[0]/crop.width;sy=original_size[1]/crop.height
                mapped=[int(box[0]+x.min()*sx),int(box[1]+y.min()*sy),int(np.ceil(box[0]+(x.max()+1)*sx)),int(np.ceil(box[1]+(y.max()+1)*sy))]
                full=Image.new('L',image.size);full.paste(Image.fromarray(mask.astype(np.uint8)*255).resize(original_size,Image.Resampling.NEAREST),(int(box[0]),int(box[1])))
                small=np.asarray(full.resize((128,128),Image.Resampling.NEAREST))>127
                bits=base64.b64encode(np.packbits(small).tobytes()).decode('ascii')
                from mask_handoff import pack_mask
                preserved=pack_mask(np.asarray(full)>127,image,label)
                rows.append(dict(label=label,box=mapped,score=float(score),source_region=region_index,mask_bits=bits,mask_size=128,**preserved))
    from detection_nms import select_detections
    Path(request['output']).with_suffix('.raw.json').write_text(json.dumps(rows,indent=2))
    Path(request['output']).write_text(json.dumps(select_detections(rows,request['max_detections']),indent=2))


if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text()))
