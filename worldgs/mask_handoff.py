"""Lossless original-image mask handoff; no model calls or box-mask fallback."""
import base64,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps

def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rgb_sha(image):return hashlib.sha256(np.asarray(image.convert('RGB')).tobytes()).hexdigest()

def pack_mask(mask,image,query):
    mask=np.asarray(mask,bool)
    if mask.shape!=(image.height,image.width):raise ValueError('Mask/image size mismatch')
    return dict(full_mask_bits=base64.b64encode(np.packbits(mask).tobytes()).decode(),full_mask_size=list(image.size),source_rgb_sha256=rgb_sha(image),detection_query=query)

def persist_masks(grounded,image,folder):
    folder=Path(folder);directory=folder/'detection_masks';directory.mkdir(parents=True,exist_ok=True)
    for row in grounded['detections']:
        if not row.get('full_mask_bits'):raise ValueError('Original-resolution detection mask missing; rerun initial detection, never upscale the comparison mask')
        if row.get('full_mask_size')!=list(image.size) or row.get('source_rgb_sha256')!=rgb_sha(image):raise ValueError('Detection mask belongs to a different image')
        bits=np.unpackbits(np.frombuffer(base64.b64decode(row['full_mask_bits']),np.uint8));size=image.width*image.height
        if len(bits)<size:raise ValueError('Truncated original mask')
        mask=bits[:size].reshape(image.height,image.width).astype(bool)
        if not mask.any():raise ValueError('Empty original detection mask')
        path=directory/(row['detection_id']+'.png');Image.fromarray(np.uint8(mask)*255).save(path)
        row.update(mask_path=str(path.relative_to(folder)),mask_sha256=file_sha(path),mask_pixels_sha256=hashlib.sha256(mask.tobytes()).hexdigest())
    grounded['mask_handoff_version']=1
    return grounded

def read_original_mask(source,record,base):
    base=Path(base);image=Image.open(source).convert('RGB');maskfile=base/record['source_mask']
    if record.get('source_sha256')!=file_sha(source):raise ValueError('Source image changed since detection')
    if record.get('source_mask_rgb_sha256')!=rgb_sha(image):raise ValueError('Mask/image RGB fingerprint mismatch')
    if record.get('source_mask_sha256')!=file_sha(maskfile):raise ValueError('Original mask changed since detection')
    raw=np.asarray(Image.open(maskfile).convert('L'))
    if raw.shape!=(image.height,image.width) or not np.isin(raw,[0,255]).all():raise ValueError('Original mask must be binary at the original image resolution')
    mask=raw>127
    if not mask.any():raise ValueError('Empty original mask')
    for member in record.get('source_mask_members', []):
        path=base/member['path']
        if file_sha(path)!=member['sha256']:raise ValueError('Component mask changed: '+member['id'])
        raw=np.asarray(Image.open(path).convert('L'))
        if raw.shape!=mask.shape or not np.isin(raw,[0,255]).all():raise ValueError('Component mask/image size mismatch')
        mask |= raw>127
    return image,mask

def read_effective_mask(source,record,base,folder):
    image,original=read_original_mask(source,record,base)
    folder=Path(folder);certificate=folder/'mask_repair.json'
    if not certificate.exists():return image,original
    repair=json.loads(certificate.read_text());path=folder/'repaired_scene_mask.png'
    if repair.get('source_sha256')!=file_sha(source) or repair.get('original_source_mask_sha256')!=record.get('source_mask_sha256'):
        raise ValueError('Stale mask repair source fingerprint')
    if repair.get('effective_sha256')!=file_sha(path):raise ValueError('Repaired mask hash mismatch')
    if repair.get('group_inputs')!=record.get('source_mask_members'):raise ValueError('Stale component union repair')
    raw=np.asarray(Image.open(path).convert('L'))
    if raw.shape!=original.shape or not np.isin(raw,[0,255]).all() or not raw.any():raise ValueError('Invalid repaired full-resolution mask')
    return image,raw>127


def export_original_masks(entries):
    handled=set();seen=set()
    for entry in entries:
        folder=Path(entry['folder']);path=folder/'source.json'
        if not path.exists():continue
        record=json.loads(path.read_text())
        if not record.get('source_mask'):
            if record.get('mask_handoff_required'):raise ValueError('Original mask handoff missing for '+entry['id'])
            continue
        base=folder.parent.parent;source=base/record['source_image']
        identity=(str(source.resolve()),record.get('source_detection_id'))
        if not identity[1] or identity in seen:raise ValueError('Missing or reused original detection ID: '+entry['id'])
        seen.add(identity);image,mask=read_effective_mask(source,record,base,folder)
        full=folder/'full_scene_mask.png';Image.fromarray(np.uint8(mask)*255).save(full)
        ys,xs=np.where(mask);lo=np.array([xs.min(),ys.min()]);hi=np.array([xs.max()+1,ys.max()+1]);pad=np.maximum(2,np.rint((hi-lo)*.06).astype(int));lo=np.maximum(lo-pad,0);hi=np.minimum(hi+pad,image.size)
        crop=image.crop((*lo,*hi));crop.thumbnail((640,640));cropped=Image.fromarray(np.uint8(mask)*255).crop((*lo,*hi)).resize(crop.size,Image.Resampling.NEAREST)
        crop=ImageOps.expand(crop,32,fill='white');cropped=ImageOps.expand(cropped,32,fill=0)
        crop.save(folder/'image.png');cropped.save(folder/'mask.png');Image.fromarray(np.dstack([np.asarray(crop),np.asarray(cropped)])).save(folder/'object.png')
        segmentation=dict(instance_selection_version=7,backend=('original SAM3 mask plus certified local repair' if (folder/'mask_repair.json').exists() else 'original SAM3 detection mask; no resegmentation'),source_detection_id=record['source_detection_id'],source_sha256=file_sha(source),source_mask_sha256=record['source_mask_sha256'],full_scene_mask_sha256=file_sha(full),detection_query=record.get('source_detection_query'),mask_sha256=file_sha(folder/'mask.png'),image_sha256=file_sha(folder/'image.png'))
        previous=folder/'segmentation.json';old=json.loads(previous.read_text()) if previous.exists() else {}
        previous.write_text(json.dumps(segmentation,indent=2))
        if any(old.get(k)!=segmentation[k] for k in ['source_sha256','mask_sha256','image_sha256']):(folder/'asset.json').unlink(missing_ok=True)
        handled.add(entry['id']);print('Reused original detection mask: '+entry['id'],flush=True)
    return handled

def reconstruction_signature(folder,seed):
    folder=Path(folder)
    signature=dict(seed=seed,inputs={name:file_sha(folder/name) for name in ['source.json','segmentation.json','image.png','mask.png','full_scene_mask.png','mask_repair.json','repaired_scene_mask.png'] if (folder/name).is_file()})
    record=json.loads((folder/'source.json').read_text()) if (folder/'source.json').is_file() else {}
    signature['original_inputs']={key:file_sha(folder.parent.parent/record[key]) if (folder.parent.parent/record[key]).is_file() else 'missing' for key in ['source_image','source_mask'] if record.get(key)}
    return signature


def asset_inputs_current(folder,seed,require_pose=False):
    folder=Path(folder)
    if not (folder/'asset.json').is_file() or not (folder/'generated.glb').is_file():return False
    if require_pose and not (folder/'reconstruction_pose.json').is_file():return False
    return json.loads((folder/'asset.json').read_text()).get('input_signature')==reconstruction_signature(folder,seed)

def architecture_references(roots,image_path):
    image=Image.open(image_path).convert('RGB');result={}
    for root in map(Path,roots):
        path=root/'planning/visible_grounding.json'
        if not path.is_file():continue
        grounding=json.loads(path.read_text())
        for row in grounding.get('detections',[]):
            label=row['label'].strip().lower().rstrip('s')
            if label not in {'floor','wall','ceiling','window'} or not row.get('mask_path'):continue
            if row.get('source_rgb_sha256')!=rgb_sha(image):continue
            file=root/'planning'/row['mask_path']
            record=dict(source_image=str(Path(image_path).resolve()),source_sha256=file_sha(image_path),source_mask=str(file.resolve()),source_mask_sha256=row['mask_sha256'],source_mask_rgb_sha256=row['source_rgb_sha256'])
            result.setdefault(label,[]).append(record)
        if result:break
    return result
