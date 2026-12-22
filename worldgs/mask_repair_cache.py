"""Idempotent completed SAM stages, bound to immutable evidence and outputs."""
import hashlib,json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def request(source,rows,feedback=False):
    base=rows[0][3].parent.parent
    return dict(version=1,algorithm='simultaneous_source_ownership_v2',source_sha256=sha(source),
                objects=[dict(id=k,source_mask=record.get('source_mask_sha256'),members=record.get('source_mask_members')) for k,mask,record,folder in rows],
                projection_sha256=sha(base/'source_visible_ownership.npz') if feedback else None)


def outputs(rows):
    names=['full_scene_mask.png','segmentation.json','image.png','mask.png','source.json','mask_repair.json','repaired_scene_mask.png']
    return {k:{name:sha(folder/name) for name in names if (folder/name).is_file()} for k,mask,record,folder in rows}


def path_for(source,rows,feedback):
    directory=rows[0][3].parent.parent/'planning/mask_repair_cache';directory.mkdir(exist_ok=True)
    return directory/(sha(source)[:12]+('_feedback' if feedback else '_initial')+'.json')


def completed(source,rows,feedback=False):
    path=path_for(source,rows,feedback);expected=request(source,rows,feedback)
    if path.exists():
        saved=json.loads(path.read_text())
        if saved.get('request')==expected and saved.get('outputs')==outputs(rows):return True
    # Backward-compatible reuse of a completed initial repair: exact input
    # signatures must already certify every reconstructed object. A feedback
    # round cannot be skipped by this rule.
    if feedback:return False
    try:
        try:from mask_handoff import asset_inputs_current
        except ModuleNotFoundError:from .mask_handoff import asset_inputs_current
        for k,mask,record,folder in rows:
            asset=json.loads((folder/'asset.json').read_text())
            if not asset_inputs_current(folder,asset['seed'],require_pose=True):return False
    except (OSError,ValueError,KeyError):return False
    store(source,rows,feedback,reason='Existing reconstruction input signatures certify the completed initial stage')
    return True


def store(source,rows,feedback=False,reason='Completed source-owned SAM stage'):
    path=path_for(source,rows,feedback)
    path.write_text(json.dumps(dict(request=request(source,rows,feedback),outputs=outputs(rows),reason=reason),indent=2))
