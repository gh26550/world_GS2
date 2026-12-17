"""Reference-first geometry handoff: immutable copy, no scene completion edits."""
import hashlib,json,shutil
from pathlib import Path

def reference_snapshot(source,target):
 source,target=Path(source).resolve(),Path(target).resolve()
 if source==target or source in target.parents or target in source.parents:raise ValueError('Use independent sibling source/target')
 digest=hashlib.sha256((source/'scene_mesh.glb').read_bytes()).hexdigest()
 marker=target/'reference_first_snapshot.json'
 if target.exists():
  if not marker.exists():raise ValueError('Legacy proxy exists; use a new output for reference_first_v1')
  if json.loads(marker.read_text())['mesh_sha256']!=digest:raise ValueError('Source geometry changed; use a new output')
  return target
 target.mkdir()
 for name in ['assets','planning','materials','room_images','meshes']:
  if (source/name).exists():shutil.copytree(source/name,target/name)
 for name in ['scene.json','scene_mesh.glb','mesh_geometry.npz','layout.json','source_front.png','front_alignment.json','request.json','image_room_provenance.json','render_job.json','front_silhouette_audit.json','geometry_assessment.json']:
  if (source/name).exists():shutil.copy2(source/name,target/name)
 marker.write_text(json.dumps(dict(policy='reference_first_v1',mesh_sha256=digest,post_assembly_geometry_changes=False,material_overrides=False),indent=2))
 return target


def resume_reference_snapshot(target,expected_request,downstream=None):
 """Resume the COMMITTED snapshot, not a mutable reconstruction workspace.

 Never overwrite the snapshot or bless changed geometry. Legacy snapshots have
 a mesh hash only; validate that and existing downstream provenance before
 recording a stronger artifact manifest for subsequent resumes.
 """
 target=Path(target).resolve();marker=target/'reference_first_snapshot.json'
 record=json.loads(marker.read_text())
 if record.get('policy')!='reference_first_v1':raise ValueError('Snapshot policy mismatch')
 if json.loads((target/'request.json').read_text())!=expected_request:raise ValueError('Snapshot request differs; use a new output')
 from .image_room import image_digest
 if image_digest(target/'source_front.png')!=expected_request['front_image_sha256']:raise ValueError('Snapshot initial image changed')
 def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 mesh_hash=digest(target/'scene_mesh.glb')
 if mesh_hash!=record['mesh_sha256']:raise ValueError('Committed snapshot mesh changed')
 required=['scene.json','scene_mesh.glb','mesh_geometry.npz','layout.json','source_front.png','request.json','render_job.json']
 for name in required:
  if not (target/name).is_file():raise ValueError('Incomplete committed snapshot: '+name)
 if downstream is not None and Path(downstream).is_file():
  original=json.loads(Path(downstream).read_text())
  expected=dict(mesh_sha256=mesh_hash,reference_sha256=digest(target/'source_front.png'),source_scene_sha256=digest(target/'scene.json'))
  for key,value in expected.items():
   if original.get(key)!=value:raise ValueError('Downstream provenance differs from committed snapshot: '+key)
 artifact_file=target/'resume_artifacts.json'
 paths=[target/name for name in required]
 for directory in ['materials','meshes']:
  if (target/directory).is_dir():paths.extend(p for p in (target/directory).rglob('*') if p.is_file())
 current={str(p.relative_to(target)):digest(p) for p in sorted(paths)}
 if artifact_file.exists():
  if json.loads(artifact_file.read_text())['sha256']!=current:raise ValueError('Committed snapshot artifacts changed')
 else:
  artifact_file.write_text(json.dumps(dict(version=1,legacy_mesh_and_downstream_verified=True,sha256=current),indent=2))
 print('WorldGS resume: verified committed reference snapshot; skipping mask repair, reconstruction and layout fitting',flush=True)
 return target
