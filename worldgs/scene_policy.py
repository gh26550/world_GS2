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
