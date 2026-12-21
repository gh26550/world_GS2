# Source-image reconstruction units and mesh feedback

Geometry pipeline version 20. This is a generic reconstruction change, not a
room-specific placement template. The original prompt remains the only user
requirement source. Image observations are uncertain reconstruction evidence.

## Processing

1. Retain the initial full RGB and every original-resolution mask with hashes.
2. Ask the installed visual planner about component membership, attachment,
   standing/resting and uncertain relations, using exact instance IDs and an
   annotated copy of the original image. Reject unknown IDs, cycles and object
   relations without nearby image-mask evidence. Proximity does not prove contact.
3. Union observed structural-component masks into their parent's reconstruction
   unit before SAM3D. Archive each original object and mask, and export an alias
   table. Numeric-locked components remain separate. Do not merge unrelated
   furniture by label. A plausible relation cannot replace the current anchor;
   conflicting observed parents remain explicit alternatives rather than a
   forced reassignment.
4. Run simultaneous SAM positive/negative-point retries on contested visible
   pixels. Exclusive source pixels survive, and unresolved overlaps remain
   uncertain. No per-object processing-order winner, dilation fill or hidden
   silhouette is imposed. Mesh disagreement may guide a positive point only
   inside the source-owned region, never supply a replacement mask.
5. Reconstruct changed input units with SAM3D. Cache reuse is hash-validated for
   unchanged units. Fit the room and all objects against the original image.
6. Keep attachment distinct from top-surface support. Observed mounted items
   keep image anchors until physical attachment is established. Nearby geometry
   alone cannot create a new supporting parent. Fixed-camera joint placement
   guards each object's projected center and extent and unambiguous image order.
7. Reproject the assembled mesh; perform one bounded SAM feedback round. If
   source-owned overlap pixels change, regenerate affected units and reassemble.
   Record unresolved visibility, support and interference; do not weaken a gate
   or remove an object to claim success.

## Mesh-only replay

Use the model environment and the same backend environment variables as normal
generation. Choose a fresh output. This runs no new RGB generation or GS training.

```bash
cd /home/dpc7/world_GS2-main
NUM_CHANNELS=3,4 WORLDGS_PLACEMENT_METHOD=research_v1 \
  ~/.venvs/world-gs2-models/bin/python regenerate_mesh.py \
  --source-scaffold runs/PREVIOUS_proposals_scaffold \
  --output runs/NEW_mesh_review
```

Add `--reconstruct-all` to disable unchanged object-geometry cache reuse.
The default reuses unchanged observations and object geometry to isolate the
effects of grouping and layout repair. Both modes use the production assembly
and feedback path.

Inspect `planning/reconstruction_units.json`, `source_mesh_consistency.json`,
`mesh_mask_feedback.json`, `interference/before_export.json`, `front_mesh.png`
and `scene_mesh.glb`. Compare old and new visible-owner IoUs using the SAME
component alias mapping and union targets; raw means across differing instance
counts are not directly comparable. Inspect side views as well as the initial
camera. Single-image hidden geometry remains uncertain.

## Research basis and limits

- WorldMesh's supplemental object segmentation uses interactive positive and
  negative SAM3 clicks. Here their placement is automated; equivalence to human
  correction is not established.
- ObjectCarver uses 3D projection with occlusion checking across posed input
  images. We borrow the feedback principle; generated views are not independent
  ground-truth evidence for this single-image stage.
- SAM3D uses full-image object-mask conditioning. It does not guarantee correct
  hidden shape, pose or support simply because the mask is valid.
- Total3D motivates joint room/camera/object reasoning. This implementation is
  a source-constrained optimization, not a reproduction of its trained network.

Sources: https://mschneider456.github.io/world-mesh/static/WorldMesh.pdf,
https://objectcarver.github.io/, https://github.com/facebookresearch/sam-3d-objects,
https://yinyunie.github.io/Total3D/.

The image-mask adjacency band (0.8% of image extent) and projected-layout
uncertainty (0.4%, at least one pixel) are engineering defaults, not published
universal acceptance thresholds. Neither establishes semantic correctness.
