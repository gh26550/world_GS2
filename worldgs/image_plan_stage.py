"""Schema checks before image reprojection; actual mesh checks run afterward."""
PENDING='pending_mesh_reprojection'

def validate_image_plan(plan):
    from .semantic_plan import validate_plan
    if plan.get('image_layout_stage')!=PENDING:return validate_plan(plan)
    report=validate_plan(plan,check_placement=False)
    report.update(scope='image-prior schema and provenance; metric placement not yet solved',placement_solved=False)
    return report

def mark_image_plan(plan):
    plan['image_layout_stage']=PENDING
    plan['placement_validation_handoff']=dict(stage='after_mesh_reprojection',checks=['room containment','actual mesh interference','surface support'],initial_coordinates='uncertain estimates, not a physical verdict')
    return validate_image_plan(plan)
