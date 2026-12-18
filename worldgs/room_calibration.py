"""Image-plane evidence for room/camera/layout fitting; no occupancy target."""
import copy,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

def vertical_plane(cloud,rng,minimum_fraction=.35):
    if len(cloud)<80:return None
    cloud=cloud[rng.choice(len(cloud),min(len(cloud),1800),replace=False)]
    tolerance=max(.003,float(np.median(np.linalg.norm(cloud,axis=1)))*.012);best=None
    for _ in range(120):
        tri=cloud[rng.choice(len(cloud),3,replace=False)];n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);n/=max(np.linalg.norm(n),1e-9)
        if abs(n[1])>.25:continue
        d=-float(tri[0]@n);valid=abs(cloud@n+d)<tolerance
        if best is None or valid.sum()>best[0].sum():best=valid,n,d
    if best is None or best[0].mean()<minimum_fraction:return None
    points=cloud[best[0]];_,_,v=np.linalg.svd(points-points.mean(0),full_matrices=False);n=v[-1];d=-float(n@points.mean(0))
    return dict(normal=n,offset=d,points=points,confidence=float(best[0].mean()),noise=float(np.median(abs(points@n+d))))

def camera_pose(eye,pitch,yaw=0.):
    from .mesh_scene import look_at
    return look_at(eye,np.asarray(eye)+[np.sin(yaw),-np.tan(pitch),np.cos(yaw)])

def resize_room(plan,size):
    old=np.asarray(plan['room']['size'],float);size=np.asarray(size,float);window=plan['room'].get('window')
    if window and not window.get('numeric_locked'):
        for key,ratio in [('x',size[0]/old[0]),('width',size[0]/old[0]),('sill',size[1]/old[1]),('height',size[1]/old[1])]:
            if key in window:window[key]=float(window[key]*ratio)
    plan['room']['size']=size.tolist()

def prepare(plan,folder):
    from .front_alignment import estimate_floor,source_mask
    folder=Path(folder);path=folder/'front_pointmap.npz';old=np.array(plan['room']['size'],float)
    report=dict(version=3,active=False,original_size=old.tolist(),semantic_gate=False,occupancy_regularizer=False,metric_gauge='camera height prior 1.3 scene units; not measured metric truth',unobserved_front_boundary='weak doorway offset prior; not observed geometry')
    if not path.exists():return prior_only(plan,folder,report,'no_pointmap')
    data=np.load(path);points=np.asarray(data['points']);valid=(data['mask']>.5)&np.isfinite(points).all(-1);height,width=valid.shape;excluded=np.zeros_like(valid)
    for obj in plan['objects']:
        if obj.get('evidence')=='front':excluded|=source_mask(folder,obj,(width,height))
    floor=estimate_floor(points,valid,excluded)
    if not floor:return prior_only(plan,folder,report,'floor_plane_unobservable')
    rotation=camera_pose([0,0,0],floor['pitch'])[:3,:3];leveled=points@rotation.T;scale=1.3/floor['distance'];rng=np.random.default_rng(0);masks=[];ceiling_mask=np.zeros_like(valid);opening_mask=np.zeros_like(valid)
    source=folder/'planning/visible_grounding.json'
    if source.exists():
        for detection in json.loads(source.read_text()).get('detections',[]):
            label=detection.get('label','').strip().lower();mask_path=folder/'planning'/detection.get('mask_path','')
            if label not in ('wall','ceiling','window','window frame','window sill','door frame') or not mask_path.is_file():continue
            mask=np.asarray(Image.open(mask_path).convert('L').resize((width,height),Image.Resampling.NEAREST))>127
            if label not in ('wall','ceiling'):opening_mask|=mask&valid&~excluded
            mask=binary_erosion(mask,iterations=2)&valid&~excluded
            if label=='wall':masks.append(mask)
            elif label=='ceiling':ceiling_mask|=mask
            else:opening_mask|=mask
    planes=[]
    for mask in masks:
        candidate=vertical_plane(leveled[mask&~opening_mask],rng)
        if candidate:planes.append(candidate)
    # Geometric evidence also works when object detection never requested walls.
    yy,_=np.indices(valid.shape);floor_distance=floor['distance'];floor_tolerance=max(.006,float(np.median(np.linalg.norm(points[valid],axis=1)))*.02)
    geometrical=valid&~excluded&~opening_mask&(yy>height*.15)&(yy<height*.8)&(abs(leveled[:,:,1]-floor_distance)>floor_tolerance)
    remaining=leveled[geometrical]
    for _ in range(4):
        candidate=vertical_plane(remaining,rng,minimum_fraction=.2)
        if candidate is None:break
        candidate['evidence_source']='unmasked_vertical_depth_plane';planes.append(candidate)
        tolerance=max(.004,float(np.median(np.linalg.norm(remaining,axis=1)))*.018);remaining=remaining[abs(remaining@candidate['normal']+candidate['offset'])>tolerance]
        if len(remaining)<80:break
    if not planes:return prior_only(plan,folder,report,'wall_planes_unobservable',floor=floor)
    angles=np.array([np.arctan2(p['normal'][2],p['normal'][0]) for p in planes]);weights=np.array([len(p['points'])*p['confidence'] for p in planes]);yaw=float(np.arctan2(np.sum(weights*np.sin(4*angles)),np.sum(weights*np.cos(4*angles)))/4)
    R=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    fitted=[]
    for p in planes:
        n=R@p['normal'];axis=0 if abs(n[0])>abs(n[2]) else 2
        if abs(n[axis])<.85:continue
        samples=p['points']@R.T*scale;intercept=float(np.median(samples[:,axis]));side=1 if intercept>0 else -1
        if axis==2 and side<0:continue
        fitted.append(dict(axis=axis,side=side,intercept=intercept,points_camera=(p['points']@rotation).tolist(),confidence=p['confidence'],noise=max(.025,p['noise']*scale),evidence_source=p.get('evidence_source','segmented_wall_plane')))
    # Validate every boundary against independent image-visible depth, before
    # any candidate changes room dimensions or the furniture fitting bounds.
    from .room_enclosure import screen_planes
    aligned=leveled@R.T*scale
    witness_cloud=aligned[valid&~opening_mask]
    witness_cloud=witness_cloud[::max(1,len(witness_cloud)//6000)]
    regions={}
    for obj in plan['objects']:
        if obj.get('evidence')!='front':continue
        region=source_mask(folder,obj,(width,height))&valid
        points_for_region=aligned[region]
        regions[obj['id']]=points_for_region[::max(1,len(points_for_region)//256)]
    fitted,plane_audit=screen_planes(fitted,witness_cloud,regions)
    report['enclosure_evidence']=dict(version=1,candidates=plane_audit,
      rejected=sum(not row['passed'] for row in plane_audit),
      policy='Reject boundaries contradicted by visible geometry; retain uncertain input dimensions, never shrink furniture to rescue a plane')
    if not fitted:return prior_only(plan,folder,report,'no_enclosing_wall_plane',floor=floor)
    # Use the outer stable planes, avoiding a near doorway surface as back wall.
    selected=[]
    for axis,side in [(0,-1),(0,1),(2,1)]:
        options=[p for p in fitted if p['axis']==axis and p['side']==side]
        if options:selected.append(max(options,key=lambda p:abs(p['intercept'])))
    left=next((p['intercept'] for p in selected if p['axis']==0 and p['side']==-1),None);right=next((p['intercept'] for p in selected if p['axis']==0 and p['side']==1),None);back=next((p['intercept'] for p in selected if p['axis']==2),None)
    size=old.copy();eye_x=0.
    if left is not None and right is not None:size[0]=right-left;eye_x=-(left+right)/2
    # A single wall measures camera-to-wall distance, not room width.
    # Retain the width prior and solve the camera offset conditionally.
    elif left is not None:
        size[0]=max(size[0],-left+.1);eye_x=-size[0]/2-left
    elif right is not None:
        size[0]=max(size[0],right+.1);eye_x=size[0]/2-right
    if back is not None:size[2]=back+.35
    if not ceiling_mask.any():
        y,_=np.indices(valid.shape);ceiling_mask=valid&~excluded&(y<height*.18)
    ceiling=leveled[ceiling_mask];ceiling_points=[]
    if len(ceiling)>80:
        # Horizontal ceiling requires positive evidence, not an upper-image label alone.
        q=np.median(ceiling,axis=0);_,_,v=np.linalg.svd(ceiling[::max(1,len(ceiling)//1500)]-q,full_matrices=False)
        if abs(v[-1,1])>.9 and q[1]<0:
            near=abs(ceiling[:,1]-q[1])<max(.008,np.median(np.linalg.norm(ceiling,axis=1))*.02)
            if near.mean()>.4:
                size[1]=1.3-float(np.median(ceiling[near,1]))*scale;ceiling_points=(ceiling[near][::max(1,int(near.sum())//24)]@rotation).tolist()
    if not np.isfinite(size).all() or (size<.5).any() or (size>30).any():return prior_only(plan,folder,report,'inconsistent_plane_extent',floor=floor)
    locked=bool(plan.get('room_size_input_explicit') or plan['room'].get('size_locked'))
    report.update(active=not locked,reason='explicit_room_size_retained' if locked else 'image_plane_evidence',estimated_size=size.tolist(),floor=floor,initial_yaw=yaw,initial_camera_x=eye_x,wall_orientation_concentration=float(abs(np.sum(weights*np.exp(4j*angles)))/sum(weights)),planes=selected,ceiling_points_camera=ceiling_points,confidence='partial' if left is None or right is None or back is None else 'observed_sides_and_back',limitations=['Single image scale remains ambiguous','Front wall extent uses a prior','Depth errors and non-Manhattan rooms can bias estimates'])
    report['prior_feasibility_adjustments']=[dict(axis='width',before=float(old[0]),after=float(size[0]),reason='observed camera-to-wall distance exceeds prior; minimal camera enclosure, not furniture spread')] if (left is None or right is None) and size[0]>old[0]+1e-6 else []
    if not locked:resize_room(plan,size)
    return save(plan,folder,report)

def prior_only(plan,folder,report,reason,floor=None):
    locked=bool(plan.get('room_size_input_explicit') or plan['room'].get('size_locked'))
    report.update(active=not locked,reason=reason,estimated_size=list(plan['room']['size']),floor=floor,initial_yaw=0.,initial_camera_x=0.,planes=[],ceiling_points_camera=[],wall_orientation_concentration=0.,confidence='prior_only',limitations=['No invented wall measurement; input dimensions retained as uncertain priors'])
    return save(plan,folder,report)

def save(plan,folder,report):
    if report.get('active'):
        from .layout_observability import policy
        report['observability']=policy(report)
    plan['joint_room_calibration']=report;(folder/'room_calibration.json').write_text(json.dumps(report,indent=2));return report

def geometric_residuals(report,size,K,pose):
    if not report.get('active'):return []
    floor=report.get('floor')
    if not floor:return []
    scale=(size[1]/2-pose[1,3])/max(floor['distance'],1e-6);out=[]
    for plane in report['planes']:
        cloud=np.asarray(plane['points_camera']);cloud=cloud[::max(1,len(cloud)//18)]
        world=cloud*scale@pose[:3,:3].T+pose[:3,3];axis=plane['axis'];out.extend(((world[:,axis]-plane['side']*size[axis]/2)/max(.05,plane['noise'])*.3).tolist())
    ceiling=np.asarray(report.get('ceiling_points_camera',[]))
    if len(ceiling):
        world=ceiling*scale@pose[:3,:3].T+pose[:3,3];out.extend(((world[:,1]+size[1]/2)/.08*.3).tolist())
    return out
