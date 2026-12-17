"""Conditional identifiability of a room from one image; no occupancy target."""
import numpy as np

VERSION=2
CAMERA_HEIGHT=1.3
FRONT_OFFSET=.35

def policy(report):
    size=np.asarray(report['estimated_size'],float)
    planes=report.get('planes',[])
    by_side={(p['axis'],p['side']):p for p in planes}
    observed=[(0,-1) in by_side and (0,1) in by_side,
              bool(report.get('ceiling_points_camera')),
              (2,1) in by_side]
    axes=[]
    for axis,name in enumerate(['width','height','length']):
        relevant=[p for p in planes if p['axis']==axis]
        noise=sum(float(p.get('noise',.05)) for p in relevant)
        confidence=min([float(p.get('confidence',1.)) for p in relevant] or [1.])
        sigma=float(np.clip(max(.04,noise/max(size[axis],.5)/np.sqrt(max(.1,confidence))),.04,.2))
        axes.append(dict(axis=name,observable=bool(observed[axis]),source='opposing_wall_planes' if axis==0 and observed[axis] else 'floor_and_ceiling_planes' if axis==1 and observed[axis] else 'back_plane_with_declared_front_offset_prior' if axis==2 and observed[axis] else 'retained_input_prior_unobserved',log_sigma=sigma if observed[axis] else None,log_radius=3*sigma if observed[axis] else 1e-7,uncertainty='conditional_on_depth_and_scale_gauge' if observed[axis] else 'unobserved_not_identified',fixed_representative_prior=not observed[axis]))
    concentration=float(report.get('wall_orientation_concentration',1. if planes else 0.))
    yaw_sigma=float(np.clip(np.sqrt(max(0.,-2*np.log(max(concentration,1e-6))))/4,.03,.15))
    camera_x=float(report.get('initial_camera_x',0.))
    x_noise=max([float(p.get('noise',.05)) for p in planes if p['axis']==0] or [.05])
    return dict(version=VERSION,axes=axes,camera_height_prior=CAMERA_HEIGHT,front_offset_prior=FRONT_OFFSET,
        camera_x=camera_x,camera_x_radius=max(.15,3*x_noise) if any(p['axis']==0 for p in planes) else 1e-7,
        camera_yaw=float(report.get('initial_yaw',0.)),camera_yaw_sigma=yaw_sigma,
        camera_yaw_radius=min(.35,3*yaw_sigma) if planes else 1e-7,
        occupancy_target=False,center_target=False,unknown_dimensions_optimized=False,policy_scope='final representative enclosure; not a measured confidence interval',
        limitations=['Unseen dimensions remain explicit priors, not measurements',
                    'Absolute scale is a declared camera-height gauge',
                    'Front extent remains a declared camera-to-front offset prior'])

def log_size_bounds(report):
    p=policy(report);seed=np.log(report['estimated_size']);radius=np.array([a['log_radius'] for a in p['axes']])
    return np.maximum(seed-radius,np.log(.5)),np.minimum(seed+radius,np.log(30.))

def dimension_residuals(report,size):
    p=policy(report);relative=np.log(np.asarray(size)/np.asarray(report['estimated_size']))
    return [float(relative[i]/axis['log_sigma']) for i,axis in enumerate(p['axes']) if axis['observable']]
