"""A room boundary cannot cut independently observed foreground geometry.

All decisions use camera-frame points, generic image masks and plane noise.
No furniture label, room type, desired size or occupancy target is used.
"""
import numpy as np

def containment(plane,cloud,regions=None):
    axis=int(plane['axis']);side=int(plane['side']);offset=float(plane['intercept'])
    cloud=np.asarray(cloud,float).reshape(-1,3);cloud=cloud[np.isfinite(cloud).all(1)]
    tolerance=max(3*float(plane.get('noise',.025)),abs(offset)*.03,1e-6)
    def excess(points):return side*(np.asarray(points)[:,axis]-offset)
    outside=float(np.mean(excess(cloud)>tolerance)) if len(cloud) else 0.
    contradicted=[];witnesses=[]
    for name,points in (regions or {}).items():
        points=np.asarray(points,float).reshape(-1,3);points=points[np.isfinite(points).all(1)]
        if len(points)<30:continue
        distance=float(np.median(excess(points)))
        row=dict(id=name,median_excess=distance,points=len(points),contradicts=distance>tolerance)
        witnesses.append(row)
        if row['contradicts']:contradicted.append(name)
    # 5% trimming tolerates sparse depth outliers, never a whole object's median.
    passed=not contradicted and outside<=.05
    return dict(passed=bool(passed),outside_fraction=outside,tolerance=tolerance,
                contradictory_regions=contradicted,witnesses=witnesses,
                reason='visible_geometry_outside_boundary' if not passed else 'visible_geometry_enclosed')

def screen_planes(planes,cloud,regions=None):
    accepted=[];audits=[]
    for plane in planes:
        audit=containment(plane,cloud,regions);audits.append(dict(axis=plane['axis'],side=plane['side'],intercept=plane['intercept'],**audit))
        if audit['passed']:accepted.append(dict(plane,containment=audit))
    return accepted,audits
