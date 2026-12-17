"""Image-grounded rectangular wall openings; no invented window location/grid."""
import json
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image


def project_opening(box,K,pose,room_size):
    """Choose the first wall crossed by the centre ray, then intersect corners."""
    dims=np.asarray(room_size,float);eye=np.asarray(pose)[:3,3]
    uv=np.array([[box[0],box[1]],[box[2],box[1]],[box[2],box[3]],[box[0],box[3]],[(box[0]+box[2])/2,(box[1]+box[3])/2]])
    directions=np.c_[uv,np.ones(5)]@np.linalg.inv(K).T@np.asarray(pose)[:3,:3].T
    hits=[]
    for axis in (0,2):
        for side in (-1,1):
            if abs(directions[-1,axis])<1e-8:continue
            distance=(side*dims[axis]/2-eye[axis])/directions[-1,axis]
            point=eye+directions[-1]*distance
            if distance>0 and (np.abs(point)<=dims/2+1e-6).all():hits.append((distance,axis,side))
    if not hits:raise ValueError('Window centre ray does not intersect an interior wall')
    _,axis,side=min(hits);den=directions[:4,axis]
    distance=(side*dims[axis]/2-eye[axis])/den
    if (distance<=0).any():raise ValueError('Opening corners cross behind the camera')
    points=eye+directions[:4]*distance[:,None];horizontal=2 if axis==0 else 0
    raw=np.array([[points[:,horizontal].min(),points[:,1].min()],[points[:,horizontal].max(),points[:,1].max()]])
    limits=np.array([dims[horizontal]/2,dims[1]/2])-.01
    bounds=np.clip(raw,-limits,limits)
    if (bounds[1]-bounds[0]<.05).any():raise ValueError('Opening too small after wall clipping')
    return dict(axis=axis,side=side,horizontal=horizontal,bounds=bounds.tolist(),raw_bounds=raw.tolist(),clipped=bool(np.max(np.abs(raw-bounds))>1e-6))


def integrate_image_openings(plan,folder,geometries,components):
    folder=Path(folder);path=folder/'planning/visible_grounding.json'
    if not path.exists() or not plan.get('architecture_inventory'):return
    data=json.loads(path.read_text());rows=data['detections']
    windows=[x for x in rows if x['label'].lower() in ('window','windows')]
    if not windows:windows=[x for x in rows if x['label'].lower()=='window frame']
    if not windows:return
    K=np.asarray(plan['reference_intrinsics']);pose=np.asarray(plan['front_alignment']['camera_to_world']);dims=np.asarray(plan['room']['size']);image=Image.open(folder/'source_front.png').convert('RGB')
    openings=[]
    for row in windows:
        opening=project_opening(row['box'],K,pose,dims);opening.update(kind='window',source_box=row['box'],detector_score=row['score']);openings.append(opening)
    def boxmesh(axis,side,horizontal,u0,u1,y0,y1,normal0,normal1,color):
        lo=np.zeros(3);hi=np.zeros(3);lo[horizontal],hi[horizontal]=u0,u1;lo[1],hi[1]=y0,y1
        lo[axis],hi[axis]=sorted([normal0,normal1]);mesh=trimesh.creation.box(extents=hi-lo);mesh.apply_translation((lo+hi)/2);mesh.visual.face_colors=color;return mesh
    for axis in (0,2):
      for side in (-1,1):
        selected=[x for x in openings if x['axis']==axis and x['side']==side]
        if not selected:continue
        horizontal=2 if axis==0 else 0;extent=dims[horizontal]/2;wall=side*dims[axis]/2
        cuts_u=sorted(set([-extent,extent]+[p for o in selected for p in np.array(o['bounds'])[:,0]]));cuts_y=sorted(set([-dims[1]/2,dims[1]/2]+[p for o in selected for p in np.array(o['bounds'])[:,1]]))
        parts=[]
        for ua,ub in zip(cuts_u[:-1],cuts_u[1:]):
          for ya,yb in zip(cuts_y[:-1],cuts_y[1:]):
            if any(a[0]<(ua+ub)/2<b[0] and a[1]<(ya+yb)/2<b[1] for a,b in [o['bounds'] for o in selected]):continue
            parts.append(boxmesh(axis,side,horizontal,ua,ub,ya,yb,wall,wall+side*.08,[240,236,223,255]))
        index=next(i for i,c in enumerate(components) if c['name']==f'room_{axis}_{int(side>0)}')
        geometries[index]=trimesh.util.concatenate(parts);components[index].update(faces=len(geometries[index].faces),bounds=geometries[index].bounds.tolist(),image_openings=selected)
    for index,o in enumerate(openings):
        axis,side,u=o['axis'],o['side'],o['horizontal'];(u0,y0),(u1,y1)=o['bounds'];wall=side*dims[axis]/2;thickness=min(.045,(u1-u0)*.06,(y1-y0)*.06)
        bars=[boxmesh(axis,side,u,a,b,c,d,wall-.035,wall+.035,[245,243,235,255]) for a,b,c,d in [(u0,u0+thickness,y0,y1),(u1-thickness,u1,y0,y1),(u0,u1,y0,y0+thickness),(u0,u1,y1-thickness,y1)]]
        sill=boxmesh(axis,side,u,u0,u1,y1-thickness,y1,wall-side*.12,wall+side*.025,[245,243,235,255])
        # An opaque distant image-backed pane retains the observed exterior;
        # transparency and physically correct unseen exterior are not inferred.
        pane=boxmesh(axis,side,u,u0,u1,y0,y1,wall+side*.015,wall+side*.02,[220,228,230,255])
        cam=(pane.vertices-pose[:3,3])@pose[:3,:3];pixels=cam@K.T;pixels=pixels[:,:2]/pixels[:,2:]
        uv=np.c_[pixels[:,0]/image.width,1-pixels[:,1]/image.height]
        pane.visual=trimesh.visual.texture.TextureVisuals(uv=uv,image=image)
        for suffix,mesh,material in [('frame',trimesh.util.concatenate(bars),'window_frame'),('sill',sill,'window_frame'),('pane',pane,'generated_asset')]:
            name=f'window_{suffix}_{index:02d}';geometries.append(mesh);components.append(dict(name=name,group=f'window_{index:02d}',material=material,faces=len(mesh.faces),bounds=mesh.bounds.tolist(),source_box=o['source_box']))
    plan['room']['openings']=openings
    report=dict(openings=openings,method='source box rays intersect fitted room walls; image-backed pane and explicit frame/sill',limitations=['Rectangular opening approximation; no inferred mullion grid','Outside image is baked and opaque, not a reconstructed exterior','Wall and camera estimates can bias window size; clipping is reported'])
    (folder/'planning/architecture_geometry.json').write_text(json.dumps(report,indent=2))
