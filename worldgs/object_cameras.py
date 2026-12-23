"""Geometry-driven camera candidates and quality-aware next-best-view selection.
All images remain whole-scene views. Thresholds are engineering defaults, not
published guarantees; unreachable surfaces are reported rather than fabricated.
"""
import numpy as np
from scipy.ndimage import binary_erosion
from .mesh_scene import look_at
from .geometry import intrinsics
from .room_cameras import safe_eye
from .reference_cameras import dense_camera_plan
from .reference_coverage import scaled_intrinsics


def area_weights(areas,owners,components):
    weights=np.zeros(len(areas),float)
    room_count=max(1,sum(c.get('group')=='room' for c in components))
    for i,c in enumerate(components):
        mask=owners==i
        total=areas[mask].sum()
        if total>0:weights[mask]=areas[mask]/total/(room_count if c.get('group')=='room' else 1.)
    return weights


def direction_novelty(direction,previous):
    direction=np.asarray(direction,float);direction/=max(np.linalg.norm(direction),1e-9)
    if not previous:return 1.
    cosine=max(float(direction@v) for v in previous)
    return float(np.clip((1-cosine)/(1-np.cos(np.deg2rad(35))),0,1))


def object_camera_plan(layout,size,count=480,diagnostics=None):
    room=layout['shapes'][0];shapes=layout['shapes'][1:]
    lo,hi=np.asarray(room['min']),np.asarray(room['max']);floor=hi[1]
    furniture=[c for c in layout['components'] if c.get('material')=='generated_asset']
    global_target=min(96,count)
    global_views=dense_camera_plan(layout['shapes'],size,global_target,allow_partial=True)
    free=[]
    for h in [.85,1.4,2.0]:
        y=floor-h
        if not lo[1]+.2<y<hi[1]-.2:continue
        for x in np.linspace(lo[0]+.3,hi[0]-.3,9):
            for z in np.linspace(lo[2]+.3,hi[2]-.3,9):
                eye=np.array([x,y,z])
                if safe_eye(eye,room,shapes,margin=.18):free.append(eye)
    groups=[]
    def proposals(target,bounds,kind,focus,prefix,limit):
        extent=bounds[1]-bounds[0]
        fov=65.;radius=max(.8,float(np.linalg.norm(extent[[0,2]])*.5/np.tan(np.deg2rad(fov/2))*1.25))
        eyes=list(free)
        for h in [.7,1.2,1.8,2.25]:
            for angle in np.linspace(0,2*np.pi,20,endpoint=False):
                for scale in [1.,1.4]:
                    eye=target+np.array([radius*scale*np.cos(angle),0,radius*scale*np.sin(angle)])
                    eye[1]=floor-h
                    if safe_eye(eye,room,shapes,margin=.18):eyes.append(eye)
        # Spread candidates over azimuth/elevation and distance before rendering.
        bins={}
        for eye in eyes:
            delta=eye-target;distance=np.linalg.norm(delta)
            if distance<.65:continue
            az=int((np.arctan2(delta[2],delta[0])+np.pi)/(2*np.pi)*16)%16
            el=int(np.clip((floor-eye[1])/.6,0,4))
            fit=abs(np.log(distance/radius))
            key=(az,el)
            if key not in bins or fit<bins[key][0]:bins[key]=(fit,eye)
        ordered=sorted(bins.items(),key=lambda x:(x[0][1]%2,x[0][0]%4,x[0][0],x[1][0]))
        rows=[]
        for _,(_,eye) in ordered[:limit]:
            name=prefix+'_'+str(len(rows)).zfill(3)
            rows.append(dict(id=name,file_path=name+'.png',target=kind,focus_objects=focus,
                camera_kind=kind,K=intrinsics(size,fov).tolist(),
                transform_matrix=look_at(eye,target).tolist(),split='view',height_above_floor=float(floor-eye[1])))
        return rows
    for i,c in enumerate(furniture):
        bounds=np.asarray(c['bounds']);target=bounds.mean(0)
        groups.append(proposals(target,bounds,'object_quality',[c['name']],f'object_{i:02d}',72))
    pairs=sorted([(np.linalg.norm(np.asarray(a['bounds']).mean(0)-np.asarray(b['bounds']).mean(0)),i,j)
                 for i,a in enumerate(furniture) for j,b in enumerate(furniture) if i<j])
    relations=[]
    for _,i,j in pairs[:min(10,len(pairs))]:
        a,b=furniture[i],furniture[j];ba,bb=np.asarray(a['bounds']),np.asarray(b['bounds'])
        bounds=np.stack([np.minimum(ba[0],bb[0]),np.maximum(ba[1],bb[1])])
        relations+=proposals(bounds.mean(0),bounds,'relation_quality',[a['name'],b['name']],f'pair_{i:02d}_{j:02d}',16)
    # Keep room context and distribute object candidates equally, independent of furniture count.
    rows=list(global_views);pools=groups+[relations];positions=[0]*len(pools)
    while len(rows)<count and any(positions[i]<len(pool) for i,pool in enumerate(pools)):
        for i,pool in enumerate(pools):
            if positions[i]<len(pool) and len(rows)<count:
                rows.append(pool[positions[i]]);positions[i]+=1
    # A context-view quota is a preference, never a prerequisite for object views.
    # Keep existing physical safety and geometric novelty checks unchanged.
    from .camera_expansion import expansion_candidates
    expansion_counts=[]
    for round_id in range(1,5):
        if len(rows)>=count:break
        extra=expansion_candidates(layout,size,rows,round_id,count-len(rows))
        rows.extend(extra);expansion_counts.append(len(extra))
        if not extra:break
    if diagnostics is not None:
        diagnostics.update(requested=count,context_requested=global_target,context_available=len(global_views),
          object_candidates=[len(g) for g in groups],relation_candidates=len(relations),free_grid_positions=len(free),
          expansion_counts=expansion_counts,total=len(rows),room_dimensions=(hi-lo).tolist(),
          safety_policy='existing safe_eye margins retained; no furniture movement or fabricated duplicate padding',
          warnings=(['Room dimension below one metre; inspect inferred layout independently of camera count'] if np.min((hi-lo)[[0,2]])<1 else []))
    return rows


def measure_view(hit,pose,owners,components):
    valid=hit['faces']>=0;ids=np.full(valid.shape,-1,int);ids[valid]=owners[hit['faces'][valid]]
    metrics={};pixel_count=valid.size
    for i,c in enumerate(components):
        if c.get('material')!='generated_asset':continue
        mask=ids==i;n=int(mask.sum())
        if not n:continue
        y,x=np.where(mask);edge=mask&~binary_erosion(mask)
        boundary=int(edge.sum());clipped=int(mask[0].sum()+mask[-1].sum()+mask[:,0].sum()+mask[:,-1].sum())
        rays=hit['xyz'][mask]-np.asarray(pose)[:3,3];rays/=np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-9)
        incidence=float(np.abs((hit['normals'][mask]*rays).sum(1)).mean())
        metrics[c['name']]=dict(pixels=n,fraction=n/pixel_count,box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)],
            contour_pixels=boundary,clipped_contour_fraction=clipped/max(boundary,1),incidence=incidence,
            quality=float(min(1,n/(pixel_count*.04))*incidence*(1-min(1,clipped/max(boundary,1)))))
    return metrics


class ObjectViewSelection:
    def __init__(self,frames,source,renderer,owners,components,size):
        from worldgs.camera_metrics import camera_quality
        self.frames=frames;self.renderer=renderer;self.owners=owners;self.components=components;self.size=size
        self.weights=area_weights(renderer.mesh.area_faces,owners,components)
        self.quality=np.zeros(len(owners));self.faces=[];self.safe=[];self.metrics=[];self.face_quality=[]
        self.directions={c['name']:[] for c in components if c.get('material')=='generated_asset'}
        self.centers={c['name']:np.asarray(c['bounds']).mean(0) for c in components if c.get('material')=='generated_asset'}
        for j,f in enumerate(frames):
            hit=renderer.render(scaled_intrinsics(f['K'],size,96),np.asarray(f['transform_matrix']),96)
            faces=np.unique(hit['faces'][hit['faces']>=0]);self.faces.append(faces)
            q=np.zeros(len(owners));valid=hit['faces']>=0
            if valid.any():
                rays=hit['xyz'][valid]-np.asarray(f['transform_matrix'])[:3,3];rays/=np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-9)
                incidence=np.abs((hit['normals'][valid]*rays).sum(1));np.maximum.at(q,hit['faces'][valid],incidence)
            self.face_quality.append(q.astype(np.float32));m=measure_view(hit,f['transform_matrix'],owners,components);self.metrics.append(m)
            focus=f.get('focus_objects',[])
            good=all(name in m and m[name]['fraction']>=.006 and m[name]['clipped_contour_fraction']<.08 for name in focus)
            self.safe.append(bool(camera_quality(hit,owners,components)['safe'] and good))
            f['camera_selection']=dict(policy='object_quality_v1',objects=m,focus_eligible=good)
            if (j+1)%80==0:print(f'Camera quality evaluated {j+1}/{len(frames)}',flush=True)
        hit=renderer.render(scaled_intrinsics(source['K'],size,96),np.asarray(source['transform_matrix']),96)
        self.quality[hit['faces'][hit['faces']>=0]]=.5
        self._record_directions(source,measure_view(hit,source['transform_matrix'],owners,components))
    def _record_directions(self,frame,metrics):
        eye=np.asarray(frame['transform_matrix'])[:3,3]
        for name,m in metrics.items():
            if m['quality']<.15:continue
            direction=eye-self.centers[name];direction/=max(np.linalg.norm(direction),1e-9)
            self.directions[name].append(direction)
    def score(self,i):
        q=self.face_quality[i];gain=float((np.maximum(q-self.quality,0)*self.weights).sum())
        eye=np.asarray(self.frames[i]['transform_matrix'])[:3,3];useful=0.
        for name,m in self.metrics[i].items():
            novelty=direction_novelty(eye-self.centers[name],self.directions[name])
            deficit=1/np.sqrt(1+len(self.directions[name]))
            useful+=m['quality']*(.25+.75*novelty)*deficit
        overlap=float(self.weights[(q>.2)&(self.quality>.2)].sum()/max(self.weights[q>.2].sum(),1e-9))
        return gain*(.3+.7*overlap)+useful+.1*overlap
    def choose(self,remaining):return max(remaining,key=lambda i:(self.safe[i],self.score(i)))
    def accept(self,index):
        self.quality=np.maximum(self.quality,self.face_quality[index]);self._record_directions(self.frames[index],self.metrics[index])
    def coverage(self,owners,components):
        return {c['name']:dict(area_quality=float(np.sum(self.renderer.mesh.area_faces[owners==i]*self.quality[owners==i])/max(self.renderer.mesh.area_faces[owners==i].sum(),1e-9)),accepted_directions=len(self.directions.get(c['name'],[]))) for i,c in enumerate(components)}


def verify_focus_visibility(renderer,frame,owners,components,size):
    """Finalist check with true isolated-object silhouettes, without generating RGB."""
    import trimesh
    from .mesh_scene import MeshRenderer
    focus=frame.get('focus_objects',[])
    if not focus:return dict(passed=True,objects=[],scope='context view; no mandatory object target')
    K=scaled_intrinsics(frame['K'],size,256);pose=np.asarray(frame['transform_matrix'])
    hit=renderer.render(K,pose,256);rows=[]
    for name in focus:
        i=next(j for j,c in enumerate(components) if c['name']==name)
        face_mask=owners==i
        isolated=trimesh.Trimesh(vertices=renderer.mesh.vertices,faces=renderer.mesh.faces[face_mask],process=False)
        single=MeshRenderer(isolated,[components[i]],np.zeros(face_mask.sum(),np.int32)).render(K,pose,256)
        silhouette=single['faces']>=0
        visible=(hit['faces']>=0)&(owners[np.maximum(hit['faces'],0)]==i)
        ratio=float(visible.sum()/max(silhouette.sum(),1))
        border=bool(silhouette[0].any() or silhouette[-1].any() or silhouette[:,0].any() or silhouette[:,-1].any())
        rows.append(dict(object=name,visible_fraction=ratio,projected_fraction=float(visible.mean()),clipped=border,
                         passed=bool(ratio>=.45 and visible.mean()>=.006 and not border)))
    return dict(passed=all(r['passed'] for r in rows),objects=rows,scope='256px isolated silhouette versus full-scene visibility')
