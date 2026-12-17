"""Experimental support-aware distance-field and population placement.

Inspired by REST3D and phi-Scene; not a reproduction or dynamics simulator.
Convex collision proxies never replace the rendered or exported geometry.
"""
import json,time
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError
from .joint_object_placement import hierarchy_order, descendants, coupled_proposals

class CollisionDistance:
    """Sampled bidirectional inside distance to unions of convex collision parts.

    Inside each convex part max(plane equations) is negative interior distance.
    Outside values are only a plane-distance bound, NOT an exact Euclidean SDF.
    The union proxy can overfill original cavities. We report that explicitly.
    """
    def __init__(self, meshes, *, samples=96):
        started=time.monotonic();self.meshes=meshes;self.planes={};self.points={};self.metadata={}
        for key,mesh in meshes.items():
            areas=np.asarray(mesh.area_faces)
            if areas.sum()>0:
                cumulative=np.cumsum(areas)/areas.sum()
                indices=np.minimum(np.searchsorted(cumulative,(np.arange(samples)+.5)/samples),len(mesh.faces)-1)
                points=mesh.triangles_center[indices]
            else:points=np.asarray(mesh.vertices)[:samples]
            self.points[key]=np.asarray(points)
            try:
                if mesh.is_convex:
                    parts=[dict(vertices=mesh.vertices)];method='convex_original'
                else:
                    parts=trimesh.decomposition.convex_decomposition(mesh,maxConvexHulls=8,resolution=20000,maxRecursionDepth=5,asyncACD=False)
                    method='vhacd_union'
                planes=[ConvexHull(part['vertices']).equations for part in parts]
                if not planes:raise ValueError('Empty collision decomposition')
                self.planes[key]=planes
                self.metadata[key]=dict(method=method,parts=len(planes),source_watertight=bool(mesh.is_watertight),approximate=True)
            except (ValueError,RuntimeError,QhullError) as error:
                self.planes[key]=[];self.metadata[key]=dict(method='unavailable',reason=str(error),approximate=True)
        self.build_seconds=time.monotonic()-started
    def inside(self,key,points,transform):
        if not self.planes[key]:return np.zeros(len(points))
        local=trimesh.transform_points(points,np.linalg.inv(transform))
        # Negative inside; negate for positive penetration estimate.
        signed=np.min(np.stack([np.max(local@p[:,:3].T+p[:,3],axis=1) for p in self.planes[key]]),axis=0)
        return np.maximum(-signed,0.)
    def evaluate(self,rows,meshes,transforms):
        cost=0.;details=[]
        for row in rows:
            if not (row['surface_contact_or_intersection'] or row['positive_containment_sample']):continue
            a,b=row['a'],row['b'];scale=max(.05,min(np.linalg.norm(meshes[a].extents),np.linalg.norm(meshes[b].extents)))
            tolerance=scale*1e-5
            samples=[]
            for active,fixed in [(a,b),(b,a)]:
                points=trimesh.transform_points(self.points[active],transforms[active])
                samples.extend(np.maximum(self.inside(fixed,points,transforms[fixed])-tolerance,0.))
            samples=np.asarray(samples)
            value=float(np.mean(samples)/scale) if len(samples) else 0.
            # Real events with unavailable/inaccurate proxies remain visible.
            unresolved=bool(row['correction_candidate'])
            pair_cost=value+(.01 if unresolved else 0.)
            cost+=pair_cost
            details.append(dict(a=a,b=b,sampled_mean_inside=float(samples.mean()) if len(samples) else 0.,sampled_max_inside=float(samples.max()) if len(samples) else 0.,normalized_cost=pair_cost,declared_support_pair=row['declared_support_pair'],proxy_available=bool(self.planes[a] and self.planes[b])))
        return float(cost),details

class ResearchPlacement:
    def __init__(self,plan,meshes,*,seed=22031,population=24):
        self.plan=plan;self.objects={o['id']:o for o in plan['objects']};self.metric=CollisionDistance(meshes);self.rng=np.random.default_rng(seed);self.population=population;self.trace=[];self.elite=[];self.mean=None;self.std=None;self.support_audit=[]
        # Support declarations are hypotheses, not new user requirements.
        for key,o in self.objects.items():
            parent=o.get('support','floor')
            if o.get('placement_spec',{}).get('basis')=='image_anchor':status='unknown_image_anchor_not_verified'
            elif parent in self.objects or parent=='floor':status='geometric_support_available'
            else:status='unsupported_hypothesis_not_reassigned'
            self.support_audit.append(dict(object=key,parent=parent,status=status,source=o.get('placement_spec',{}).get('source','existing_plan'),semantic_gate=False))
    def contact_cost(self,meshes):
        room=np.asarray(self.plan['room']['size'])/2;cost=0.;checks=[]
        for key,obj in self.objects.items():
            contacts=obj.get('support_observation',{}).get('contact_targets',[])
            if 'wall' not in contacts:continue
            mesh=meshes[key];gaps=[abs(mesh.bounds[side,axis]-(-room[axis] if side==0 else room[axis])) for axis in (0,2) for side in (0,1)]
            gap=float(min(gaps));cost+=.2*gap/max(.05,np.linalg.norm(mesh.extents))
            checks.append(dict(object=key,target='wall',nearest_plane_gap=gap,role='soft_image_contact_hypothesis',mandatory=False))
        return cost,checks
    def cost(self,rows,meshes,transforms):
        from .learned_scene import contact_height
        residual=0.
        for key,obj in self.objects.items():
            mesh=meshes[key];parent=obj.get('support','floor');basis=obj.get('placement_spec',{}).get('basis');scale=max(.05,np.linalg.norm(mesh.extents))
            if basis=='ceiling_contact':gap=mesh.bounds[0,1]+self.plan['room']['size'][1]/2
            elif basis in ('absolute_height','image_anchor'):continue
            elif parent=='floor':gap=mesh.bounds[1,1]-self.plan['room']['size'][1]/2
            elif parent in self.objects:
                try:gap=contact_height(meshes[parent],mesh,target_height=mesh.bounds[1,1] if obj.get('support_observation') else None)-mesh.bounds[1,1]
                except ValueError:residual+=1.;continue
            else:continue
            residual+=abs(float(gap))/scale
        return self.metric.evaluate(rows,meshes,transforms)[0]+residual+self.contact_cost(meshes)[0]
    def settle(self,transforms,base):
        from .learned_scene import contact_height
        result={k:v.copy() for k,v in transforms.items()}
        for key in hierarchy_order(self.objects,self.objects):
            obj=self.objects[key];parent=obj.get('support','floor');mesh=base[key].copy().apply_transform(result[key]);basis=obj.get('placement_spec',{}).get('basis')
            if basis=='ceiling_contact':dy=-self.plan['room']['size'][1]/2-mesh.bounds[0,1]
            elif basis in ('absolute_height','image_anchor'):continue
            elif parent=='floor':dy=self.plan['room']['size'][1]/2-mesh.bounds[1,1]
            elif parent in self.objects:
                parent_mesh=base[parent].copy().apply_transform(result[parent]);dy=contact_height(parent_mesh,mesh,target_height=mesh.bounds[1,1] if obj.get('support_observation') else None)-mesh.bounds[1,1]
            else:continue
            result[key][1,3]+=dy
        return result
    def proposals(self,rows,meshes,iteration):
        # Direct support contact is allowed, but measured interior overlap is not ignored.
        # Query geometry is in current coordinates; proxy transform supplied by caller.
        _,depths=self.metric.evaluate(rows,meshes,self.current_transforms)
        deep={(x['a'],x['b']) for x in depths if x['declared_support_pair'] and x['sampled_mean_inside']>0}
        rows=[dict(row,correction_candidate=True) if (row['a'],row['b']) in deep else row for row in rows]
        ordinary=coupled_proposals(rows,meshes,self.objects)
        # First local groups, then collisions across supporting groups.
        def support_root(key):
            seen=set()
            while self.objects[key].get('support') in self.objects:
                if key in seen:raise ValueError('Cyclic support graph')
                seen.add(key);key=self.objects[key]['support']
            return key
        local=[];global_moves=[]
        for proposal in ordinary:
            proposal=dict(proposal)
            roots={support_root(k) for k in proposal['motion']}
            proposal['phase']='local_support' if len(roots)==1 else 'global_groups'
            (local if len(roots)==1 else global_moves).append(proposal)
        # Contact hypotheses generate alternatives; they are not hard semantic gates.
        contact_moves=[];room=np.asarray(self.plan['room']['size'])/2
        for key,obj in self.objects.items():
            if 'wall' not in obj.get('support_observation',{}).get('contact_targets',[]):continue
            choices=[]
            for axis in (0,2):
                for side in (0,1):
                    delta=(-room[axis] if side==0 else room[axis])-meshes[key].bounds[side,axis];choices.append((abs(delta),axis,delta))
            for _,axis,delta in sorted(choices)[:2]:
                for fraction in (.25,.5,1.):
                    v=np.zeros(3);v[axis//2]=delta*fraction
                    contact_moves.append(dict(kind='image_contact_alternative',phase='local_support',component=[key],motion={key:v.tolist()}))
        # Population candidates move every relevant support group together.
        roots=sorted({support_root(k) for row in rows if row['correction_candidate'] for k in [row['a'],row['b']] if k in self.objects})
        candidates=[]
        if roots:
            n=3*len(roots)
            if self.mean is None or len(self.mean)!=n:
                self.mean=np.zeros(n);scale=np.mean([np.linalg.norm(meshes[k].extents[[0,2]]) for k in roots]);self.std=np.tile([scale*.08,scale*.08,5.],len(roots))
            self.elite=[]
            for i in range(self.population):
                vector=self.rng.normal(self.mean,self.std)
                # No unbounded rotations or semantic redesign in this trial.
                vector[2::3]=np.clip(vector[2::3],-15.,15.)
                candidates.append(dict(kind='cem_joint_population',phase='global_groups',component=roots,motion={key:vector[3*j:3*j+3].tolist() for j,key in enumerate(roots)},population_vector=vector.tolist()))
        # Population is interleaved so a time budget cannot starve it behind all heuristic candidates.
        out=[dict(kind='local_support_settling',phase='local_support',component=sorted(self.objects),motion={})]+contact_moves+local[:12]
        for i in range(max(len(global_moves),len(candidates))):
            if i<len(global_moves):out.append(global_moves[i])
            if i<len(candidates):out.append(candidates[i])
        out+=local[12:]
        return out
    def observe(self,proposal,loss):
        if 'population_vector' in proposal:self.elite.append((loss,np.array(proposal['population_vector'])))
    def update_population(self):
        if not self.elite:return
        elite=sorted(self.elite,key=lambda x:x[0])[:max(2,len(self.elite)//4)];vectors=np.array([v for _,v in elite]);self.mean=vectors.mean(0);self.std=np.maximum(vectors.std(0),self.std*.4)
        self.trace.append(dict(evaluated=len(self.elite),elite=len(elite),best_objective=float(elite[0][0])))
    def report(self,initial,final,meshes,transforms):
        _,pairs=self.metric.evaluate(final,meshes,transforms)
        return dict(research_inspired_trial=True,not_paper_reproduction=True,dynamics_simulation=False,support_hypotheses=self.support_audit,contact_checks_after=self.contact_cost(meshes)[1],collision_proxies=self.metric.metadata,proxy_build_seconds=self.metric.build_seconds,distance_definition='sampled bidirectional convex-union interior plane distance; exact Euclidean SDF and penetration volume not claimed',distance_pairs_after=pairs,physical_cost_before=self.cost(initial,self.metric.meshes,{k:np.eye(4) for k in meshes}),physical_cost_after=self.cost(final,meshes,transforms),population_history=self.trace,limitations=['Convex decomposition may fill gaps or miss thin geometry','Support parent and dimensions remain uncertain; no category-specific reassignment or rescaling','Only translational contact settling; no gravity, friction, mass or center-of-mass simulation'])
