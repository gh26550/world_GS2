"""Globally choose distinct, non-conflicting instance masks."""
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix

def assign(quality,candidates,min_quality=.45,max_overlap=.2,related_objects=()):
    quality=np.asarray(quality,dtype=float)
    if quality.ndim!=2 or quality.shape[1]!=len(candidates):raise ValueError('Mask assignment shape mismatch')
    related={frozenset(pair) for pair in related_objects}
    n,m=quality.shape;eligible=[(i,j) for i in range(n) for j in range(m) if np.isfinite(quality[i,j]) and quality[i,j]>=min_quality]
    if any(not any(a==i for a,b in eligible) for i in range(n)):raise RuntimeError('No semantically supported candidate above the existing quality threshold for every object')
    by_object={i:[] for i in range(n)};by_mask={j:[] for j in range(m)}
    for k,(i,j) in enumerate(eligible):by_object[i].append(k);by_mask[j].append(k)
    ri=[];ci=[];values=[];lower=[];upper=[]
    def constraint(columns,lo,hi):
        row=len(lower);ri.extend([row]*len(columns));ci.extend(columns);values.extend([1.]*len(columns));lower.append(lo);upper.append(hi)
    for cols in by_object.values():constraint(cols,1,1)
    for cols in by_mask.values():
        if cols:constraint(cols,0,1)
    counts=[int(np.count_nonzero(x)) for x in candidates];conflicts=[];active=[j for j in range(m) if by_mask[j]]
    for a,j in enumerate(active):
        for k in active[a+1:]:
            # A conflict matters only if two distinct objects can select the masks.
            object_pairs=[(eligible[x][0],eligible[y][0]) for x in by_mask[j] for y in by_mask[k] if eligible[x][0]!=eligible[y][0]]
            if not object_pairs:continue
            overlap=np.count_nonzero(candidates[j]&candidates[k])/max(1,min(counts[j],counts[k]))
            if overlap>max_overlap:
                # Only unrelated objects conflict: shelves and their contents are hierarchical.
                for x in by_mask[j]:
                    for y in by_mask[k]:
                        a,b=eligible[x][0],eligible[y][0]
                        if a!=b and frozenset((a,b)) not in related:constraint([x,y],0,1)
                conflicts.append(dict(a=j,b=k,overlap=float(overlap)))
    matrix=coo_matrix((values,(ri,ci)),shape=(len(lower),len(eligible))).tocsc()
    result=milp(c=-np.array([quality[i,j] for i,j in eligible]),integrality=np.ones(len(eligible)),bounds=Bounds(0,1),
      constraints=LinearConstraint(matrix,lower,upper),options={'time_limit':30.,'mip_rel_gap':0.})
    if result.x is None or not result.success:raise RuntimeError('No proven feasible conflict-free full-scene assignment: '+str(result.message))
    selected={i:j for value,(i,j) in zip(result.x,eligible) if value>.5}
    if len(selected)!=n:raise RuntimeError('Incomplete integer mask assignment')
    return selected,dict(method='joint_quality_and_pixel_conflict_milp',min_quality=min_quality,max_overlap=max_overlap,
      eligible_pairs=len(eligible),conflicts=conflicts,selected={str(i):j for i,j in selected.items()},objective=float(sum(quality[i,j] for i,j in selected.items())))
