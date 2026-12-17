"""Constrained floor-plan placement with fixed asset footprints and headings."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def solve_positions(proposed, lower, upper, half, heights, objects, relations, eye):
    count = len(objects)
    size = 2 * count
    bounds_lo = list(lower.ravel()) + [0.] * size
    bounds_hi = list(upper.ravel()) + [np.inf] * size
    costs = [0.] * size + [1.] * size
    integral = [0] * (2 * size)
    rows = []

    def limit(terms, upper_bound):
        rows.append((terms, upper_bound))

    def either(alternatives):
        switches = {}
        for terms, bound in alternatives:
            worst = sum(c * (bounds_hi[k] if c > 0 else bounds_lo[k])
                        for k, c in terms.items() if c)
            slack = max(0., worst - bound)
            if slack <= 0:
                return
            index = len(costs)
            switches[index] = -1.
            bounds_lo.append(0.)
            bounds_hi.append(1.)
            costs.append(0.)
            integral.append(1)
            limit(terms | {index: slack}, bound + slack)
        limit(switches, -1.)

    for k, value in enumerate(proposed.ravel()):
        limit({k: 1., size+k: -1.}, value)
        limit({k: -1., size+k: -1.}, -value)

    ids = {obj['id']: i for i, obj in enumerate(objects)}
    for i, obj in enumerate(objects):
        if heights[i, 0] < eye[1]+.2 and heights[i, 1] > eye[1]-.2:
            either([({2*i+axis: sign}, sign*eye[axis*2]-half[i,axis]-.201)
                    for axis in range(2) for sign in (-1, 1)])
        for j in range(i):
            if obj.get('support')==objects[j]['id'] or objects[j].get('support')==obj['id']:continue
            if min(heights[i,1], heights[j,1])-max(heights[i,0], heights[j,0]) <= .02:
                continue
            either([({2*i+axis: sign, 2*j+axis: -sign}, -half[i,axis]-half[j,axis]-.01)
                    for axis in range(2) for sign in (-1, 1)])
        parent = obj.get('support', 'floor')
        if parent != 'floor':
            j = ids[parent]
            clearance = half[j]-half[i]-.011
            if (clearance < 0).any():
                raise ValueError(f'{obj["id"]} does not fit on support {parent}')
            for axis in range(2):
                for sign in (-1, 1):
                    limit({2*i+axis: sign, 2*j+axis: -sign}, clearance[axis])

    # Detect mutually impossible siblings before asking the MILP to solve them.
    # Keep unrelated collisions strict; a shared support is not permission to overlap.
    for i,obj in enumerate(objects):
        parent=obj.get('support','floor')
        if parent=='floor':continue
        j=ids[parent]
        for k in range(i):
            other=objects[k]
            if other.get('support','floor')!=parent:continue
            if min(heights[i,1],heights[k,1])-max(heights[i,0],heights[k,0])<=.02:continue
            travel=(half[j]-half[i]-.011)+(half[j]-half[k]-.011)
            separation=half[i]+half[k]+.01
            if (travel<separation).all():
                raise ValueError('Infeasible shared support: '+obj['id']+' and '+other['id']+' cannot fit without overlap on '+parent+
                  '. Check whole-object versus component duplication and explicit containment/support hierarchy. '
                  'Do not delete a separately visible object, relax collision checks, or move it to an unrelated surface merely to pass. '
                  'If one entry already includes the other, represent that component explicitly with its parent rather than as a second independent solid.')

    for rel in relations:
        i = ids[rel['subject']]
        kind = rel['relation']
        if kind == 'against_wall':
            either([({2*i+axis: 1.}, lower[i,axis]+.30) for axis in range(2)] +
                   [({2*i+axis: -1.}, -upper[i,axis]+.30) for axis in range(2)])
            continue
        j = ids[rel['object']]
        if kind == 'next_to':
            for axis in range(2):
                for sign in (-1, 1):
                    limit({2*i+axis: sign, 2*j+axis: -sign}, half[i,axis]+half[j,axis]+.52)
            continue
        local = rel.get('frame', 'object' if kind in ('in_front_of', 'behind') else 'world') == 'object'
        angle = np.deg2rad(objects[j]['yaw']) if local else 0.
        forward = np.array([-np.sin(angle), -np.cos(angle)])
        right = np.array([np.cos(angle), -np.sin(angle)])
        direction = {'in_front_of': -forward, 'behind': forward, 'left_of': right}[kind]
        limit({2*i: direction[0], 2*i+1: direction[1],
               2*j: -direction[0], 2*j+1: -direction[1]}, -.101)

    matrix = lil_matrix((len(rows), len(costs)))
    for row, (terms, _) in enumerate(rows):
        for column, value in terms.items():
            matrix[row, column] = value
    result = milp(costs, integrality=integral, bounds=Bounds(bounds_lo, bounds_hi),
                  constraints=LinearConstraint(matrix.tocsc(), -np.inf, [bound for _, bound in rows]),
                  options={'time_limit': 12.})
    if result.x is None:
        relations_text = ', '.join(f"{r['subject']} {r['relation']} {r['object']}" for r in relations)
        raise ValueError(f'Layout solver: {result.message} Objects: {", ".join(ids)}. Relations: {relations_text or "none"}.')
    return result.x[:size].reshape(count, 2)

