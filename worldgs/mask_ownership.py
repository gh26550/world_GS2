"""Simultaneous visible ownership; uncertain pixels are not guessed away."""
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label


def prompt_points(original, others, projected=None):
    exclusive = original & ~others
    if not exclusive.any():
        return [], []
    preferred = exclusive if projected is None or not (exclusive & projected).any() else exclusive & projected
    components, count = label(exclusive)
    points, labels = [], []
    for i in range(1, count+1):
        part = components == i
        if (part & preferred).any():
            part &= preferred
        y, x = np.unravel_index(distance_transform_edt(part).argmax(), part.shape)
        points.append([int(x), int(y)])
        labels.append(1)
    near = binary_dilation(original, iterations=max(3, round(max(original.shape)*.008)))
    negative = others & ~original & near
    if negative.any():
        y, x = np.unravel_index(distance_transform_edt(negative).argmax(), negative.shape)
        points.append([int(x), int(y)])
        labels.append(0)
    return points, labels


def joint_ownership(originals, proposals):
    """Change shared pixels only with an unambiguous SAM consensus.

    Preserve exclusive source pixels. Meshes never supply a target mask or
    unseen foreground. Unknown ownership is retained for joint geometry fitting.
    """
    original = np.asarray(originals, bool)
    shared = original.sum(0) > 1
    votes = np.zeros_like(original)
    for i, options in enumerate(proposals):
        valid = [np.asarray(x, bool) for x in options if np.asarray(x).shape == shared.shape]
        if len(valid) >= 2:
            votes[i] = np.mean(valid, axis=0) > .5
    claims = votes & original
    certain = shared & (claims.sum(0) == 1)
    result = original.copy()
    result[:, certain] = claims[:, certain]
    for i in range(len(result)):
        if not result[i].any():
            affected = certain & original[i]
            result[:, affected] = original[:, affected]
    return list(result), dict(shared_before=int(shared.sum()),
                             shared_after=int((result.sum(0) > 1).sum()),
                             unresolved_is_not_depth_order=True,
                             exclusive_source_pixels_preserved=bool(np.all(result[original & (original.sum(0)==1)])))
