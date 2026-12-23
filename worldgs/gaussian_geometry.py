"""Shared production helper; implementation moved unchanged from worldgs/train_mesh.py."""
import numpy as np

def normal_quaternions(normals):
    q = np.column_stack([1+normals[:, 2], -normals[:, 1], normals[:, 0], np.zeros(len(normals))])
    q[normals[:, 2] < -.99999] = [0, 1, 0, 0]
    return q/np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
