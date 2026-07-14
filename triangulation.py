import numpy as np
from typing import List, Tuple

def triangulate_point_dlt(projection_matrices: List[np.ndarray], points_2d: np.ndarray, confidences: np.ndarray = None) -> np.ndarray:
    num_views = len(projection_matrices)
    if confidences is None:
        confidences = np.ones(num_views)
        
    A = np.zeros((2 * num_views, 4), dtype=np.float64)
    
    for i in range(num_views):
        P = projection_matrices[i]
        u, v = points_2d[i, 0], points_2d[i, 1]
        weight = confidences[i]
        
        A[2 * i]     = weight * (u * P[2, :] - P[0, :])
        A[2 * i + 1] = weight * (v * P[2, :] - P[1, :])
        
    _, _, Vt = np.linalg.svd(A)
    X_homo = Vt[-1]
    
    return X_homo[:3] / X_homo[3]

def triangulate_multiview_sequence(cameras: List[any], poses_2d: np.ndarray, conf_2d: np.ndarray = None) -> np.ndarray:
    T, N, J, _ = poses_2d.shape
    poses_3d = np.zeros((T, J, 3), dtype=np.float64)
    proj_matrices = [cam.P for cam in cameras]
    
    undist_poses = np.zeros_like(poses_2d)
    for n in range(N):
        for t in range(T):
            undist_poses[t, n] = cameras[n].undistort_points(poses_2d[t, n])
            
    for t in range(T):
        for j in range(J):
            pts = undist_poses[t, :, j, :]
            weights = conf_2d[t, :, j] if conf_2d is not None else None
            
            valid_mask = weights > 0.05 if weights is not None else np.ones(N, dtype=bool)
            if np.sum(valid_mask) < 2:
                continue
                
            valid_P = [proj_matrices[i] for i in range(N) if valid_mask[i]]
            valid_pts = pts[valid_mask]
            valid_w = weights[valid_mask] if weights is not None else None
            
            poses_3d[t, j] = triangulate_point_dlt(valid_P, valid_pts, valid_w)
            
    return poses_3d