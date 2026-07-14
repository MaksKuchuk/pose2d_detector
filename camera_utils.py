import numpy as np
import cv2
from typing import Dict, Tuple, List

class Camera:
    def __init__(self, R: np.ndarray, T: np.ndarray, f: np.ndarray, c: np.ndarray, k: np.ndarray, p: np.ndarray):
        self.R = np.array(R, dtype=np.float64).reshape(3, 3)
        self.T = np.array(T, dtype=np.float64).reshape(3, 1)
        
        self.fx, self.fy = f[0], f[1]
        self.cx, self.cy = c[0], c[1]
        self.K = np.array([
            [self.fx, 0.0,     self.cx],
            [0.0,     self.fy, self.cy],
            [0.0,     0.0,     1.0    ]
        ], dtype=np.float64)
        
        self.dist_coeffs = np.array([k[0], k[1], p[0], p[1], k[2]], dtype=np.float64)
        
        self.RT = np.hstack((self.R, self.T))
        self.P = self.K @ self.RT

    def undistort_points(self, points_2d: np.ndarray) -> np.ndarray:
        if points_2d.shape[0] == 0:
            return points_2d
        pts = points_2d.reshape(-1, 1, 2).astype(np.float64)
        undistorted = cv2.undistortPoints(pts, self.K, self.dist_coeffs, P=self.K)
        return undistorted.reshape(-1, 2)

    def project_3d_to_2d(self, points_3d: np.ndarray) -> np.ndarray:
        rvec, _ = cv2.Rodrigues(self.R)
        proj_2d, _ = cv2.projectPoints(points_3d, rvec, self.T, self.K, self.dist_coeffs)
        return proj_2d.reshape(-1, 2)

def get_projection_matrices(cameras: List[Camera]) -> List[np.ndarray]:
    return [cam.P for cam in cameras]