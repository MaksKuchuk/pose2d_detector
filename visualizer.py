import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
import open3d as o3d
from typing import List, Tuple
import config

def plot_3d_skeleton_matplotlib(pose_3d: np.ndarray, pose_gt: np.ndarray = None, title: str = "3D Skeleton Reconstruction"):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    for edge in config.SKELETON_EDGES:
        p1, p2 = pose_3d[edge[0]], pose_3d[edge[1]]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], c='b', lw=2, label="Pred" if edge == config.SKELETON_EDGES[0] else "")
    ax.scatter(pose_3d[:, 0], pose_3d[:, 1], pose_3d[:, 2], c='r', s=30)
    
    if pose_gt is not None:
        for edge in config.SKELETON_EDGES:
            p1, p2 = pose_gt[edge[0]], pose_gt[edge[1]]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], c='g', lw=1.5, ls='--', label="True" if edge == config.SKELETON_EDGES[0] else "")
            
    max_range = np.array([pose_3d[:, 0].max()-pose_3d[:, 0].min(), 
                          pose_3d[:, 1].max()-pose_3d[:, 1].min(), 
                          pose_3d[:, 2].max()-pose_3d[:, 2].min()]).max() / 2.0
    mid_x = (pose_3d[:, 0].max()+pose_3d[:, 0].min()) * 0.5
    mid_y = (pose_3d[:, 1].max()+pose_3d[:, 1].min()) * 0.5
    mid_z = (pose_3d[:, 2].max()+pose_3d[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
    ax.set_title(title)
    ax.legend()
    plt.show()

def render_open3d_sequence(poses_sequence: np.ndarray, fps: int = 30):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Multi-view MoCap Open3D Visualizer", width=1024, height=768)
    
    points = o3d.geometry.PointCloud()
    points.points = o3d.utility.Vector3dVector(poses_sequence[0])
    points.paint_uniform_color([1.0, 0.0, 0.0])
    
    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(poses_sequence[0])
    lines.lines = o3d.utility.Vector2iVector(config.SKELETON_EDGES)
    lines.paint_uniform_color([0.0, 0.5, 1.0])
    
    vis.add_geometry(points)
    vis.add_geometry(lines)
    
    for t in range(poses_sequence.shape[0]):
        current_pose = poses_sequence[t]
        points.points = o3d.utility.Vector3dVector(current_pose)
        lines.points = o3d.utility.Vector3dVector(current_pose)
        
        vis.update_geometry(points)
        vis.update_geometry(lines)
        vis.poll_events()
        vis.update_renderer()
        
    vis.destroy_window()