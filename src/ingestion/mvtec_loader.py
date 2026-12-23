from pathlib import Path
import numpy as np
import open3d as o3d
import tifffile

def load_mvtec_xyz_tiff(tiff_path: str | Path) -> o3d.geometry.PointCloud:
    """Load an MVTec 3D-AD XYZ .tiff scan into a cleaned Open3D PointCloud."""
    xyz = tifffile.imread(str(tiff_path))  # Shape: (H, W, 3) in meters
    pts = xyz.reshape(-1, 3)

    # Filter out invalid/zero background depth pixels
    valid_mask = np.linalg.norm(pts, axis=1) > 1e-6
    pts = pts[valid_mask]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    return pcd