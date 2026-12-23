from typing import List, Tuple
import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors

class FPFHAnomalyDetector:
    """Unsupervised 3D surface anomaly detector using FPFH descriptors + memory bank."""

    def __init__(self, voxel_size: float = 0.003, k_neighbors: int = 3):
        self.voxel_size = voxel_size
        self.k_neighbors = k_neighbors
        self.nn_index = NearestNeighbors(n_neighbors=k_neighbors, metric="euclidean", n_jobs=-1)
        self.fitted = False

    def extract_fpfh_features(
        self, pcd: o3d.geometry.PointCloud
    ) -> Tuple[o3d.geometry.PointCloud, np.ndarray]:
        pcd_down = pcd.voxel_down_sample(self.voxel_size)
        pcd_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 2.5, max_nn=30)
        )
        fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd_down,
            o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 5.0, max_nn=100),
        )
        # Transpose from (33, N) -> (N, 33) and L2-normalize per point
        features = np.asarray(fpfh.data).T
        norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-8
        return pcd_down, features / norms

    def fit(self, good_scans: List[o3d.geometry.PointCloud], subsample_ratio: float = 0.25) -> None:
        """Build a coreset memory bank from defect-free reference scans."""
        rng = np.random.default_rng(42)
        bank = []
        for pcd in good_scans:
            _, feats = self.extract_fpfh_features(pcd)
            if len(feats) > 0:
                n_keep = max(1, int(len(feats) * subsample_ratio))
                idx = rng.choice(len(feats), size=n_keep, replace=False)
                bank.append(feats[idx])

        memory_bank = np.vstack(bank)
        self.nn_index.fit(memory_bank)
        self.fitted = True

    def score_scan(
        self, test_pcd: o3d.geometry.PointCloud
    ) -> Tuple[float, np.ndarray, o3d.geometry.PointCloud]:
        """Return scan-level anomaly score (99th percentile), point scores, and downsampled cloud."""
        if not self.fitted:
            raise RuntimeError("Call fit() on defect-free scans before scoring.")

        pcd_down, feats = self.extract_fpfh_features(test_pcd)
        dists, _ = self.nn_index.kneighbors(feats)
        point_scores = np.mean(dists, axis=1)
        scan_score = float(np.percentile(point_scores, 99))
        return scan_score, point_scores, pcd_down