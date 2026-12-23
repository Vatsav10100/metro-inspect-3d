from dataclasses import dataclass
from typing import Tuple, Dict, Any
import numpy as np
import open3d as o3d
import fast_metrics

try:
    import fast_metrics
    HAS_CPP_CORE = True
except ImportError:
    HAS_CPP_CORE = False

@dataclass
class InspectionResult:
    passed: bool
    max_deviation_mm: float
    mean_deviation_mm: float
    defect_point_count: int
    defect_cluster_count: int
    colored_cloud: o3d.geometry.PointCloud


class PointCloudInspector:
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config

    def preprocess(
        self, pcd: o3d.geometry.PointCloud, is_reference: bool = False
    ) -> o3d.geometry.PointCloud:
        prep = self.cfg["preprocessing"]
        pcd_clean = pcd.voxel_down_sample(voxel_size=float(prep["voxel_size"]))
        pcd_clean, _ = pcd_clean.remove_statistical_outlier(
            nb_neighbors=int(prep["sor_nb_neighbors"]),
            std_ratio=float(prep["sor_std_ratio"]),
        )
        # Only remove background workbench plane on raw scans, never on the CAD reference
        if not is_reference and prep["remove_background_plane"] and len(pcd_clean.points) > 100:
            _, inliers = pcd_clean.segment_plane(
                distance_threshold=float(prep["ransac_distance_threshold"]),
                ransac_n=3,
                num_iterations=1000,
            )
            # Only strip the plane if a substantial object remains above/beside it
            if len(inliers) < len(pcd_clean.points) * 0.85:
                pcd_clean = pcd_clean.select_by_index(inliers, invert=True)

        pcd_clean.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
        )
        return pcd_clean

    def align_to_reference(
        self, source: o3d.geometry.PointCloud, target: o3d.geometry.PointCloud
    ) -> Tuple[o3d.geometry.PointCloud, float]:
        align_cfg = self.cfg["alignment"]
        reg = o3d.pipelines.registration.registration_icp(
            source,
            target,
            align_cfg["icp_max_correspondence_distance"],
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=align_cfg["icp_max_iterations"]
            ),
        )
        aligned = source.transform(reg.transformation)
        return aligned, float(reg.inlier_rmse)

    def inspect(
        self, scan_pcd: o3d.geometry.PointCloud, ref_pcd: o3d.geometry.PointCloud
    ) -> InspectionResult:
        insp_cfg = self.cfg["inspection"]
        scale = self.cfg["pipeline"]["unit_scale_mm"]

        clean_scan = self.preprocess(scan_pcd, is_reference=False)
        clean_ref = self.preprocess(ref_pcd, is_reference=True)
        aligned_scan, _ = self.align_to_reference(clean_scan, clean_ref)

        if HAS_CPP_CORE:
            # Find nearest reference neighbor indices via Open3D KDTree, then run C++ OpenMP L2 kernel
            ref_tree = o3d.geometry.KDTreeFlann(clean_ref)
            scan_pts = np.asarray(aligned_scan.points)
            ref_pts = np.asarray(clean_ref.points)
            matched_ref_pts = np.empty_like(scan_pts)
            for idx, pt in enumerate(scan_pts):
                _, nn_idx, _ = ref_tree.search_knn_vector_3d(pt, 1)
                matched_ref_pts[idx] = ref_pts[nn_idx[0]]
            dists_mm = fast_metrics.compute_deviation_mm(scan_pts, matched_ref_pts, scale)
        else:
            dists_mm = np.asarray(aligned_scan.compute_point_cloud_distance(clean_ref)) * scale
        defect_mask = dists_mm > insp_cfg["tolerance_mm"]

        colors = np.zeros((len(dists_mm), 3))
        norm_dev = np.clip(dists_mm / (insp_cfg["tolerance_mm"] * 1.5), 0.0, 1.0)
        colors[:, 0] = norm_dev
        colors[:, 1] = 1.0 - norm_dev
        aligned_scan.colors = o3d.utility.Vector3dVector(colors)

        defect_indices = np.where(defect_mask)[0]
        cluster_count = 0
        if len(defect_indices) >= insp_cfg["min_defect_cluster_points"]:
            defect_pcd = aligned_scan.select_by_index(defect_indices)
            labels = np.array(
                defect_pcd.cluster_dbscan(
                    eps=insp_cfg["dbscan_eps"],
                    min_points=insp_cfg["min_defect_cluster_points"],
                )
            )
            cluster_count = int(labels.max() + 1) if labels.size > 0 and labels.max() >= 0 else 0

        return InspectionResult(
            passed=(cluster_count == 0),
            max_deviation_mm=float(np.max(dists_mm)) if dists_mm.size else 0.0,
            mean_deviation_mm=float(np.mean(dists_mm)) if dists_mm.size else 0.0,
            defect_point_count=int(np.sum(defect_mask)),
            defect_cluster_count=cluster_count,
            colored_cloud=aligned_scan,
        )