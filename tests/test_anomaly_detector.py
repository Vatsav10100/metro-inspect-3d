from pathlib import Path
import numpy as np
import open3d as o3d
from sklearn.metrics import roc_auc_score
from src.detection.fpfh_patchcore import FPFHAnomalyDetector
from src.ingestion.mvtec_loader import load_mvtec_xyz_tiff

def _make_part_scan(has_surface_scratch: bool = False, seed: int = 0) -> o3d.geometry.PointCloud:
    rng = np.random.default_rng(seed)
    xs = np.linspace(-0.05, 0.05, 80)
    ys = np.linspace(-0.05, 0.05, 80)
    xx, yy = np.meshgrid(xs, ys)
    zz = 0.01 * np.sin(xx * 40.0) + rng.normal(0.0, 0.0001, size=xx.shape)
    pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    if has_surface_scratch:
        # Inject localized high-frequency surface pitting/scratch near center
        mask = (np.abs(pts[:, 0]) < 0.012) & (np.abs(pts[:, 1]) < 0.012)
        pts[mask, 2] += rng.normal(0.0, 0.0018, size=int(np.sum(mask)))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd

def test_fpfh_detector_achieves_high_auroc():
    detector = FPFHAnomalyDetector(voxel_size=0.003, k_neighbors=3)
    train_good = [_make_part_scan(has_surface_scratch=False, seed=i) for i in range(4)]
    detector.fit(train_good, subsample_ratio=0.5)

    y_true = []
    y_scores = []

    for i in range(10, 14):
        score, _, _ = detector.score_scan(_make_part_scan(has_surface_scratch=False, seed=i))
        y_true.append(0)
        y_scores.append(score)

    for i in range(20, 24):
        score, _, _ = detector.score_scan(_make_part_scan(has_surface_scratch=True, seed=i))
        y_true.append(1)
        y_scores.append(score)

    auroc = roc_auc_score(y_true, y_scores)
    assert auroc >= 0.95

def test_mvtec_loader_roundtrip(tmp_path: Path):
    import tifffile

    dummy_xyz = np.zeros((10, 10, 3), dtype=np.float32)
    dummy_xyz[2:8, 2:8] = [0.01, 0.02, 0.50]
    tiff_file = tmp_path / "sample.tiff"
    tifffile.imwrite(str(tiff_file), dummy_xyz, photometric="minisblack")

    pcd = load_mvtec_xyz_tiff(tiff_file)
    assert len(pcd.points) == 36