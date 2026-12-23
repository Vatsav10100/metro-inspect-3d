import yaml
import numpy as np
import open3d as o3d
from src.geometry.processor import PointCloudInspector


def generate_synthetic_plate(
    with_dent: bool = False,
    with_table_plane: bool = False,
    seed: int = 42,
) -> o3d.geometry.PointCloud:
    rng = np.random.default_rng(seed)

    xs = np.linspace(-0.05, 0.05, 100)
    ys = np.linspace(-0.05, 0.05, 100)
    xx, yy = np.meshgrid(xs, ys)
    zz = 0.01* np.sin(xx * 40.0) + 0.005 * (yy/0.05) ** 2

    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    if with_dent:
        dist_from_dent_center = np.linalg.norm(points[:, :2] - np.array([0.015, 0.015]), axis=1)
        dent_mask = dist_from_dent_center < 0.012
        points[dent_mask, 2] -= 0.003
        points += rng.normal(0.0, 0.00015, size=points.shape)

    if with_table_plane:
        tx = np.linspace(-0.12, 0.12, 120)
        ty = np.linspace(-0.12, 0.12, 120)
        txx, tyy = np.meshgrid(tx, ty)
        tzz = np.full_like(txx, -0.02)
        table_pts = np.column_stack([txx.ravel(), tyy.ravel(), tzz.ravel()])
        points = np.vstack([points, table_pts])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


def load_config():
    with open("configs/pipeline_config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_healthy_part_passes_inspection():
    cfg = load_config()
    inspector = PointCloudInspector(cfg)

    ref_pcd = generate_synthetic_plate(with_dent=False, with_table_plane=False)
    clean_scan = generate_synthetic_plate(with_dent=False, with_table_plane=False)

    result = inspector.inspect(clean_scan, ref_pcd)

    assert result.passed is True
    assert result.defect_cluster_count == 0
    assert result.max_deviation_mm < cfg["inspection"]["tolerance_mm"]


def test_dented_part_with_background_plane_fails_inspection():
    cfg = load_config()
    inspector = PointCloudInspector(cfg)

    ref_pcd = generate_synthetic_plate(with_dent=False, with_table_plane=False)
    defective_scan = generate_synthetic_plate(with_dent=True, with_table_plane=True)

    rot = defective_scan.get_rotation_matrix_from_xyz((0.03, -0.02, 0.05))
    defective_scan.rotate(rot, center=(0, 0, 0))
    defective_scan.translate((0.004, -0.003, 0.002))

    result = inspector.inspect(defective_scan, ref_pcd)

    assert result.passed is False
    assert result.defect_cluster_count == 1
    assert 2.5 <= result.max_deviation_mm <= 3.5