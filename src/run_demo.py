import yaml
import open3d as o3d
from src.geometry.processor import PointCloudInspector
from tests.test_inspector import generate_synthetic_plate

def main():
    with open("configs/pipeline_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    inspector = PointCloudInspector(cfg)

    print("Generating synthetic CAD reference & noisy dented scan...")
    ref_pcd = generate_synthetic_plate(with_dent=False, with_table_plane=False)
    scan_pcd = generate_synthetic_plate(with_dent=True, with_table_plane=True)

    # Apply misalignment to simulate real scanner placement
    rot = scan_pcd.get_rotation_matrix_from_xyz((0.03, -0.02, 0.05))
    scan_pcd.rotate(rot, center=(0, 0, 0))
    scan_pcd.translate((0.004, -0.003, 0.002))

    result = inspector.inspect(scan_pcd, ref_pcd)

    print("\n--- MetroInspect-3D Inspection Report ---")
    print(f"Status          : {'PASS' if result.passed else 'FAIL (Defect Detected)'}")
    print(f"Max Deviation   : {result.max_deviation_mm:.3f} mm")
    print(f"Mean Deviation  : {result.mean_deviation_mm:.3f} mm")
    print(f"Defect Points   : {result.defect_point_count}")
    print(f"Defect Clusters : {result.defect_cluster_count}")

    # Save inspected point cloud for portfolio / viewer
    output_path = "data/sample_scans/inspected_part.ply"
    o3d.io.write_point_cloud(output_path, result.colored_cloud)
    print(f"\nSaved color-mapped 3D scan to: {output_path}")
    print("Opening interactive 3D viewer (close window to exit)...")

    o3d.visualization.draw_geometries(
        [result.colored_cloud],
        window_name="MetroInspect-3D | Defect Heatmap (Green=OK, Red=Defect)",
        width=1024,
        height=768,
    )

if __name__ == "__main__":
    main()