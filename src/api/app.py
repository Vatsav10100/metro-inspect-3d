import tempfile
import time
from pathlib import Path
import yaml
import open3d as o3d
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from src.geometry.processor import PointCloudInspector
from tests.test_inspector import generate_synthetic_plate

app = FastAPI(
    title="MetroInspect-3D API",
    description="Hybrid C++/Python 3D Point-Cloud Metrology & Defect Inspection Service",
    version="1.0.0",
)

with open("configs/pipeline_config.yaml", "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

INSPECTOR = PointCloudInspector(CONFIG)

class InspectionResponse(BaseModel):
    passed: bool
    max_deviation_mm: float
    mean_deviation_mm: float
    defect_point_count: int
    defect_cluster_count: int
    latency_ms: float

@app.get("/health")
def health_check():
    return {"status": "ok", "pipeline": CONFIG["pipeline"]["name"]}

@app.post("/inspect", response_model=InspectionResponse)
async def inspect_point_cloud(
    scan_file: UploadFile = File(...),
    reference_file: UploadFile = File(...),
):
    suffix_scan = Path(scan_file.filename or "scan.ply").suffix.lower()
    suffix_ref = Path(reference_file.filename or "ref.ply").suffix.lower()
    if suffix_scan not in {".ply", ".pcd"} or suffix_ref not in {".ply", ".pcd"}:
        raise HTTPException(status_code=400, detail="Only .ply and .pcd files are supported.")

    with tempfile.TemporaryDirectory() as tmpdir:
        scan_path = Path(tmpdir) / f"scan{suffix_scan}"
        ref_path = Path(tmpdir) / f"ref{suffix_ref}"
        scan_path.write_bytes(await scan_file.read())
        ref_path.write_bytes(await reference_file.read())

        scan_pcd = o3d.io.read_point_cloud(str(scan_path))
        ref_pcd = o3d.io.read_point_cloud(str(ref_path))

        t0 = time.perf_counter()
        result = INSPECTOR.inspect(scan_pcd, ref_pcd)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return InspectionResponse(
            passed=result.passed,
            max_deviation_mm=round(result.max_deviation_mm, 4),
            mean_deviation_mm=round(result.mean_deviation_mm, 4),
            defect_point_count=result.defect_point_count,
            defect_cluster_count=result.defect_cluster_count,
            latency_ms=round(latency_ms, 2),
        )

@app.get("/demo-inspect", response_model=InspectionResponse)
def run_synthetic_demo(inject_dent: bool = True):
    ref_pcd = generate_synthetic_plate(with_dent=False, with_table_plane=False)
    scan_pcd = generate_synthetic_plate(with_dent=inject_dent, with_table_plane=True)

    t0 = time.perf_counter()
    result = INSPECTOR.inspect(scan_pcd, ref_pcd)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return InspectionResponse(
        passed=result.passed,
        max_deviation_mm=round(result.max_deviation_mm, 4),
        mean_deviation_mm=round(result.mean_deviation_mm, 4),
        defect_point_count=result.defect_point_count,
        defect_cluster_count=result.defect_cluster_count,
        latency_ms=round(latency_ms, 2),
    )