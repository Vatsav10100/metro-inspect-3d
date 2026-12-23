import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import time
import yaml
import numpy as np
import open3d as o3d
import plotly.graph_objects as go
import streamlit as st
from src.geometry.processor import PointCloudInspector
from tests.test_inspector import generate_synthetic_plate

st.set_page_config(page_title="MetroInspect-3D", layout="wide")
st.title("MetroInspect-3D: Industrial Point-Cloud Metrology & Defect Inspection")

with open("configs/pipeline_config.yaml", "r", encoding="utf-8") as f:
    base_cfg = yaml.safe_load(f)

st.sidebar.header("Inspection Parameters")
tolerance_mm = st.sidebar.slider("Defect Tolerance (mm)", 0.5, 5.0, 1.5, 0.1)
inject_dent = st.sidebar.checkbox("Simulate 3.0 mm Physical Dent", value=True)
include_table = st.sidebar.checkbox("Include Background Workbench Plane", value=True)

cfg = copy.deepcopy(base_cfg)
cfg["inspection"]["tolerance_mm"] = tolerance_mm
inspector = PointCloudInspector(cfg)

ref_pcd = generate_synthetic_plate(with_dent=False, with_table_plane=False)
scan_pcd = generate_synthetic_plate(with_dent=inject_dent, with_table_plane=include_table)

rot = scan_pcd.get_rotation_matrix_from_xyz((0.03, -0.02, 0.05))
scan_pcd.rotate(rot, center=(0, 0, 0))
scan_pcd.translate((0.004, -0.003, 0.002))

t0 = time.perf_counter()
result = inspector.inspect(scan_pcd, ref_pcd)
elapsed_ms = (time.perf_counter() - t0) * 1000.0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("QC Status", "PASS" if result.passed else "FAIL")
col2.metric("Max Deviation", f"{result.max_deviation_mm:.2f} mm")
col3.metric("Mean Deviation", f"{result.mean_deviation_mm:.2f} mm")
col4.metric("Defect Clusters", result.defect_cluster_count)
col5.metric("Pipeline Latency", f"{elapsed_ms:.1f} ms")

pts = np.asarray(result.colored_cloud.points) * 1000.0
cols = (np.asarray(result.colored_cloud.colors) * 255).astype(int)
rgb_strings = [f"rgb({r},{g},{b})" for r, g, b in cols]

fig = go.Figure(
    data=[
        go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers",
            marker=dict(size=3, color=rgb_strings),
        )
    ]
)
fig.update_layout(
    scene=dict(
        xaxis_title="X (mm)",
        yaxis_title="Y (mm)",
        zaxis_title="Z (mm)",
        aspectmode="data",
    ),
    height=650,
    margin=dict(l=0, r=0, b=0, t=30),
    title="Aligned 3D Scan Deviation Heatmap (Green = Within Tolerance, Red = Defect)",
)
st.plotly_chart(fig, use_container_width=True)