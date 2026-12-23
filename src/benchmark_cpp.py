import time
import math
import numpy as np
import fast_metrics

def pure_python_deviation(scan_pts: np.ndarray, ref_pts: np.ndarray, scale: float) -> np.ndarray:
    n = scan_pts.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        dx = scan_pts[i, 0] - ref_pts[i, 0]
        dy = scan_pts[i, 1] - ref_pts[i, 1]
        dz = scan_pts[i, 2] - ref_pts[i, 2]
        out[i] = math.sqrt(dx * dx + dy * dy + dz * dz) * scale
    return out

def numpy_deviation(scan_pts: np.ndarray, ref_pts: np.ndarray, scale: float) -> np.ndarray:
    return np.linalg.norm(scan_pts - ref_pts, axis=1) * scale

def benchmark():
    sizes = [100_000, 500_000, 2_000_000]
    scale = 1000.0
    rng = np.random.default_rng(42)

    print(f"{'Points':>10} | {'Python (ms)':>12} | {'NumPy (ms)':>11} | {'C++ OpenMP (ms)':>16} | {'Speedup vs Py':>14}")
    print("-" * 74)

    for n in sizes:
        scan = rng.random((n, 3), dtype=np.float64)
        ref = rng.random((n, 3), dtype=np.float64)

        # 1. Pure Python
        t0 = time.perf_counter()
        res_py = pure_python_deviation(scan, ref, scale)
        t_py = (time.perf_counter() - t0) * 1000.0

        # 2. Vectorized NumPy
        t0 = time.perf_counter()
        res_np = numpy_deviation(scan, ref, scale)
        t_np = (time.perf_counter() - t0) * 1000.0

        # 3. C++ pybind11 + OpenMP
        t0 = time.perf_counter()
        res_cpp = fast_metrics.compute_deviation_mm(scan, ref, scale)
        t_cpp = (time.perf_counter() - t0) * 1000.0

        assert np.allclose(res_np, res_cpp, atol=1e-9), "C++ output mismatch!"
        speedup = t_py / t_cpp
        print(f"{n:>10,} | {t_py:>12.2f} | {t_np:>11.2f} | {t_cpp:>16.2f} | {speedup:>13.1f}x")

if __name__ == "__main__":
    benchmark()