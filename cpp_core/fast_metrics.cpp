#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <omp.h>

namespace py = pybind11;

py::array_t<double> compute_deviation_mm(
    py::array_t<double, py::array::c_style | py::array::forcecast> scan_pts,
    py::array_t<double, py::array::c_style | py::array::forcecast> ref_pts,
    double scale_to_mm) {

    auto buf_scan = scan_pts.unchecked<2>();
    auto buf_ref = ref_pts.unchecked<2>();
    long long n = static_cast<long long>(buf_scan.shape(0));

    if (buf_scan.shape(1) != 3 || buf_ref.shape(0) != n || buf_ref.shape(1) != 3) {
        throw std::runtime_error("scan_pts and ref_pts must both have shape (N, 3)");
    }

    py::array_t<double> result(n);
    auto buf_out = result.mutable_unchecked<1>();

    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) {
        double dx = buf_scan(i, 0) - buf_ref(i, 0);
        double dy = buf_scan(i, 1) - buf_ref(i, 1);
        double dz = buf_scan(i, 2) - buf_ref(i, 2);
        buf_out(i) = std::sqrt(dx * dx + dy * dy + dz * dz) * scale_to_mm;
    }

    return result;
}

PYBIND11_MODULE(fast_metrics, m) {
    m.doc() = "OpenMP-accelerated C++ 3D metrology distance kernel";
    m.def("compute_deviation_mm", &compute_deviation_mm, "Compute L2 deviation in mm");
}