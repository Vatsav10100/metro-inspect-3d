from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "fast_metrics",
        ["cpp_core/fast_metrics.cpp"],
        cxx_std=17,
        extra_compile_args=["/O2", "/openmp"],
    ),
]

setup(
    name="fast_metrics",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)