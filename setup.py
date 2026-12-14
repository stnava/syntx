"""Ahead-of-time (AOT) triple-backend (CPU / Apple Metal MPS / CUDA) build script for ``syntx._C``."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from setuptools import setup


def _build_extensions():
    if os.environ.get("SYNTX_NO_EXTENSIONS", "0") == "1":
        return [], {}

    try:
        import torch
        from torch.utils.cpp_extension import (
            CUDA_HOME,
            BuildExtension,
            CppExtension,
            CUDAExtension,
        )
    except ImportError:
        return [], {}

    root = Path(__file__).resolve().parent
    csrc = root / "csrc"

    sources = [
        "csrc/bindings.cpp",
        "csrc/cpu/edt_3d.cpp",
        "csrc/cpu/geodesic_3d.cpp",
        "csrc/cpu/tabulate_3d.cpp",
        "csrc/cpu/registration_3d.cpp",
        "csrc/cpu/resample_tensor_3d.cpp",
        "csrc/cpu/jlf_3d.cpp",
    ]

    cxx_flags: list[str] = ["-O3", "-std=c++17", "-Wno-c++20-extensions"]
    extra_link_args: list[str] = []
    use_cuda = False

    if sys.platform == "darwin":
        sources.extend(
            [
                "csrc/mps/edt_3d.mm",
                "csrc/mps/tabulate_3d.mm",
                "csrc/mps/ops_3d.mm",
            ]
        )
        cxx_flags.extend(
            [
                "-DSYNTX_WITH_MPS=1",
                "-Wno-deprecated-declarations",
                "-Wno-unguarded-availability-new",
                "-fno-objc-arc",
            ]
        )
        extra_link_args.extend(["-framework", "Metal", "-framework", "Foundation"])
    elif sys.platform != "win32":
        cxx_flags.append("-Wno-unused-function")

    nvcc_ok = (
        sys.platform != "darwin"
        and CUDA_HOME is not None
        and shutil.which("nvcc") is not None
        and os.environ.get("SYNTX_NO_CUDA", "0") != "1"
    )
    if nvcc_ok:
        use_cuda = True
        sources.extend(
            [
                "csrc/cuda/edt_3d.cu",
                "csrc/cuda/tabulate_3d.cu",
                "csrc/cuda/ops_3d.cu",
            ]
        )
        cxx_flags.append("-DSYNTX_WITH_CUDA=1")

    BaseBuildExt = BuildExtension.with_options(use_ninja=bool(shutil.which("ninja")))

    class SyntxBuildExtension(BaseBuildExt):  # type: ignore[misc, valid-type]
        def build_extensions(self) -> None:
            if hasattr(self.compiler, "src_extensions") and ".mm" not in self.compiler.src_extensions:
                self.compiler.src_extensions.append(".mm")
            if hasattr(self.compiler, "language_map"):
                self.compiler.language_map[".mm"] = "objc++"
            super().build_extensions()

    include_dirs = [str(csrc)]
    if use_cuda:
        ext = CUDAExtension(
            name="syntx._C",
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": ["-O3", "-std=c++17", "-DSYNTX_WITH_CUDA=1", "--expt-relaxed-constexpr"],
            },
            extra_link_args=extra_link_args,
        )
    else:
        ext = CppExtension(
            name="syntx._C",
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args=cxx_flags,
            extra_link_args=extra_link_args,
        )

    return [ext], {"build_ext": SyntxBuildExtension}


def _parse_build_args() -> bool:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--smoke", action="store_true", help="Run full build_ext --inplace smoke verification.")
    known, remaining = parser.parse_known_args(sys.argv[1:])
    if known.smoke:
        sys.argv = [sys.argv[0]] + (remaining if remaining else ["build_ext", "--inplace"])
    return bool(known.smoke)


_is_smoke = _parse_build_args()
ext_modules, cmdclass = _build_extensions()

setup(
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
