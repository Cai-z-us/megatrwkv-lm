# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class BuildWheel(bdist_wheel):
    """Set MEGATRON_CORE_SKIP_BRIDGE=1 when a separate wheel provides megatron.bridge."""

    def finalize_options(self) -> None:
        """Isolate build_lib so setuptools cannot copy Bridge from a previous build."""
        if os.getenv("MEGATRON_CORE_SKIP_BRIDGE") == "1":
            self.distribution.exclude_package("megatron.bridge")
            build = self.distribution.get_command_obj("build")
            build.build_base = os.path.join(build.build_base, "no-bridge")
        super().finalize_options()


setup(
    cmdclass={"bdist_wheel": BuildWheel},
    ext_modules=[
        Pybind11Extension(
            "megatron.core.datasets.helpers_cpp",
            sources=["megatron/core/datasets/helpers.cpp"],
            language="c++",
            extra_compile_args=["-O3", "-Wall", "-std=c++17"],
            optional=True,
        )
    ],
)
