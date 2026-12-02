"""Build configuration for optional native C++17 accelerator ``aicl._native``."""

from __future__ import annotations

import sys
from setuptools import Extension, setup

extra_compile_args = ["/O2", "/std:c++17"] if sys.platform == "win32" else ["-O3", "-std=c++17"]

ext_modules = [
    Extension(
        "aicl._native",
        sources=["aicl/_native.cpp"],
        language="c++",
        extra_compile_args=extra_compile_args,
        optional=True,
    )
]

setup(ext_modules=ext_modules)
