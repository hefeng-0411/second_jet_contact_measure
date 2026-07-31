"""Build configuration for the Ampere Protocol 1 extension."""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


ROOT = Path(__file__).parent
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0;8.6")

if CUDA_HOME is None:
    extensions = []
else:
    extensions = [
        CUDAExtension(
            name="second_jet_contact_measure.kernels._C",
            sources=[
                "kernels/bindings.cpp",
                "kernels/image_jets_cuda.cu",
                "kernels/ray_lift_cuda.cu",
            ],
            include_dirs=[str(ROOT / "kernels")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "-lineinfo",
                    "-gencode=arch=compute_80,code=sm_80",
                    "-gencode=arch=compute_86,code=sm_86",
                ],
            },
        )
    ]


setup(
    packages=[
        "second_jet_contact_measure",
        "second_jet_contact_measure.anchors",
        "second_jet_contact_measure.basis",
        "second_jet_contact_measure.bridges",
        "second_jet_contact_measure.capacity",
        "second_jet_contact_measure.checkpoint",
        "second_jet_contact_measure.config",
        "second_jet_contact_measure.configs",
        "second_jet_contact_measure.contact",
        "second_jet_contact_measure.contracts",
        "second_jet_contact_measure.data",
        "second_jet_contact_measure.diagnostics",
        "second_jet_contact_measure.distributed",
        "second_jet_contact_measure.ema",
        "second_jet_contact_measure.energy",
        "second_jet_contact_measure.evaluation",
        "second_jet_contact_measure.extraction",
        "second_jet_contact_measure.geometry",
        "second_jet_contact_measure.kernels",
        "second_jet_contact_measure.long_horizon",
        "second_jet_contact_measure.metriplectic",
        "second_jet_contact_measure.orchestration",
        "second_jet_contact_measure.optimization",
        "second_jet_contact_measure.profiling",
        "second_jet_contact_measure.refactor",
        "second_jet_contact_measure.runtime",
        "second_jet_contact_measure.scheduling",
        "second_jet_contact_measure.scripts",
        "second_jet_contact_measure.solver",
        "second_jet_contact_measure.tensor_ring",
        "second_jet_contact_measure.training",
        "second_jet_contact_measure.validation_async",
        "second_jet_contact_measure.tools",
    ],
    package_dir={"second_jet_contact_measure": "."},
    package_data={
        "second_jet_contact_measure": [
            "contracts/protocol1_contract.json",
            "contracts/protocol2_contract.json",
            "contracts/protocol3_contract.json",
            "contracts/protocol4_contract.json",
            "contracts/protocol5_contract.json",
            "contracts/protocol6_contract.json",
            "configs/*.yaml",
            "configs/protocol7/*.yaml",
            "scripts/*.sh",
        ]
    },
    ext_modules=extensions,
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    zip_safe=False,
)
