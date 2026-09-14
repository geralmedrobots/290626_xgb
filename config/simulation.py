from dataclasses import dataclass, field
from typing import Literal
import numpy as np


SimulationMode = Literal["skin", "phantom"]


@dataclass
class SimulationConfig:
    """Parameters for the MCX photon transport simulation."""

    mode: SimulationMode = "skin"

    # Skin wavelengths (nm)
    skin_wavelengths: list[float] = field(
        default_factory=lambda: list(
            np.concatenate(
                [
                    np.arange(640.0, 682.0, 2.0),
                    np.arange(710.0, 752.0, 2.0),
                    np.arange(830.0, 872.0, 2.0),
                ]
            )
        )
    )
    phantom_wavelengths: list[float] = field(
        default_factory=lambda: [660.0, 730.0, 850.0]
    )

    # Skin grid dimensions (voxels)
    skin_x: int = 500
    skin_y: int = 500
    skin_z: int = 500

    # Source
    nphoton: float = 1e6
    srctype: str = "pencil"
    skin_unitinmm: float = 1e-2

    # Timing
    tstart: float = 0
    tend: float = 5e-8
    tstep: float = 5e-8

    # Detector grid
    det_radius: int = 1
    det_count_x: int = 50
    det_count_y: int = 50

    # Skin layer boundaries (ZLayers: [start, end, label_id])
    skin_zlayers: list[list[int]] = field(
        default_factory=lambda: [
            [1, 2, 1],  # corn
            [2, 10, 2],  # epi
            [10, 26, 3],  # pap
            [26, 36, 4],  # ubn
            [36, 500, 5],  # ret
        ]
    )

    # Number of LHS samples to generate
    n_samples: int = 100

    phantom_x_mm: int = 20
    phantom_y_mm: int = 20
    phantom_z_mm: int = 10
    phantom_g: float = 0.9
    phantom_n: float = 1.42

    @property
    def wavelengths(self) -> list[float]:
        if self.mode == "phantom":
            return self.phantom_wavelengths
        return self.skin_wavelengths

    @property
    def x(self) -> int:
        if self.mode == "phantom":
            return self.phantom_x_mm
        return self.skin_x

    @property
    def y(self) -> int:
        if self.mode == "phantom":
            return self.phantom_y_mm
        return self.skin_y

    @property
    def z(self) -> int:
        if self.mode == "phantom":
            return self.phantom_z_mm
        return self.skin_z

    @property
    def unitinmm(self) -> float:
        if self.mode == "phantom":
            return 1.0
        return self.skin_unitinmm

    @property
    def zlayers(self) -> list[list[int]]:
        if self.mode == "phantom":
            return [[1, self.phantom_z_mm + 1, 1]]
        return self.skin_zlayers
