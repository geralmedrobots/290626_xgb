from dataclasses import dataclass, field

import numpy as np
from scipy.stats import qmc


@dataclass
class SamplingConfig:
    """LHS parameter ranges for the simulation variables.

    Each range is (min, max). The variables are:
      StO2, cHb, ublood, mel, pblood, w1, w2, w3, w4, w5
    """

    sto2: tuple[float, float] = (0.4, 1.0)
    chb: tuple[float, float] = (70.0, 200.0)
    ublood: tuple[float, float] = (0.0, 0.5)
    mel: tuple[float, float] = (0.0, 0.4)
    pblood: tuple[float, float] = (0.0, 0.1)
    w1: tuple[float, float] = (0.0, 1.0)
    w2: tuple[float, float] = (0.0, 1.0)
    w3: tuple[float, float] = (0.0, 1.0)
    w4: tuple[float, float] = (0.0, 1.0)
    w5: tuple[float, float] = (0.0, 1.0)

    # If True, only StO2 varies; all other variables are fixed values below.
    vary_only_sto2: bool = False

    # Fixed values used when vary_only_sto2=True.
    chb_fixed: float = 135.0
    ublood_fixed: float = 0.25
    mel_fixed: float = 0.2
    pblood_fixed: float = 0.05
    w1_fixed: float = 0.5
    w2_fixed: float = 0.5
    w3_fixed: float = 0.5
    w4_fixed: float = 0.5
    w5_fixed: float = 0.5

    @property
    def bounds(self) -> np.ndarray:
        """Return shape (10, 2) array of [min, max] for each variable."""
        if self.vary_only_sto2:
            return np.array(
                [
                    self.sto2,
                    (self.chb_fixed, self.chb_fixed),
                    (self.ublood_fixed, self.ublood_fixed),
                    (self.mel_fixed, self.mel_fixed),
                    (self.pblood_fixed, self.pblood_fixed),
                    (self.w1_fixed, self.w1_fixed),
                    (self.w2_fixed, self.w2_fixed),
                    (self.w3_fixed, self.w3_fixed),
                    (self.w4_fixed, self.w4_fixed),
                    (self.w5_fixed, self.w5_fixed),
                ]
            )

        return np.array(
            [
                self.sto2,
                self.chb,
                self.ublood,
                self.mel,
                self.pblood,
                self.w1,
                self.w2,
                self.w3,
                self.w4,
                self.w5,
            ]
        )

    def sample(self, n_samples: int) -> np.ndarray:
        """Generate *n_samples* parameter combinations via Latin Hypercube Sampling.

        Returns shape (n_samples, 10).
        """
        bounds = self.bounds
        sampler = qmc.LatinHypercube(d=bounds.shape[0])
        diff = bounds[:, 1] - bounds[:, 0]
        return sampler.random(n=n_samples) * diff + bounds[:, 0]


@dataclass
class PhantomSamplingConfig:
    """LHS parameter ranges for homogeneous phantom optical properties."""

    mus: tuple[float, float] = (1.0, 3.0)
    mua: tuple[float, float] = (0.0, 1.0)

    @property
    def bounds(self) -> np.ndarray:
        return np.array([
            self.mus,
            self.mua,
        ])

    def sample(self, n_samples: int) -> np.ndarray:
        """Generate *n_samples* phantom optical property pairs via LHS."""
        bounds = self.bounds
        sampler = qmc.LatinHypercube(d=bounds.shape[0])
        diff = bounds[:, 1] - bounds[:, 0]
        return sampler.random(n=n_samples) * diff + bounds[:, 0]
