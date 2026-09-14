from pathlib import Path

import numpy as np

_QE_CSV = Path(__file__).parent / "qe.csv"


def qe_correction(lam: float) -> float:
    """Return the quantum efficiency (0–1) for the given wavelength.

    Linearly interpolates over the QE data in qe.csv.
    """
    qe_data = np.loadtxt(_QE_CSV, delimiter=",", skiprows=1)
    wavelengths = qe_data[:, 0]
    qe_values = qe_data[:, 1] / 100.0  # convert percentage to fraction

    if lam < wavelengths[0] or lam > wavelengths[-1]:
        raise ValueError(f"Wavelength {lam} nm is out of QE data range.")
    qe_interp = np.interp(lam, wavelengths, qe_values)

    if qe_interp <= 0:
        raise ValueError(f"QE value for wavelength {lam} nm is non-positive.")

    return qe_interp
