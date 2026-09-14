import numpy as np

from config.response import ResponseConfig
from optics.qe import qe_correction


def _gaussian_weights(
    wavelengths_nm: np.ndarray,
    center_nm: float,
    sigma_nm: float,
) -> np.ndarray:
    weights = np.exp(-0.5 * ((wavelengths_nm - center_nm) / sigma_nm) ** 2)
    area = np.trapezoid(weights, wavelengths_nm)
    if area <= 0:
        raise ValueError(
            f"Degenerate Gaussian bandpass at center={center_nm}, sigma={sigma_nm}"
        )
    return weights / area


def illumination_profile(
    wavelengths_nm: np.ndarray,
    cfg: ResponseConfig,
) -> np.ndarray:
    profile = np.zeros_like(wavelengths_nm, dtype=np.float64)
    for center_nm, amp in zip(cfg.illumination_centers_nm, cfg.illumination_weights):
        profile += float(amp) * np.exp(
            -0.5 * ((wavelengths_nm - float(center_nm)) / cfg.illumination_sigma_nm) ** 2
        )
    max_val = float(np.max(profile))
    if max_val <= 0:
        raise ValueError("Illumination profile is degenerate")
    return profile / max_val


def qe_profile(wavelengths_nm: np.ndarray, cfg: ResponseConfig) -> np.ndarray:
    if not cfg.use_qe:
        return np.ones_like(wavelengths_nm, dtype=np.float64)
    return np.asarray([qe_correction(float(lam)) for lam in wavelengths_nm], dtype=np.float64)


def integrate_response_bands(
    reflectance_spectrum: np.ndarray,
    wavelengths_nm: np.ndarray,
    cfg: ResponseConfig,
) -> np.ndarray:
    """Compute 3 response-weighted band signals from spectral reflectance."""
    if reflectance_spectrum.ndim != 1:
        raise ValueError(
            f"Expected reflectance_spectrum shape (C,), got {reflectance_spectrum.shape}"
        )
    if wavelengths_nm.ndim != 1:
        raise ValueError(f"Expected wavelengths shape (C,), got {wavelengths_nm.shape}")
    if reflectance_spectrum.shape[0] != wavelengths_nm.shape[0]:
        raise ValueError(
            "reflectance_spectrum and wavelengths must have the same length"
        )
    if np.any(np.diff(wavelengths_nm) <= 0):
        raise ValueError("Wavelengths must be strictly increasing for integration")

    cfg.validate()

    spectrum = np.asarray(reflectance_spectrum, dtype=np.float64)
    spectrum = np.nan_to_num(spectrum, nan=0.0, posinf=0.0, neginf=0.0)
    spectrum = np.clip(spectrum, 0.0, None)

    illum = illumination_profile(wavelengths_nm, cfg)
    qe = qe_profile(wavelengths_nm, cfg)
    system = spectrum * illum * qe

    bands = []
    for idx, center_nm in enumerate(cfg.band_centers_nm):
        bandpass = _gaussian_weights(
            wavelengths_nm=wavelengths_nm,
            center_nm=float(center_nm),
            sigma_nm=cfg.band_sigma_nm,
        )
        band_signal = float(np.trapezoid(system * bandpass, wavelengths_nm))
        band_signal *= float(cfg.exposure_scale) * float(cfg.global_gain)
        band_signal *= float(cfg.band_gains[idx])
        bands.append(band_signal)

    out = np.asarray(bands, dtype=np.float64)
    if np.any(~np.isfinite(out)):
        raise RuntimeError("Non-finite values in response-weighted bands")
    return out