import numpy as np

EPS = 1e-12
SIMULATION_WAVELENGTHS = np.concatenate(
    [
        np.arange(640.0, 682.0, 2.0, dtype=np.float64),
        np.arange(710.0, 752.0, 2.0, dtype=np.float64),
        np.arange(830.0, 872.0, 2.0, dtype=np.float64),
    ]
)
GAUSSIAN_BAND_CENTERS = np.array([660.0, 730.0, 850.0], dtype=np.float64)
GAUSSIAN_BAND_SIGMA_NM = 10.0


def reduce_simulation_spectrum_to_bands(
    spectrum: np.ndarray,
) -> np.ndarray:
    """Reduce a 63-sample simulated spectrum to 3 Gaussian-weighted bands."""
    if spectrum.ndim != 1:
        raise ValueError(f"Expected spectrum shape (C,), got {spectrum.shape}")
    if spectrum.shape[0] != SIMULATION_WAVELENGTHS.shape[0]:
        raise ValueError(
            "Expected 63 simulation samples for band reduction, got "
            f"{spectrum.shape[0]}"
        )

    s = spectrum.astype(np.float64)
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    s = np.clip(s, 0.0, None)

    reduced = []
    for center_nm in GAUSSIAN_BAND_CENTERS:
        weights = np.exp(
            -0.5
            * ((SIMULATION_WAVELENGTHS - center_nm) / GAUSSIAN_BAND_SIGMA_NM) ** 2
        )
        weights_sum = float(np.sum(weights))
        if weights_sum <= 0:
            raise ValueError(f"Invalid Gaussian weights for center {center_nm}")
        weights = weights / weights_sum
        reduced.append(float(np.dot(s, weights)))

    return np.asarray(reduced, dtype=np.float64)


def preprocess_spectrum_for_features(spectrum: np.ndarray) -> np.ndarray:
    """Apply L1 normalization, then -log, then L2 normalization."""
    if spectrum.ndim != 1:
        raise ValueError(f"Expected spectrum shape (C,), got {spectrum.shape}")
    if spectrum.shape[0] == 0:
        raise ValueError("Spectrum must contain at least one channel")

    s = spectrum.astype(np.float64)
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    s = np.clip(s, 0.0, None)

    l1 = s.sum()
    if l1 <= 0:
        raise ValueError("Spectrum L1 norm must be positive for preprocessing")
    s_l1 = s / (l1 + EPS)

    s_log = -np.log(s_l1 + EPS)

    l2 = np.linalg.norm(s_log)
    if l2 <= 0:
        raise ValueError("Spectrum L2 norm is zero after -log transform")
    s_l2 = s_log / (l2 + EPS)

    return s_l2


def extract_features(spectrum: np.ndarray) -> np.ndarray:
    """
    spectrum: numpy array with shape (C,) representing C wavelengths.

    Returns only the three calibrated reflectance values after
    L1 -> -log -> L2 preprocessing.

    Returns: feature vector shape (3,)
    """
    if spectrum.shape[0] == 3:
        reduced = spectrum
    elif spectrum.shape[0] == SIMULATION_WAVELENGTHS.shape[0]:
        reduced = reduce_simulation_spectrum_to_bands(spectrum)
    else:
        raise ValueError(
            "Expected either 3 real wavelengths or 63 simulation samples, got "
            f"{spectrum.shape[0]}"
        )

    s = preprocess_spectrum_for_features(reduced)
    if s.shape[0] != 3:
        raise ValueError(f"Expected exactly 3 wavelengths/features, got {s.shape[0]}")

    feats_arr = s.astype(np.float32)
    feats_arr = np.nan_to_num(feats_arr, nan=0.0, posinf=1e6, neginf=-1e6)
    feats_arr = np.clip(feats_arr, -1e6, 1e6)
    return feats_arr
