import numpy as np

from config.response import ResponseConfig
from config.simulation import SimulationConfig
from optics.spectral_response import integrate_response_bands


def test_integrate_response_bands_shape_and_finite() -> None:
    sim_cfg = SimulationConfig(mode="skin")
    wavelengths = np.asarray(sim_cfg.wavelengths, dtype=np.float64)
    spectrum = np.full((wavelengths.shape[0],), 0.05, dtype=np.float64)
    cfg = ResponseConfig(mode="skin")

    out = integrate_response_bands(spectrum, wavelengths, cfg)

    assert out.shape == (3,)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0)


def test_integrate_response_bands_requires_strictly_increasing_wavelengths() -> None:
    spectrum = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    wavelengths = np.array([660.0, 650.0, 850.0], dtype=np.float64)
    cfg = ResponseConfig(mode="phantom")

    try:
        integrate_response_bands(spectrum, wavelengths, cfg)
        raise AssertionError("Expected ValueError for non-increasing wavelengths")
    except ValueError as exc:
        assert "strictly increasing" in str(exc)


def test_integrate_response_bands_qe_toggle_changes_output() -> None:
    sim_cfg = SimulationConfig(mode="skin")
    wavelengths = np.asarray(sim_cfg.wavelengths, dtype=np.float64)
    spectrum = np.full((wavelengths.shape[0],), 0.05, dtype=np.float64)

    cfg_qe = ResponseConfig(mode="skin", use_qe=True)
    cfg_no_qe = ResponseConfig(mode="skin", use_qe=False)

    out_qe = integrate_response_bands(spectrum, wavelengths, cfg_qe)
    out_no_qe = integrate_response_bands(spectrum, wavelengths, cfg_no_qe)

    assert not np.allclose(out_qe, out_no_qe)


def test_integrate_response_bands_scales_linearly_with_gain() -> None:
    sim_cfg = SimulationConfig(mode="skin")
    wavelengths = np.asarray(sim_cfg.wavelengths, dtype=np.float64)
    spectrum = np.full((wavelengths.shape[0],), 0.05, dtype=np.float64)

    cfg_base = ResponseConfig(mode="skin", use_qe=False)
    cfg_scaled = ResponseConfig(
        mode="skin",
        use_qe=False,
        exposure_scale=2.0,
        global_gain=1.5,
    )

    out_base = integrate_response_bands(spectrum, wavelengths, cfg_base)
    out_scaled = integrate_response_bands(spectrum, wavelengths, cfg_scaled)

    np.testing.assert_allclose(out_scaled, out_base * 3.0, rtol=1e-6, atol=1e-9)
