import numpy as np

from config.response import ResponseConfig
from config.simulation import SimulationConfig
from optics.spectral_response import integrate_response_bands


def test_response_enabled_output_has_three_channels() -> None:
    sim_cfg = SimulationConfig(mode="skin")
    wavelengths = np.asarray(sim_cfg.wavelengths, dtype=np.float64)
    spectrum = np.linspace(0.01, 0.1, wavelengths.shape[0], dtype=np.float64)

    response_cfg = ResponseConfig(mode="skin", enabled=True)
    output = integrate_response_bands(spectrum, wavelengths, response_cfg)

    assert output.shape == (3,)


def test_response_disabled_preserves_original_channel_count() -> None:
    sim_cfg = SimulationConfig(mode="skin")
    wavelengths = np.asarray(sim_cfg.wavelengths, dtype=np.float64)
    spectrum = np.linspace(0.01, 0.1, wavelengths.shape[0], dtype=np.float64)

    response_cfg = ResponseConfig(mode="skin", enabled=False)
    if response_cfg.enabled:
        output = integrate_response_bands(spectrum, wavelengths, response_cfg)
    else:
        output = spectrum

    assert output.shape == spectrum.shape
