from dataclasses import dataclass, field

from config.simulation import SimulationMode


@dataclass
class ResponseConfig:
    """Configuration for spectral response integration into camera bands."""

    mode: SimulationMode = "skin"
    enabled: bool = True
    use_qe: bool = True

    band_centers_nm: list[float] = field(
        default_factory=lambda: [660.0, 730.0, 850.0]
    )
    skin_band_sigma_nm: float = 10.0
    phantom_band_sigma_nm: float = 14.0

    illumination_centers_nm: list[float] = field(
        default_factory=lambda: [660.0, 730.0, 850.0]
    )
    illumination_weights: list[float] = field(
        default_factory=lambda: [1.0, 0.95, 0.9]
    )
    illumination_sigma_nm: float = 30.0

    exposure_scale: float = 1.0
    global_gain: float = 1.0
    band_gains: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])

    @property
    def band_sigma_nm(self) -> float:
        if self.mode == "phantom":
            return float(self.phantom_band_sigma_nm)
        return float(self.skin_band_sigma_nm)

    def validate(self) -> None:
        if len(self.band_centers_nm) != 3:
            raise ValueError("Expected exactly 3 band centers")
        if len(self.band_gains) != len(self.band_centers_nm):
            raise ValueError("band_gains length must match band_centers_nm length")
        if len(self.illumination_centers_nm) != len(self.illumination_weights):
            raise ValueError(
                "illumination_centers_nm length must match illumination_weights length"
            )
        if self.band_sigma_nm <= 0 or self.illumination_sigma_nm <= 0:
            raise ValueError("Band and illumination sigmas must be positive")
        if self.exposure_scale <= 0 or self.global_gain <= 0:
            raise ValueError("Exposure and gain must be positive")


def build_default_response_config(mode: SimulationMode) -> ResponseConfig:
    cfg = ResponseConfig(mode=mode)
    cfg.validate()
    return cfg