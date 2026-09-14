from config.response import ResponseConfig


def test_response_config_validate_rejects_bad_band_gain_length() -> None:
    cfg = ResponseConfig(mode="skin", band_gains=[1.0, 1.0])

    try:
        cfg.validate()
        raise AssertionError("Expected ValueError for bad band_gains length")
    except ValueError as exc:
        assert "band_gains" in str(exc)


def test_response_config_mode_specific_band_sigma_property() -> None:
    skin_cfg = ResponseConfig(mode="skin", skin_band_sigma_nm=10.0, phantom_band_sigma_nm=14.0)
    phantom_cfg = ResponseConfig(mode="phantom", skin_band_sigma_nm=10.0, phantom_band_sigma_nm=14.0)

    assert skin_cfg.band_sigma_nm == 10.0
    assert phantom_cfg.band_sigma_nm == 14.0


def test_response_config_validate_positive_scales() -> None:
    cfg = ResponseConfig(mode="skin", exposure_scale=0.0)

    try:
        cfg.validate()
        raise AssertionError("Expected ValueError for non-positive exposure")
    except ValueError as exc:
        assert "Exposure" in str(exc)
