import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pmcx

from optics.layers import calculate_optical_properties_all_var
from optics.spectral_response import integrate_response_bands
from config.response import build_default_response_config
from config.simulation import SimulationConfig, SimulationMode
from config.sampling import PhantomSamplingConfig, SamplingConfig

SKIN_MANIFEST_COLS = [
    "filename",
    "sto2",
    "chb",
    "ublood",
    "mel",
    "pblood",
    "w1",
    "w2",
    "w3",
    "w4",
    "w5",
]

PHANTOM_MANIFEST_COLS = [
    "filename",
    "mua",
    "mus",
]


def extract_top_cw_reflectance(
    cfg: dict[str, Any],
    top_air_z: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run MCX and return top-surface CW diffuse reflectance map (Nx, Ny)."""
    cfg = dict(cfg)
    cfg["issaveref"] = 1
    cfg["issave2pt"] = 1
    cfg["issavedet"] = 0
    cfg["isnormalized"] = 1

    # Detector-photon outputs are not required for the issaveref pathway.
    cfg.pop("detpos", None)
    cfg.pop("savedetflag", None)
    cfg.pop("maxdetphoton", None)

    raw_result = pmcx.mcxlab(cfg)
    if not isinstance(raw_result, dict):
        raise RuntimeError(
            "PMCX returned an unexpected result type: "
            f"{type(raw_result).__name__}"
        )
    result: dict[str, Any] = raw_result

    if "dref" not in result:
        raise RuntimeError(
            f"PMCX did not return 'dref'. Returned keys: {list(result.keys())}"
        )

    dref = np.asarray(result["dref"], dtype=np.float64)
    if dref.ndim != 4:
        raise ValueError(
            "Expected dref shape (Nx, Ny, Nz, Nt) for one source, "
            f"received {dref.shape}"
        )
    if not 0 <= top_air_z < dref.shape[2]:
        raise ValueError(
            f"top_air_z={top_air_z} is outside dref z-size {dref.shape[2]}"
        )

    top_time_resolved = dref[:, :, top_air_z, :]
    top_cw = top_time_resolved.sum(axis=-1) * float(cfg["tstep"])

    if not np.all(np.isfinite(top_cw)):
        raise RuntimeError("Non-finite values found in top-surface reflectance")

    return top_cw, result


def reflectance_from_surface(
    top_cw: np.ndarray,
    unitinmm: float,
    roi: tuple[slice, slice] | None = None,
) -> tuple[float, float]:
    """Return mean reflectance density and area-integrated return within ROI."""
    selected = top_cw if roi is None else top_cw[roi]
    if selected.size == 0:
        raise ValueError("Selected reflectance ROI is empty")
    if not np.all(np.isfinite(selected)):
        raise RuntimeError("Non-finite values found in selected reflectance ROI")

    voxel_area_mm2 = float(unitinmm) ** 2
    mean_density = float(np.mean(selected))
    integrated_return = float(np.sum(selected) * voxel_area_mm2)

    return mean_density, integrated_return


def build_padded_layer_volume(
    nx_tissue: int,
    ny_tissue: int,
    zlayers: list[list[int]],
    padding: int = 1,
) -> tuple[np.ndarray, int]:
    """Build an explicit labeled tissue volume with air padding on all sides."""
    if padding < 1:
        raise ValueError("padding must be >= 1")
    if not zlayers:
        raise ValueError("zlayers cannot be empty")

    layer_thicknesses: list[int] = []
    prev_end: int | None = None
    for start, end, _label in zlayers:
        if end <= start:
            raise ValueError(f"Invalid zlayer bounds: start={start}, end={end}")
        if prev_end is not None and start != prev_end:
            raise ValueError(
                f"Non-contiguous zlayers: previous end={prev_end}, next start={start}"
            )
        layer_thicknesses.append(end - start)
        prev_end = end

    tissue_depth = sum(layer_thicknesses)
    vol = np.zeros(
        (
            nx_tissue + 2 * padding,
            ny_tissue + 2 * padding,
            tissue_depth + 2 * padding,
        ),
        dtype=np.uint8,
    )

    z0 = padding
    for label_id, thickness in enumerate(layer_thicknesses, start=1):
        z1 = z0 + thickness
        vol[
            padding:-padding,
            padding:-padding,
            z0:z1,
        ] = label_id
        z0 = z1

    return vol, padding


def build_phantom_layer_properties(
    sim_cfg: SimulationConfig,
    lam: float,
    mus: float,
    mua: float,
) -> list[float]:
    if np.isclose(lam, 660.0):
        mus_scale = 1.0
    elif np.isclose(lam, 730.0):
        mus_scale = 1.2
    elif np.isclose(lam, 850.0):
        mus_scale = 1.4
    else:
        raise ValueError(f"Unsupported phantom wavelength for mus scaling: {lam}")

    scaled_mus = float(mus) * mus_scale
    return [
        scaled_mus,
        float(mua),
        float(sim_cfg.phantom_g),
        float(sim_cfg.phantom_n),
    ]


def build_skin_properties(lam: float, sample_values: np.ndarray) -> list[list[float]]:
    s, c, b, m, p, w1, w2, w3, w4, w5 = sample_values
    corn = list(calculate_optical_properties_all_var(lam, s, c, "corn", water=w1))
    epi = list(calculate_optical_properties_all_var(lam, s, c, "epi", mel=m, water=w2))
    pap = list(calculate_optical_properties_all_var(lam, s, c, "pap", blood=p, water=w3))
    ubn = list(calculate_optical_properties_all_var(lam, s, c, "ubn", blood=b, water=w4))
    ret = list(calculate_optical_properties_all_var(lam, s, c, "ret", water=w5))
    return [
        [0, 0, 1, 1],
        corn,
        epi,
        pap,
        ubn,
        ret,
    ]


def build_phantom_properties(
    sim_cfg: SimulationConfig,
    lam: float,
    sample_values: np.ndarray,
) -> list[list[float]]:
    mus, mua = sample_values
    return [
        [0, 0, 1, 1],
        build_phantom_layer_properties(sim_cfg, lam=lam, mus=mus, mua=mua),
    ]


def run_simulation(
    out_dir: Path = Path("outputs/simulations/qe_corrected/"),
    n_samples: int | None = None,
    nphoton: float | None = None,
    mode: SimulationMode = "skin",
    response_enabled: bool = True,
    use_qe: bool = True,
    band_sigma_nm: float | None = None,
):
    """Run MCX photon transport simulations and write results to *out_dir*.

    Parameters left as ``None`` fall back to the dataclass defaults in
    :class:`SimulationConfig`.
    """
    sim_cfg = SimulationConfig(mode=mode)
    response_cfg = build_default_response_config(mode=mode)
    response_cfg.enabled = response_enabled
    response_cfg.use_qe = use_qe
    if band_sigma_nm is not None:
        if band_sigma_nm <= 0:
            raise ValueError("band_sigma_nm must be positive")
        response_cfg.skin_band_sigma_nm = float(band_sigma_nm)
        response_cfg.phantom_band_sigma_nm = float(band_sigma_nm)
    response_cfg.validate()

    if n_samples is not None:
        sim_cfg.n_samples = n_samples
    if nphoton is not None:
        sim_cfg.nphoton = nphoton

    LAM = sim_cfg.wavelengths
    if mode == "skin":
        samp_cfg = SamplingConfig()
        rng_var = samp_cfg.sample(n_samples=sim_cfg.n_samples)
        manifest_cols = SKIN_MANIFEST_COLS
    elif mode == "phantom":
        samp_cfg = PhantomSamplingConfig()
        rng_var = samp_cfg.sample(n_samples=sim_cfg.n_samples)
        manifest_cols = PHANTOM_MANIFEST_COLS
    else:
        raise ValueError(f"Unsupported simulation mode: {mode}")

    X, Y, _Z = sim_cfg.x, sim_cfg.y, sim_cfg.z
    NPHOTON = sim_cfg.nphoton

    vol, pad = build_padded_layer_volume(
        nx_tissue=X,
        ny_tissue=Y,
        zlayers=sim_cfg.zlayers,
        padding=1,
    )
    VX, VY, _VZ = vol.shape

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.csv"
    metadata_path = out_dir / "run_metadata.json"
    manifest_rows: list[list] = []

    run_metadata = {
        "mode": mode,
        "wavelengths_nm": [float(lam) for lam in LAM],
        "wavelength_count": len(LAM),
        "response_enabled": bool(response_cfg.enabled),
        "use_qe": bool(response_cfg.use_qe),
        "band_centers_nm": [float(x) for x in response_cfg.band_centers_nm],
        "band_sigma_nm": float(response_cfg.band_sigma_nm),
        "exposure_scale": float(response_cfg.exposure_scale),
        "global_gain": float(response_cfg.global_gain),
        "band_gains": [float(x) for x in response_cfg.band_gains],
        "output_channels": 3 if response_cfg.enabled else len(LAM),
        "n_samples_requested": int(sim_cfg.n_samples),
        "nphoton": float(sim_cfg.nphoton),
    }
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    # Determine starting index from existing .npy files so incremental runs don't collide
    existing_npys = sorted(out_dir.glob("[0-9]*.npy"))
    if existing_npys:
        start_idx = int(existing_npys[-1].stem) + 1
    else:
        start_idx = 0

    for sample_idx, sample_values in enumerate(rng_var, start=start_idx):
        margin = 5
        roi_margin = pad + margin
        if VX <= 2 * roi_margin or VY <= 2 * roi_margin:
            raise ValueError(
                "ROI margin too large for padded domain size: "
                f"roi_margin={roi_margin}, VX={VX}, VY={VY}"
            )
        roi = (slice(roi_margin, VX - roi_margin), slice(roi_margin, VY - roi_margin))

        reflectance_spectrum: list[float] = []

        if mode == "skin":
            manifest_row = [sample_idx, *sample_values.tolist()]
        else:
            mus, mua = sample_values
            manifest_row = [sample_idx, mua, mus]

        for l in LAM:
            if mode == "skin":
                prop = build_skin_properties(l, sample_values)
            else:
                prop = build_phantom_properties(sim_cfg, l, sample_values)

            CFG = {
                "nphoton": NPHOTON,
                "vol": vol,
                "srctype": sim_cfg.srctype,
                "srcpos": [VX // 2, VY // 2, 0],
                "srcdir": [0, 0, 1],
                "unitinmm": sim_cfg.unitinmm,
                "tstart": sim_cfg.tstart,
                "tend": sim_cfg.tend,
                "tstep": sim_cfg.tstep,
                "issrcfrom0": 1,
                "prop": prop,
                "issaveref": 1,
                "issave2pt": 1,
                "issavedet": 0,
                "isnormalized": 1,
                # "seed": int(s * 1e4) * 1_000_000
                # + int(c) * 1000
                # + int(l),  # ensure different seeds
                "flog": 0,
                "debuglevel": "p",
            }

            top_cw, result = extract_top_cw_reflectance(CFG, top_air_z=0)
            _, integrated_return = reflectance_from_surface(
                top_cw,
                unitinmm=sim_cfg.unitinmm,
                roi=roi,
            )
            reflectance_spectrum.append(integrated_return)

            # Print lightweight diagnostics once for quick validation.
            if sample_idx == start_idx and l == LAM[0]:
                dref = np.asarray(result["dref"])
                print("PMCX result keys:", sorted(result.keys()))
                print("dref shape:", dref.shape)
                print("dref min/max:", float(np.min(dref)), float(np.max(dref)))

        fname = f"{sample_idx:06d}.npy"
        spectrum_np = np.asarray(reflectance_spectrum, dtype=np.float64)
        if spectrum_np.ndim != 1 or spectrum_np.shape[0] != len(LAM):
            raise RuntimeError(
                f"Unexpected spectrum shape {spectrum_np.shape}; expected ({len(LAM)},)"
            )
        if not np.all(np.isfinite(spectrum_np)):
            raise RuntimeError("Non-finite values found in reflectance spectrum")
        if np.max(spectrum_np) <= 0:
            raise RuntimeError(
                "No positive reflectance values were recorded for this sample"
            )

        if response_cfg.enabled:
            output_spectrum = integrate_response_bands(
                reflectance_spectrum=spectrum_np,
                wavelengths_nm=np.asarray(LAM, dtype=np.float64),
                cfg=response_cfg,
            )
            if output_spectrum.shape != (3,):
                raise RuntimeError(
                    f"Expected 3 response bands, got {output_spectrum.shape}"
                )
            if np.max(output_spectrum) <= 0:
                raise RuntimeError(
                    "No positive response-weighted band values were recorded"
                )
        else:
            output_spectrum = spectrum_np

        np.save(out_dir / fname, output_spectrum)
        manifest_rows.append([fname, *manifest_row[1:]])

        if sample_idx == start_idx:
            print("Simulation mode:", mode)
            print("Wavelengths:", LAM)
            print("Reflectance spectrum:", spectrum_np)
            if response_cfg.enabled:
                print("Response-weighted bands:", output_spectrum)

    # Append to manifest CSV (write header only if file is new)
    write_header = not manifest_path.exists()
    with open(manifest_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(manifest_cols)
        writer.writerows(manifest_rows)

    print(f"Wrote {len(manifest_rows)} simulations to {out_dir}")
    print(f"Run metadata: {metadata_path}")


if __name__ == "__main__":
    run_simulation()
