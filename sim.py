"""
Milestone 1: standalone gravitational lensing simulation.
SIE (singular isothermal ellipsoid) lens + Sersic source, rendered via lenstronomy.
No agent involved yet — this is the ground-truth tool the agent will later call.
"""
import numpy as np
from lenstronomy.SimulationAPI.sim_api import SimAPI
from lenstronomy.Util import util


def make_sim_config(theta_E=1.2, e1=0.1, e2=0.05, source_R=0.3, source_n=2.0):
    """Physical param bounds worth enforcing before a sim is trusted:
    theta_E (Einstein radius) > 0, typically 0.1-3 arcsec for galaxy-scale lenses.
    e1, e2 (ellipticity components) must satisfy e1**2 + e2**2 < 1.
    source_R (Sersic half-light radius) > 0.
    source_n (Sersic index) typically 0.5-8.
    """
    return dict(theta_E=theta_E, e1=e1, e2=e2, source_R=source_R, source_n=source_n)


def is_valid_config(cfg):
    if cfg["theta_E"] <= 0:
        return False, "theta_E must be > 0"
    e_sq = cfg["e1"] ** 2 + cfg["e2"] ** 2
    if e_sq >= 1:
        scale = 0.95 / (e_sq ** 0.5)
        fix_e1, fix_e2 = round(cfg["e1"] * scale, 3), round(cfg["e2"] * scale, 3)
        return False, (f"ellipticity e1^2+e2^2={e_sq:.4f} must be < 1. "
                        f"Try e1={fix_e1}, e2={fix_e2} instead (same ratio, scaled to fit).")
    if cfg["source_R"] <= 0:
        return False, "source_R must be > 0"
    if not (0.3 <= cfg["source_n"] <= 8):
        return False, "source_n out of typical Sersic range"
    return True, "ok"


def simulate(cfg, num_pix=64, deltapix=0.05, out_path="sim_output.png"):
    ok, reason = is_valid_config(cfg)
    if not ok:
        return {"success": False, "reason": reason, "out_path": None}

    kwargs_data = {
        "numpix": num_pix,
        "deltaPix": deltapix,
        "background_noise": 0.01,
    }
    sim = SimAPI(
        num_pix=num_pix,
        kwargs_single_band={"read_noise": 4, "pixel_scale": deltapix, "ccd_gain": 2.5,
                             "exposure_time": 100, "magnitude_zero_point": 25,
                             "sky_brightness": 22, "num_exposures": 1,
                             "psf_type": "GAUSSIAN", "seeing": 0.1},
        kwargs_model={"lens_model_list": ["SIE"], "source_light_model_list": ["SERSIC_ELLIPSE"]},
    )

    kwargs_lens = [{"theta_E": cfg["theta_E"], "e1": cfg["e1"], "e2": cfg["e2"],
                     "center_x": 0, "center_y": 0}]
    kwargs_source = [{"amp": 100, "R_sersic": cfg["source_R"], "n_sersic": cfg["source_n"],
                       "e1": 0.0, "e2": 0.0, "center_x": 0.05, "center_y": 0.02}]

    image_model = sim.image_model_class(kwargs_numerics={"supersampling_factor": 1})
    try:
        image = image_model.image(kwargs_lens, kwargs_source)
    except Exception as e:
        return {"success": False, "reason": f"sim raised: {e}", "out_path": None}

    if np.isnan(image).any() or np.isinf(image).any():
        return {"success": False, "reason": "NaN/Inf in rendered image", "out_path": None}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(out_path, image, cmap="viridis")

    return {
        "success": True,
        "reason": "ok",
        "out_path": out_path,
        "stats": {"min": float(image.min()), "max": float(image.max()), "mean": float(image.mean())},
    }


if __name__ == "__main__":
    cfg = make_sim_config()
    result = simulate(cfg)
    print(result)
