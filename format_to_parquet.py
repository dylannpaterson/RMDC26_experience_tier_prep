import argparse
import os
import sys
import warnings
import pandas as pd
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from typing import Dict, Tuple, List
from utils.config_manager import load_config

try:
    import yaml
except ImportError:
    yaml = None

try:
    from gulls_butterpy import GullsButterpyInterface
except ImportError:
    import sys
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    scratch_dir = os.path.join(project_dir, 'scratch')
    for d in [script_dir, scratch_dir]:
        if d not in sys.path:
            sys.path.append(d)
    try:
        from gulls_butterpy import GullsButterpyInterface
    except ImportError:
        GullsButterpyInterface = None


KEYS_STANDARD = [
    "#fs:", "#fs2:", "#Sourcemag:", "#Source2mag:", "#Sourcedata:", "#Source2data:",
    "#Obssrcmag:", "#Obssrc2mag:", "#Lensmag:", "#Lens2mag:", "#Lensdata:", "#Lens2data:",
    "#Obslensmag:", "#Obslensmag:", "#Planet:", "#Event:", "#VBM_function:",
    "#Astrometry_Frame:", "#Astrometry_PM:", "#Astrometry_Contract:",
    "#Astrometry_Columns:", "#Astrometry_BAGLE:", "#Obsgroup:"
]

def load_all_headers(src_path):
    headers_dict = {}
    obslens_count = 0
    with open(src_path, 'r') as f:
        for line in f:
            if line.startswith('#'):
                parts = line.strip().split()
                if not parts:
                    continue
                key = parts[0]
                # CRITICAL FIX: The raw GULLS files have a trailing space before the newline.
                # gulls_butterpy.py has a parsing loop `range(1, len(string) - 1)` that relies on this 
                # trailing space to parse all 6 parameters. Without it, the 6th parameter (code 5) is skipped!
                val = " ".join(parts[1:]) + " "
                if key == "#Obslensmag:":
                    headers_dict[f"#Obslensmag_{obslens_count}:"] = val
                    obslens_count += 1
                else:
                    headers_dict[key] = val
            else:
                break
    return headers_dict

def normalize_and_write_headers(src_path, dst_path):
    headers_dict = load_all_headers(src_path)
    
    defaults = {
        "#fs:": "0 0 0 0 0 0 ",
        "#fs2:": "0 0 0 0 0 0 ",
        "#Sourcemag:": "99 99 99 99 99 99 ",
        "#Source2mag:": "99 99 99 99 99 99 ",
        "#Sourcedata:": "0 0 0 0 0 0 0 0 0 0 5000.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
        "#Source2data:": "0 0 0 0 0 0 0 0 0 0 5000.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
        "#Obssrcmag:": "99 99 99 99 99 99 ",
        "#Obssrc2mag:": "99 99 99 99 99 99 ",
        "#Lensmag:": "99 99 99 99 99 99 ",
        "#Lens2mag:": "99 99 99 99 99 99 ",
        "#Lensdata:": "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
        "#Lens2data:": "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
        "#Obslensmag_0:": "99 99 99 99 99 99 ",
        "#Obslensmag_1:": "99 99 99 99 99 99 ",
        "#Planet:": " ",
        "#Event:": "0 0 0 0 0 0 0 0 ",
        "#VBM_function:": "name=BinaryMag2 ",
        "#Astrometry_Frame:": " ",
        "#Astrometry_PM:": " ",
        "#Astrometry_Contract:": " ",
        "#Astrometry_Columns:": " ",
        "#Astrometry_BAGLE:": " ",
        "#Obsgroup:": "0 0 0 0 0 "
    }
    
    with open(dst_path, 'w') as f_out:
        obslens_write_count = 0
        for key in KEYS_STANDARD:
            if key == "#Obslensmag:":
                dict_key = f"#Obslensmag_{obslens_write_count}:"
                obslens_write_count += 1
            else:
                dict_key = key
            
            val = headers_dict.get(dict_key, defaults.get(dict_key, ""))
            f_out.write(f"{key} {val}\n")
            
        with open(src_path, 'r') as f_in:
            for line in f_in:
                if not line.startswith('#'):
                    f_out.write(line)

# Constants
FILTERS = ["F146", "F087", "F213"]

OBS_TO_FILT = {0: "F146", 1: "F087", 2: "F213", 3: "F146", 4: "F087", 5: "F213"}

leff_2MASS_Ks = 2.152164
leff_Roman = {'F087': 0.86339, 'F146': 1.30138, 'F213': 2.111687}

def Alambda_Aref_SODC(eff_wavelength: float, R_V: float = 3.1) -> float:
    """Calculate relative extinction A_lambda/A_V."""
    x = 1. / eff_wavelength
    if x >= 1.1:
        y = x - 1.82
        a = 1 + 0.104*y - 0.609*y**2 + 0.701*y**3 + 1.137*y**4 - 1.718*y**5 - 0.827*y**6 + 1.647*y**7 - 0.505*y**8
        b = 1.952*y + 2.908*y**2 - 3.989*y**3 - 7.985*y**4 + 11.102*y**5 + 5.491*y**6 - 10.805*y**7 + 3.347*y**8
    else:
        xpow = x ** 2.255
        a = 0.53974 * xpow
        b = -0.495567 * xpow
    return a + b / R_V

# Extinction Setup
AKs_AV = Alambda_Aref_SODC(leff_2MASS_Ks, R_V=2.5)
AV_AKs = AKs_AV**-1
ARoman_AV = {f: Alambda_Aref_SODC(w, R_V=2.5) for f, w in leff_Roman.items()}

def AKs_ARoman(AKs, filt, AV_AKs=AV_AKs, ARoman_AV=ARoman_AV):
    return AKs * AV_AKs * ARoman_AV[filt]

def _get_header_row(header, key):
    row = header.loc[header.iloc[:, 0] == key]
    if row.empty:
        return np.array([])
    return row.squeeze(axis=0).iloc[1:].astype(float).values

def _array_to_filter_dict(arr):
    if len(arr) == 0:
        return {f: 0.0 for f in FILTERS}
    return dict(zip(FILTERS, arr))

def load_lightcurve(filename):
    # --- Fast single-pass header read (plain file I/O, no pandas) ---
    header_rows = {}
    with open(filename, "r") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            parts = line.split()
            if len(parts) >= 2:
                key = parts[0]
                # Handle duplicate #Obslensmag: keys
                if key == "#Obslensmag:":
                    idx = header_rows.get("_obslens_count", 0)
                    header_rows[f"#Obslensmag_{idx}:"] = np.array(parts[1:], dtype=float)
                    header_rows["_obslens_count"] = idx + 1
                else:
                    try:
                        header_rows[key] = np.array(parts[1:], dtype=float)
                    except ValueError:
                        header_rows[key] = parts[1:]  # keep as strings for non-numeric keys

    def _hget(key):
        val = header_rows.get(key, np.array([]))
        if isinstance(val, np.ndarray) and val.dtype.kind in ("f", "i", "u"):
            return val
        return np.array([])

    lc_params = {
        "fs1":     _array_to_filter_dict(_hget("#fs:")),
        "fs2":     _array_to_filter_dict(_hget("#fs2:")),
        "mag_src1": _array_to_filter_dict(_hget("#Obssrcmag:")),
        "mag_src2": _array_to_filter_dict(_hget("#Obssrc2mag:")),
        "event":   _hget("#Event:"),
        "planet":  _hget("#Planet:"),
    }

    # --- Fast single-pass data read (Python engine required for regex whitespace) ---
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.ParserWarning)
        lc = pd.read_csv(filename, sep=r'\s+', comment='#', engine='python')

    return lc, lc_params

def calc_mag(flux, flux_err, ms, fs):
    f_safe = np.maximum(flux, 1e-5)
    m0 = ms + 2.5*np.log10(fs)
    mag = m0 - 2.5*np.log10(f_safe)
    mag_err = (2.5/np.log(10)) * (flux_err/f_safe)
    return mag, mag_err

def calc_shifted_mag(flux, flux_err, ms, fs):
    f_safe = np.maximum(flux, 1e-5)
    m0 = ms + 2.5*np.log10(fs)
    mag = m0 - 2.5*np.log10(f_safe)
    frac_flux_err = flux_err/f_safe
    mag_err_lower = 2.5*np.log10(1 + frac_flux_err)
    i_frac_lt1 = np.where(frac_flux_err < 1)[0]
    i_frac_gt1 = np.where(frac_flux_err >= 1)[0]
    mag_err_upper = np.zeros(mag_err_lower.shape[0])
    mag_err_upper[i_frac_lt1] = np.abs(2.5*np.log10(1 - frac_flux_err[i_frac_lt1]))
    mag_err_upper[i_frac_gt1] = mag_err_lower[i_frac_gt1]
    mag_err = 0.5*(mag_err_lower + mag_err_upper)
    return mag, mag_err

def lb2rd(l, b):
    lb = SkyCoord(l, b, frame='galactic', unit=(u.deg, u.deg))
    return lb.icrs.ra.deg, lb.icrs.dec.deg

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for cluster use
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except ImportError:
    _HAVE_MPL = False

try:
    import sys as _sys
    _mwl_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             '..', 'microlens-cwt')
    if os.path.exists(_mwl_dir) and _mwl_dir not in _sys.path:
        _sys.path.insert(0, _mwl_dir)
    from microwavelet import characterize_noise
    _HAVE_MWL = True
except ImportError:
    _HAVE_MWL = False
    characterize_noise = None


def get_paczynski(u):
    with np.errstate(divide='ignore', invalid='ignore'):
        return (u**2 + 2) / (u * np.sqrt(u**2 + 4))

def make_sanity_plot(anon_name, original_name, combined_df, plot_dir, usevar=False, fit_row=None):
    """Write one diagnostic figure for a single event, in magnitude space.

    Top Rows: Full and Zoomed Lightcurves for each filter.
    Bottom Rows: Full Astrometry, Zoomed Astrometry, and Noise diagnostics.
    """
    if not _HAVE_MPL:
        return

    FILT_COLORS = {"F146": "#e67e22", "F087": "#2980b9", "F213": "#8e44ad"}
    SCATTER_PARAMS = {
        "F146": {"s": 2, "alpha": 0.15},
        "F087": {"s": 8, "alpha": 0.60},
        "F213": {"s": 8, "alpha": 0.60}
    }
    
    present_filts = sorted(combined_df["filt"].unique())
    n_lc_rows = len(present_filts)
    n_ast_row = n_lc_rows

    # Variability panel: only shown when usevar=True and the raw var flux column exists
    has_var = usevar
    has_var_panel = (
        has_var
        and "measured_relative_flux_var" in combined_df.columns
        and combined_df["measured_relative_flux_var"].notna().any()
    )
    n_var_row = n_lc_rows + 1 if has_var_panel else None

    total_rows = n_lc_rows + 1 + (1 if has_var_panel else 0)

    height_ratios = [1] * n_lc_rows + [1]
    if has_var_panel:
        height_ratios.append(0.55)

    fig = plt.figure(figsize=(20, 4.2 * total_rows))
    gs = fig.add_gridspec(total_rows, 3, height_ratios=height_ratios,
                          hspace=0.45, wspace=0.25)

# Main title: just the event name + variability flag
    fig.suptitle(f"{anon_name} | {original_name}{'  [variability injected]' if has_var else ''}",
                 fontsize=14, fontweight="bold", y=0.98)

    # Component magnitude subtitle as a separate text line
    f146_grp = combined_df[combined_df["filt"] == "F146"]
    if not f146_grp.empty:
        row = f146_grp.iloc[0]
        comps = []
        for key, label in [("m0", "Baseline"), ("mag_source1", "S1"),
                           ("mag_source2", "S2"), ("mag_lens", "Lens"),
                           ("mag_ambient", "Amb")]:
            val = row.get(key, np.nan)
            if pd.notna(val) and val < 90:
                comps.append(f"{label}: {val:.2f}")
        if comps:
            fig.text(0.5, 0.95, "F146 — " + "  |  ".join(comps),
                     ha="center", va="top", fontsize=10, color="#555555",
                     transform=fig.transFigure)

    # 1. Identify peak of the event (t0_peak) to correlate plots
    t0_peak = None
    if "true_mag" in combined_df.columns and not combined_df["true_mag"].isna().all():
        peak_idx = combined_df["true_mag"].idxmin()
        t0_peak = combined_df.loc[peak_idx, "bjd"]
    elif "flux_uJy" in combined_df.columns and not combined_df["flux_uJy"].isna().all():
        peak_idx = combined_df["flux_uJy"].idxmax()
        t0_peak = combined_df.loc[peak_idx, "bjd"]
    elif "mag" in combined_df.columns and not combined_df["mag"].isna().all():
        peak_idx = combined_df["mag"].idxmin()
        t0_peak = combined_df.loc[peak_idx, "bjd"]

    t0 = None
    tE = None
    if fit_row is not None and "fit_t0" in fit_row and not np.isnan(fit_row["fit_t0"]):
        t0 = fit_row["fit_t0"]
        if t0 < 10000.0:
            t0 += 2461406.5
    if fit_row is not None and "fit_tE" in fit_row and not np.isnan(fit_row["fit_tE"]):
        tE = fit_row["fit_tE"]

    # Fallback to GULLS truth parameters if fit results are not provided
    if t0 is None or np.isnan(t0):
        if "t0" in combined_df.columns and not combined_df["t0"].isna().all():
            t0 = combined_df["t0"].iloc[0]
            if t0 < 10000.0:
                t0 += 2461406.5
        else:
            t0 = t0_peak
            
    if tE is None or np.isnan(tE):
        if "tE" in combined_df.columns and not combined_df["tE"].isna().all():
            tE = combined_df["tE"].iloc[0]
        else:
            tE = 30.0 # fallback default

    zoom_half_width = np.clip(3 * tE, 15.0, 100.0)

    # Anomaly zoom configuration
    has_anom = False
    anomaly_center = t0
    anomaly_half_width = 15.0

    if fit_row is not None:
        score_fast = fit_row.get("anomaly_score", 0.0)
        score_slow = fit_row.get("anomaly_slow_score", 0.0)

        # Check fast anomaly first
        if score_fast >= 25.0:
            anomaly_center = fit_row.get("anomaly_t0", t0)
            if anomaly_center < 10000.0:
                anomaly_center += 2461406.5
            dur = fit_row.get("anomaly_duration", 10.0)
            anomaly_half_width = np.clip(2.5 * dur, 5.0, 100.0)
            has_anom = True
        # Check slow anomaly if fast is not significant
        elif score_slow >= 25.0:
            anomaly_center = fit_row.get("anomaly_slow_t0", t0)
            if anomaly_center < 10000.0:
                anomaly_center += 2461406.5
            dur = fit_row.get("anomaly_slow_duration", 20.0)
            anomaly_half_width = np.clip(2.5 * dur, 5.0, 100.0)
            has_anom = True

    if not has_anom:
        # Fallback to match fit_experienced_folder.py: same zoom as peak
        anomaly_center = t0
        anomaly_half_width = zoom_half_width

    # ---- Panel 1: lightcurve in flux (μJy) — one row per filter ----
    for i, filt in enumerate(present_filts):
        ax_full_lc = fig.add_subplot(gs[i, 0])
        ax_zoom_lc = fig.add_subplot(gs[i, 1])
        ax_anom_lc = fig.add_subplot(gs[i, 2])
        grp = combined_df[combined_df["filt"] == filt]
        col = FILT_COLORS.get(filt, "grey")
        params = SCATTER_PARAMS.get(filt, {"s": 2, "alpha": 0.15})

        # μJy scale factor for this filter: F[μJy] = scale × relative_flux
        # m0 is an AB mag from the .lc header, so this is exact and filter-independent.
        m0_filt = grp["m0"].iloc[0] if "m0" in grp.columns else np.nan
        scale_uJy = 3.631e9 * 10**(-m0_filt / 2.5) if np.isfinite(m0_filt) else 1.0

        # Helper: true_mag → μJy (avoids recomputing scale_uJy)
        def mag_to_uJy(mag_arr):
            return scale_uJy * 10**((m0_filt - mag_arr) / 2.5)

        for ax_lc in [ax_full_lc, ax_zoom_lc, ax_anom_lc]:
            # No-variability scatter (grey, shown only when variability was injected)
            if has_var and "flux_uJy" in grp.columns and "mag_novar" in grp.columns:
                flux_novar = scale_uJy * grp.get("measured_relative_flux", grp["flux_uJy"] / scale_uJy).values
                ax_lc.scatter(grp["bjd"].values, flux_novar,
                              color="grey", s=params["s"], alpha=0.1, lw=0,
                              label="meas (no-var)", rasterized=True)

            # Main measured flux scatter
            if "flux_uJy" in grp.columns:
                ax_lc.scatter(grp["bjd"].values, grp["flux_uJy"].values,
                              color=col, s=params["s"], alpha=params["alpha"], lw=0,
                              label=f"{filt} meas", rasterized=True)

            # True (noiseless) model line
            if "true_mag" in grp.columns:
                grp_sorted = grp.sort_values("bjd")
                bjd_vals = grp_sorted["bjd"].values
                true_flux = mag_to_uJy(grp_sorted["true_mag"].values)

                diffs = np.diff(bjd_vals)
                split_indices = np.where(diffs > 10.0)[0] + 1
                bjd_segs  = np.split(bjd_vals,  split_indices)
                flux_segs = np.split(true_flux, split_indices)

                first_label = True
                for seg_bjd, seg_f in zip(bjd_segs, flux_segs):
                    if len(seg_bjd) == 0:
                        continue
                    ax_lc.plot(seg_bjd, seg_f, color=col, lw=1.0, alpha=1.0,
                               label=f"{filt} true" if first_label else "", zorder=3)
                    first_label = False

            # True no-variability model line (dotted, when variability was injected)
            if has_var and "true_mag_novar" in grp.columns:
                grp_sorted = grp.sort_values("bjd")
                bjd_vals   = grp_sorted["bjd"].values
                true_flux_novar = mag_to_uJy(grp_sorted["true_mag_novar"].values)

                diffs = np.diff(bjd_vals)
                split_indices = np.where(diffs > 10.0)[0] + 1
                bjd_segs  = np.split(bjd_vals,        split_indices)
                flux_segs = np.split(true_flux_novar, split_indices)

                first_label = True
                for seg_bjd, seg_f in zip(bjd_segs, flux_segs):
                    if len(seg_bjd) == 0:
                        continue
                    ax_lc.plot(seg_bjd, seg_f, color="black", lw=0.8, ls=":", alpha=0.4,
                               label="true (no-var)" if first_label else "", zorder=2)
                    first_label = False

            if t0 is not None:
                ax_lc.axvline(t0, color="red", ls="--", alpha=0.4,
                              label="t0 (PSPL Fit)" if ax_lc == ax_full_lc else "", zorder=1)

            ax_lc.set_xlabel("BJD")
            ax_lc.set_ylabel(f"{filt} Flux (μJy)")

        ax_full_lc.set_title(f"Full Lightcurve - {filt}")
        ax_full_lc.legend(fontsize=8, ncol=4, markerscale=1.5)

        # Zoom window
        if t0 is not None:
            ax_zoom_lc.set_xlim(t0 - zoom_half_width, t0 + zoom_half_width)

            zoom_mask = (grp["bjd"] >= t0 - zoom_half_width) & (grp["bjd"] <= t0 + zoom_half_width)
            if "flux_uJy" in grp.columns:
                flux_zoom = grp.loc[zoom_mask, "flux_uJy"].dropna()
                if not flux_zoom.empty:
                    y_range = flux_zoom.max() - flux_zoom.min()
                    y_pad = max(0.15 * y_range, 0.01 * flux_zoom.median())
                    ax_zoom_lc.set_ylim(flux_zoom.min() - y_pad, flux_zoom.max() + y_pad)

        # Anomaly zoom window
        if anomaly_center is not None:
            ax_anom_lc.set_xlim(anomaly_center - anomaly_half_width, anomaly_center + anomaly_half_width)

            anom_mask = (grp["bjd"] >= anomaly_center - anomaly_half_width) & (grp["bjd"] <= anomaly_center + anomaly_half_width)
            if "flux_uJy" in grp.columns:
                flux_anom = grp.loc[anom_mask, "flux_uJy"].dropna()
                if not flux_anom.empty:
                    y_range_anom = flux_anom.max() - flux_anom.min()
                    y_pad_anom = max(0.15 * y_range_anom, 0.01 * flux_anom.median())
                    ax_anom_lc.set_ylim(flux_anom.min() - y_pad_anom, flux_anom.max() + y_pad_anom)

        # CUSUM anomaly shading on both zoom_lc and anom_lc
        if fit_row is not None:
            score_fast = fit_row.get("anomaly_score", 0.0)
            onset_fast = fit_row.get("anomaly_onset", np.nan)
            duration_fast = fit_row.get("anomaly_duration", np.nan)

            score_slow = fit_row.get("anomaly_slow_score", 0.0)
            onset_slow = fit_row.get("anomaly_slow_onset", np.nan)
            duration_slow = fit_row.get("anomaly_slow_duration", np.nan)

            for ax_plot in [ax_zoom_lc, ax_anom_lc]:
                if score_fast >= 25.0 and not np.isnan(onset_fast) and not np.isnan(duration_fast):
                    onset_fast_val = onset_fast + 2461406.5 if onset_fast < 10000.0 else onset_fast
                    ax_plot.axvspan(onset_fast_val, onset_fast_val + duration_fast, color="red", alpha=0.15,
                                    label="Fast CUSUM" if ax_plot == ax_zoom_lc else "", zorder=1)
                if score_slow >= 25.0 and not np.isnan(onset_slow) and not np.isnan(duration_slow):
                    onset_slow_val = onset_slow + 2461406.5 if onset_slow < 10000.0 else onset_slow
                    ax_plot.axvspan(onset_slow_val, onset_slow_val + duration_slow, color="blue", alpha=0.10,
                                    label="Slow CUSUM" if ax_plot == ax_zoom_lc else "", zorder=1)

        # PSPL fit overlay in μJy (F146 only)
        if filt == "F146" and fit_row is not None and "fit_t0" in fit_row and not np.isnan(fit_row["fit_t0"]):
            fit_t0_val = fit_row["fit_t0"]
            if fit_t0_val < 10000.0:
                fit_t0_val += 2461406.5
            fit_u0_val = fit_row["fit_u0"]
            fit_tE_val = fit_row["fit_tE"]
            fs_fit_val = fit_row["fs"]
            fb_fit_val = fit_row["fb"]

            # Plot on ax_zoom_lc
            t_dense = np.linspace(t0 - zoom_half_width, t0 + zoom_half_width, 1000)
            u_dense = np.sqrt(fit_u0_val**2 + ((t_dense - fit_t0_val) / fit_tE_val)**2)
            A_dense = get_paczynski(u_dense)
            flux_fit_uJy = scale_uJy * (fs_fit_val * A_dense + fb_fit_val)
            ax_zoom_lc.plot(t_dense, flux_fit_uJy, "k--", lw=1.2, label="PSPL Fit", zorder=4)

            # Plot on ax_anom_lc
            t_dense_anom = np.linspace(anomaly_center - anomaly_half_width, anomaly_center + anomaly_half_width, 1000)
            u_dense_anom = np.sqrt(fit_u0_val**2 + ((t_dense_anom - fit_t0_val) / fit_tE_val)**2)
            A_dense_anom = get_paczynski(u_dense_anom)
            flux_fit_uJy_anom = scale_uJy * (fs_fit_val * A_dense_anom + fb_fit_val)
            ax_anom_lc.plot(t_dense_anom, flux_fit_uJy_anom, "k--", lw=1.2, label="PSPL Fit", zorder=4)

        ax_zoom_lc.set_title(f"Zoom Peak - {filt}")
        ax_zoom_lc.legend(fontsize=8, ncol=4, markerscale=1.5)

        if has_anom:
            ax_anom_lc.set_title(f"Zoom Anomaly - {filt}")
        else:
            ax_anom_lc.set_title(f"Tight Zoom - {filt}")
        ax_anom_lc.legend(fontsize=8, ncol=4, markerscale=1.5)

    # ---- Panel 2: astrometric track (units: milliarcseconds relative to event RA/Dec) ----
    ax_full_ast = fig.add_subplot(gs[n_ast_row, 0])
    ax_zoom_ast = fig.add_subplot(gs[n_ast_row, 1])
    ax_anom_ast = fig.add_subplot(gs[n_ast_row, 2])

    DEG_TO_MAS = 3.6e6  # degrees -> milliarcseconds

    # Reference point: median measured position (removes the absolute RA/Dec offset)
    ref_ra  = combined_df["measured_ra_deg"].median()  if "measured_ra_deg"  in combined_df.columns else 0.0
    ref_dec = combined_df["measured_dec_deg"].median() if "measured_dec_deg" in combined_df.columns else 0.0

    for ax_ast in [ax_full_ast, ax_zoom_ast, ax_anom_ast]:
        for filt, grp in combined_df.groupby("filt"):
            col = FILT_COLORS.get(filt, "grey")
            if "measured_ra_deg" in grp.columns:
                params = SCATTER_PARAMS.get(filt, {"s": 2, "alpha": 0.15})
                ra_mas  = (grp["measured_ra_deg"].values  - ref_ra)  * DEG_TO_MAS
                dec_mas = (grp["measured_dec_deg"].values - ref_dec) * DEG_TO_MAS
                ax_ast.scatter(ra_mas, dec_mas,
                               color=col, s=params["s"], alpha=params["alpha"], lw=0,
                               label=f"{filt} measured", rasterized=True)

        for filt, grp in combined_df.groupby("filt"):
            col = FILT_COLORS.get(filt, "grey")
            if "true_RA_deg" in grp.columns:
                grp_sorted = grp.sort_values("bjd")
                bjd_vals = grp_sorted["bjd"].values
                ra_mas  = (grp_sorted["true_RA_deg"].values  - ref_ra)  * DEG_TO_MAS
                dec_mas = (grp_sorted["true_Dec_deg"].values - ref_dec) * DEG_TO_MAS

                diffs = np.diff(bjd_vals)
                split_indices = np.where(diffs > 10.0)[0] + 1
                ra_segs  = np.split(ra_mas,  split_indices)
                dec_segs = np.split(dec_mas, split_indices)

                first_label = True
                for seg_ra, seg_dec in zip(ra_segs, dec_segs):
                    if len(seg_ra) == 0:
                        continue
                    ax_ast.plot(seg_ra, seg_dec, "-", color=col, lw=1.2, alpha=1.0,
                                label=f"{filt} true" if first_label else "", zorder=3)
                    first_label = False

        if t0 is not None:
            closest_row = combined_df.iloc[(combined_df["bjd"] - t0).abs().idxmin()]
            if "true_RA_deg" in combined_df.columns:
                ra_peak  = (closest_row["true_RA_deg"]  - ref_ra)  * DEG_TO_MAS
                dec_peak = (closest_row["true_Dec_deg"] - ref_dec) * DEG_TO_MAS
                if not np.isnan(ra_peak) and not np.isnan(dec_peak):
                    ax_ast.scatter(ra_peak, dec_peak, color="red", marker="o",
                                   s=30, edgecolor="black", zorder=5,
                                   label="t0 (PSPL Fit)" if ax_ast == ax_full_ast else "")

        ax_ast.set_xlabel("ΔRA (mas)")
        ax_ast.set_ylabel("ΔDec (mas)")
        ax_ast.invert_xaxis()

    ax_full_ast.set_title("Full Astrometric Track")
    ax_full_ast.legend(fontsize=8, ncol=4, markerscale=1.5)

    # Full-view limits (1–99th percentile of measured positions, in mas)
    meas_ra  = combined_df["measured_ra_deg"].dropna()  if "measured_ra_deg"  in combined_df.columns else pd.Series([], dtype=float)
    meas_dec = combined_df["measured_dec_deg"].dropna() if "measured_dec_deg" in combined_df.columns else pd.Series([], dtype=float)
    if not meas_ra.empty and not meas_dec.empty:
        r1, r99 = (np.percentile(meas_ra,  [1, 99]) - ref_ra)  * DEG_TO_MAS
        d1, d99 = (np.percentile(meas_dec, [1, 99]) - ref_dec) * DEG_TO_MAS

        if "true_RA_deg" in combined_df.columns:
            true_ra  = (combined_df["true_RA_deg"].dropna()  - ref_ra)  * DEG_TO_MAS
            true_dec = (combined_df["true_Dec_deg"].dropna() - ref_dec) * DEG_TO_MAS
            if not true_ra.empty:
                r1  = min(r1,  true_ra.min());  r99 = max(r99, true_ra.max())
                d1  = min(d1,  true_dec.min()); d99 = max(d99, true_dec.max())

        r_pad = max((r99 - r1) * 0.05, 0.1)  # at least 0.1 mas padding
        d_pad = max((d99 - d1) * 0.05, 0.1)
        ax_full_ast.set_xlim(r1 - r_pad, r99 + r_pad)
        ax_full_ast.set_ylim(d1 - d_pad, d99 + d_pad)

    # Zoomed limits: true track only, near peak
    if "true_RA_deg" in combined_df.columns:
        in_window = (combined_df["bjd"] >= t0 - zoom_half_width) & (combined_df["bjd"] <= t0 + zoom_half_width)
        window_df = combined_df[in_window]
        true_ra  = (window_df["true_RA_deg"].dropna()  - ref_ra)  * DEG_TO_MAS
        true_dec = (window_df["true_Dec_deg"].dropna() - ref_dec) * DEG_TO_MAS
        if not true_ra.empty:
            r_pad = max((true_ra.max()  - true_ra.min())  * 0.20, 0.1)
            d_pad = max((true_dec.max() - true_dec.min()) * 0.20, 0.1)
            ax_zoom_ast.set_xlim(true_ra.min()  - r_pad, true_ra.max()  + r_pad)
            ax_zoom_ast.set_ylim(true_dec.min() - d_pad, true_dec.max() + d_pad)
    ax_zoom_ast.set_title("Zoom Peak Astrometry")
    ax_zoom_ast.legend(fontsize=8, ncol=4, markerscale=1.5)

    # Anomaly zoomed limits: true track only, near anomaly
    if "true_RA_deg" in combined_df.columns:
        in_window_anom = (combined_df["bjd"] >= anomaly_center - anomaly_half_width) & (combined_df["bjd"] <= anomaly_center + anomaly_half_width)
        window_anom_df = combined_df[in_window_anom]
        true_ra_anom  = (window_anom_df["true_RA_deg"].dropna()  - ref_ra)  * DEG_TO_MAS
        true_dec_anom = (window_anom_df["true_Dec_deg"].dropna() - ref_dec) * DEG_TO_MAS
        if not true_ra_anom.empty:
            r_pad = max((true_ra_anom.max()  - true_ra_anom.min())  * 0.20, 0.1)
            d_pad = max((true_dec_anom.max() - true_dec_anom.min()) * 0.20, 0.1)
            ax_anom_ast.set_xlim(true_ra_anom.min()  - r_pad, true_ra_anom.max()  + r_pad)
            ax_anom_ast.set_ylim(true_dec_anom.min() - d_pad, true_dec_anom.max() + d_pad)
    if has_anom:
        ax_anom_ast.set_title("Zoom Anomaly Astrometry")
    else:
        ax_anom_ast.set_title("Tight Zoom Astrometry")
    ax_anom_ast.legend(fontsize=8, ncol=4, markerscale=1.5)

    # ---- Panel 3: variability signal (only when variability was injected) ----
    if has_var_panel:
        ax_var = fig.add_subplot(gs[n_var_row, :])

        primary_filt = combined_df.groupby("filt").size().idxmax()
        vgrp = combined_df[combined_df["filt"] == primary_filt].sort_values("bjd")
        t_v   = vgrp["bjd"].values
        
        # Calculate the isolated variability signal: fs1 * (variability_flux - 1.0)
        if "variability_flux" in vgrp.columns and vgrp["variability_flux"].notna().any():
            fs1_val = vgrp["fs1"].iloc[0] if "fs1" in vgrp.columns else 1.0
            var_signal = fs1_val * (vgrp["variability_flux"].values - 1.0)
            plot_label = f"{primary_filt} isolated var signal"
        elif "true_relative_flux_var" in vgrp.columns and "true_relative_flux" in vgrp.columns:
            var_signal = vgrp["true_relative_flux_var"].values - vgrp["true_relative_flux"].values
            plot_label = f"{primary_filt} true var signal (magnified)"
        else:
            # Fallback to measured difference if true columns are missing
            var_signal = vgrp["measured_relative_flux_var"].values - vgrp.get("measured_relative_flux", vgrp["measured_relative_flux_var"]).values
            plot_label = f"{primary_filt} measured var signal (magnified)"

        diffs_v  = np.diff(t_v)
        split_v  = np.where(diffs_v > 10.0)[0] + 1
        t_segs   = np.split(t_v, split_v)
        f_segs   = np.split(var_signal, split_v)

        col_var = FILT_COLORS.get(primary_filt, "#2c3e50")
        first = True
        for ts, fs in zip(t_segs, f_segs):
            valid = ~np.isnan(fs)
            if valid.sum() == 0:
                continue
            ax_var.plot(ts[valid], fs[valid], "-",
                        color=col_var, lw=0.8, alpha=0.8,
                        label=plot_label if first else "")
            first = False

        # Baseline is 0.0 for a difference plot
        ax_var.axhline(0.0, color="k", lw=0.8, ls=":", label="baseline (0.0)")

        flux_clean = var_signal[~np.isnan(var_signal)]
        if len(flux_clean) > 0:
            rms = float(np.std(flux_clean))
            pk  = float(np.max(np.abs(flux_clean)))
            ax_var.set_title(
                f"Variability Signal ({primary_filt})  "
                f"rms={rms:.5f}  peak-diff={pk:.5f}",
                fontsize=9
            )
        else:
            ax_var.set_title(f"Variability Signal ({primary_filt}) — no valid data", fontsize=9)

        ax_var.set_xlabel("BJD")
        ax_var.set_ylabel("Δ Relative flux")
        ax_var.legend(fontsize=8)
        ax_var.grid(True, ls=":", alpha=0.3)

# The rect parameter leaves the top 6% of the figure empty for your titles
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(plot_dir, f"{anon_name}_sanity.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Convert RMDC26 lightcurves to ML-ready Parquet format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Expects a YAML config file (--config, --sims-config, or --ms-config) with the structure:

  simulations:
    - event_list: /path/to/sim1_list.txt
      gulls_out_dir: /path/to/sim1/output
    - event_list: /path/to/sim2_list.txt
      gulls_out_dir: /path/to/sim2/output
  gulls_stars_dir: /path/to/shared/starfields   # optional top-level key
  sources_file: binary_gulls_surot2d_H2024_V2.sources # optional top-level key

All sims share the same starfields directory. Anonymous RMDC26_NNNNNN
names are assigned globally across all sims so every event in the
merged output file has a unique identifier.
"""
    )
    parser.add_argument("--config", "--sims-config", "--ms-config", help="Path to YAML configuration file.")
    parser.add_argument("--sim-id", help="The identifier of the simulation to run (from the 'simulations' list in the config).")
    parser.add_argument("--gulls-stars-dir", default=None, help="Shared starfields directory.")
    parser.add_argument("--output", default=None, help="Output parquet filename.")
    parser.add_argument("--full-output", default=None, help="Optional path to save the complete, unfiltered dataframe.")
    parser.add_argument("--add-variability", action="store_true", default=None, help="Inject stellar variability using butterpy.")
    parser.add_argument("--var-fraction", type=float, default=None, help="Fraction of events to inject variability into.")
    parser.add_argument("--chi2-threshold", type=float, default=None, help="Maximum delta chi2 threshold for variability.")
    parser.add_argument("--ndays", type=int, default=None, help="Number of days for butterpy simulation.")
    parser.add_argument("--write-var-lc-dir", default=None, help="Directory to save the modified variable lightcurve (.lc) files.")
    parser.add_argument("--var-metadata", default=None, help="Output path for the separate variability parameters CSV file.")
    parser.add_argument("--sanity-plots-dir", default=None, help="If set, write a diagnostic lightcurve + astrometry plot for every event to this directory.")
    parser.add_argument("--max-sanity-plots", type=int, default=None, help="Cap the number of sanity plots written (default: unlimited). Useful for large runs where writing thousands of PNGs is slow.")
    parser.add_argument("--n-workers", type=int, default=None, help="Total number of parallel workers (matches the SLURM array size). Default 1 = no parallelism.")
    parser.add_argument("--worker-index", type=int, default=None, help="0-based index of this worker (set to $SLURM_ARRAY_TASK_ID). Default 0.")
    args_namespace = parser.parse_args()

    # Load configuration from YAML and merge with command line arguments
    config_path = getattr(args_namespace, 'config', None) or \
                  getattr(args_namespace, 'sims_config', None) or \
                  getattr(args_namespace, 'ms_config', None)

    config_dict = load_config(args_namespace, config_path=config_path)

    # Ensure fallbacks for output and full_output are set in config_dict
    # so they are carried over to the final ConfigProxy.
    if config_dict.get('output') is None:
        config_dict['output'] = args_namespace.output
    if config_dict.get('full_output') is None:
        config_dict['full_output'] = args_namespace.full_output or config_dict.get('output')

    if config_dict.get('add_variability') and GullsButterpyInterface is None:
        raise ImportError(
            "GullsButterpyInterface could not be imported. "
            "Please ensure that the gulls_butterpy_interface repository is "
            "cloned and installed, or in your PYTHONPATH."
        )

    # -----------------------------------------------------------------------
    # Parse YAML config to get (event_list, gulls_out_dir) pairs
    # -----------------------------------------------------------------------
    if yaml is None:
        print("Error: PyYAML is not installed. Run: pip install pyyaml")
        sys.exit(1)

    simulations = config_dict.get('simulations', [])
    if args_namespace.sim_id:
        target_sim = next((s for s in simulations if s.get('name') == args_namespace.sim_id), None)
        if target_sim:
            # If sim-id is provided, only process this one
            sim_pairs = [
                (
                    str(target_sim['event_list']),
                    str(target_sim['dir']),
                    str(target_sim.get('fit_results_csv')) if 'fit_results_csv' in target_sim else None
                )
            ]
            # Update config_dict with target_sim values if not provided via CLI
            for k, v in target_sim.items():
                if k != 'name' and args_namespace.__dict__.get(k) is None:
                    config_dict[k] = v
            
            # Special mapping: parquet_output (YAML) -> output (CLI)
            if args_namespace.output is None and 'parquet_output' in target_sim:
                config_dict['output'] = target_sim['parquet_output']
        else:
            print(f"Error: Simulation ID '{args_namespace.sim_id}' not found in config.")
            sys.exit(1)
    else:
        sim_pairs = [
            (
                str(s['event_list']), 
                str(s['dir']), 
                str(s.get('fit_results_csv')) if 'fit_results_csv' in s else None
            )
            for s in simulations
        ]

    if not sim_pairs:
        print("Error: No simulations found in configuration.")
        sys.exit(1)

    class ConfigProxy:
        def __init__(self, d):
            for k, v in d.items():
                setattr(self, k, v)
            for k, v in args_namespace.__dict__.items():
                if not hasattr(self, k):
                    setattr(self, k, v)

    args = ConfigProxy(config_dict)

    print(f"Processing {len(sim_pairs)} simulation(s) using config: {config_path or 'No config file provided'}")

    # Seed for deterministic shuffling across workers
    ID_SHUFFLE_SEED = 42

    # Load all event-list DataFrames upfront
    all_metas = [pd.read_csv(el, sep=r'\s+', header=0) for el, _, _ in sim_pairs]
    
    # --- Truly Anonymous ID Mapping ---
    # Generate a shuffled list of IDs to decouple IDs from simulation order.
    # Use a fixed seed so every parallel worker generates the exact same mapping.
    total_events = sum(len(m) for m in all_metas)
    all_ids = np.arange(189, 189 + total_events)
    rng = np.random.default_rng(seed=ID_SHUFFLE_SEED)
    rng.shuffle(all_ids)

    # Slice shuffled IDs into per-simulation lists
    id_map = []
    cursor = 0
    for m in all_metas:
        length = len(m)
        id_map.append(all_ids[cursor : cursor + length])
        cursor += length

    # Define physical columns to extract from HDF5
    truth_map = {
        "u0lens1": "u0",
        "t0lens1": "t0",
        "tE_helio": "tE",
        "alpha": "alpha",
        "piE": "piE",
        "murel_helio": "murel",
        "rho": "rho",
        "thetaE": "thetaE",
        "Planet_0_q": "q",
        "Planet_0_s0": "s"
    }
    
    out_cols = [
        # Beginner-tier columns
        "name", "l_deg", "b_deg", "ra_deg", "dec_deg",
        "bjd", "filt", "flux_uJy", "flux_err_uJy", "extinction",
        "saturation_flag",
        # Experienced-tier addition: astrometry
        "measured_ra_deg", "measured_dec_deg",
        "measured_ra_err_deg", "measured_dec_err_deg",
        "obs_x", "obs_y", "obs_z",
        # NOTE: usevar and var_flux_signal are intentionally excluded — they reveal
        # which events had variability injected. Variability is baked into flux_uJy only.
    ]

    # Roman Season Windows (in Simulation_time)
    SEASONS = [
        (41.25, 111.74), (226.25, 296.75), (406.25, 476.75),
        (1322.25, 1392.75), (1502.25, 1572.75), (1687.25, 1757.75)
    ]

    src_list_path = os.path.join(args.gulls_stars_dir, args.sources_file)
    if not os.path.exists(src_list_path):
        print(f"Error: Source list not found at {src_list_path}")
        return
    src_list = pd.read_csv(src_list_path, sep=r'\s+', header=None)
    src_list.columns = ['field', 'l', 'b', 'l_sep', 'b_sep', 'solid_angle', 'filename']

    hdf_cache = {}
    cat_cache = {}
    all_dfs = []
    all_full_dfs = []
    name_manifest = []  # maps RMDC26_NNNNNN -> original sim identifiers
    flat_task_counter = -1  # incremented for every meta row; used for naming so all workers are consistent

    # Determine output path: partial file when n_workers > 1
    if args.n_workers > 1:
        output_base, output_ext = os.path.splitext(args.output)
        worker_output = f"{output_base}.part{args.worker_index:03d}{output_ext}"
        print(f"Worker {args.worker_index}/{args.n_workers}: output -> {worker_output}")
    else:
        worker_output = args.output

    if args.sanity_plots_dir is not None:
        if not _HAVE_MPL:
            print("Warning: matplotlib not available — sanity plots will be skipped.")
        else:
            os.makedirs(args.sanity_plots_dir, exist_ok=True)
            cap_msg = f" (capped at {args.max_sanity_plots})'" if args.max_sanity_plots else ""
            print(f"Sanity plots will be written to {args.sanity_plots_dir}/{cap_msg}")
    sanity_plot_count = 0

    if args.add_variability:
        for meta in all_metas:
            meta['has_var'] = False
        var_meta_records = []

    for sim_idx, ((event_list_path, gulls_out_dir, fit_results_path), meta) in enumerate(zip(sim_pairs, all_metas)):
        sim_label = f"Sim {sim_idx+1}/{len(sim_pairs)} ({os.path.basename(event_list_path)})"
        print(f"\n--- Processing {sim_label} ---")
        
        # Load fit results for this simulation if provided
        fit_results_df = None
        if fit_results_path is not None:
            if os.path.exists(fit_results_path):
                fit_results_df = pd.read_csv(fit_results_path)
                print(f"Loaded fit results from {fit_results_path}")
            else:
                print(f"Warning: Fit results file {fit_results_path} not found.")
                
        # Per-sim HDF5 cache keyed by (gulls_out_dir, runname) to avoid collisions
        # between sims that happen to share runnames
        sim_hdf_cache = {}

        for i, row in meta.iterrows():
            row_idx = meta.index.get_loc(i) # Get 0-based positional index
            flat_task_counter += 1

            # --- Worker assignment: skip events not belonging to this worker ---
            if args.n_workers > 1 and flat_task_counter % args.n_workers != args.worker_index:
                continue

            runname = row['runname']
            subrun = row['subrun']
            field = row['field']
            event_id = row['event']
            label = row['det_type'][:2]  # '1S' or '2S'

            extension = "det.lc"

            # Check nested runname subdirectory or direct subdirectory
            potential_lc_paths = [
                os.path.join(gulls_out_dir, runname, "lc"),
                os.path.join(gulls_out_dir, "lc")
            ]
            
            lc_full_path = None
            lc_name = f"{runname}_{subrun}_{field}_{event_id}.{extension}"  # Default fallback
            
            # Robustly try different extensions (.all.lc/.det.lc vs raw .lc)
            found_lc = False
            for p in potential_lc_paths:
                if not os.path.exists(p):
                    continue
                for ext in [extension, "all.lc", "lc"]:
                    test_name = f"{runname}_{subrun}_{field}_{event_id}.{ext}"
                    test_path = os.path.join(p, test_name)
                    if os.path.exists(test_path):
                        lc_full_path = test_path
                        lc_name = test_name
                        found_lc = True
                        break
                if found_lc:
                    break

            if lc_full_path is None:
                print(f"Skipping missing lightcurve: {lc_name}")
                continue

            # Load/Cache HDF5 (keyed per-sim to avoid runname collisions between sims)
            hdf_key = (gulls_out_dir, runname)
            if hdf_key not in sim_hdf_cache:
                potential_hdf_paths = [
                    os.path.join(gulls_out_dir, runname, "analysis", f"{runname}.out.hdf5"),
                    os.path.join(gulls_out_dir, "analysis", f"{runname}.out.hdf5")
                ]
                found_hdf = False
                for p in potential_hdf_paths:
                    if os.path.exists(p):
                        with pd.HDFStore(p, 'r') as store:
                            df_out = store.select('out')
                            q_col = 'Planet_0_q' if 'Planet_0_q' in df_out.columns else 'Planet_q'
                            sim_hdf_cache[hdf_key] = df_out[df_out[q_col] != np.inf]
                        found_hdf = True
                        break
                if not found_hdf:
                    print(f"Warning: HDF5 for {runname} not found.")
                    continue

            event_meta = sim_hdf_cache[hdf_key]
            event = event_meta[(event_meta['SubRun'] == subrun) & (event_meta['Field'] == field) & (event_meta['EventID'] == event_id)]
            if event.empty:
                print(f"Warning: Event {event_id} not found in HDF5 metadata for {runname}.")
                continue
            event = event.iloc[0]

            # Calculate Diagnostic Flags
            flatchi2 = event['ObsGroup_0_flatchi2'] if 'ObsGroup_0_flatchi2' in event else 1000.0
            delta_chi2_pspl = event['ObsGroup_0_chi2'] if 'ObsGroup_0_chi2' in event else 500.0
            t0_sim = event['t0lens1']
            
            is_low_significance = flatchi2 < 500
            is_in_season = any(start <= t0_sim <= end for start, end in SEASONS)
            is_out_of_season = not is_in_season

            # Load Lightcurve
            lc, lc_params = load_lightcurve(lc_full_path)

            # Exclude wide binary source events exceeding 330 mas (3 pixels at 110 mas/pixel)
            if "Source2_x_thE" in lc.columns and "Source_x_thE" in lc.columns:
                fs2 = lc_params.get("fs2", {})
                has_s2_flux = any(f_val > 1e-5 for f_val in fs2.values())
                if not has_s2_flux and "Source2_relative_flux" in lc.columns:
                    has_s2_flux = bool((lc["Source2_relative_flux"] > 1e-5).any())
                if has_s2_flux:
                    thE_mas = None
                    with open(lc_full_path, "r") as fh:
                        for line in fh:
                            if not line.startswith("#"):
                                break
                            if "#Astrometry_Frame:" in line:
                                parts = line.split()
                                for p in parts:
                                    if "thE_mas=" in p:
                                        try:
                                            thE_mas = float(p.split("=")[1])
                                        except:
                                            pass
                                break
                    if thE_mas is None:
                        thE_mas = 1.0
                    s1_x = lc["Source_x_thE"].iloc[0]
                    s1_y = lc["Source_y_thE"].iloc[0]
                    s2_x = lc["Source2_x_thE"].iloc[0]
                    s2_y = lc["Source2_y_thE"].iloc[0]
                    sep_thetaE = np.sqrt((s2_x - s1_x)**2 + (s2_y - s1_y)**2)
                    sep_mas = sep_thetaE * thE_mas
                    if sep_mas > 330.0:
                        print(f"Skipping wide binary event (separation = {sep_mas:.2f} mas > 330.0 mas): {lc_name}")
                        continue

            anon_name = f"RMDC26_{id_map[sim_idx][row_idx]:06d}"  # Now truly anonymous

            # Sanity plot call moved to AFTER magnitude conversion (see below)

            # Record the mapping so we can always trace back to the source
            name_manifest.append({
                "name":           anon_name,
                "sim_idx":        sim_idx + 1,
                "event_list":     event_list_path,
                "gulls_out_dir":  gulls_out_dir,
                "runname":        runname,
                "subrun":         subrun,
                "field":          field,
                "event_id":       event_id,
                "lc_name":        lc_name,
            })
            
            usevar = False
            if args.add_variability:
                # Create a standardized temporary file to handle variable whitespace
                # and different line formats gracefully in GullsButterpyInterface
                project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                temp_lc_dir = os.path.join(project_dir, 'scratch', 'temp_lc')
                os.makedirs(temp_lc_dir, exist_ok=True)
                temp_lc_path = os.path.join(temp_lc_dir, lc_name)
                
                normalize_and_write_headers(lc_full_path, temp_lc_path)
                
                g2bp = GullsButterpyInterface(
                    input_lightcurve_path=temp_lc_path,
                    output_directory=args.write_var_lc_dir or '',
                    ndays=args.ndays,
                    chi2_threshold=args.chi2_threshold,
                    var_fraction=args.var_fraction,
                )
                g2bp.draw_parameters()
                if g2bp.use_var_columns:
                    g2bp.create_butterpy_realization()
                    
                    # Slice the default wavelengths to match the number of filters/observatory codes present in the file
                    default_waves = [1.464, 0.869, 2.125, 1.464, 0.869, 2.125]
                    sliced_waves = default_waves[:len(g2bp.fs1_list)]
                    g2bp.apply_blackbody_to_spot_lc(band_waves=sliced_waves)
                    
                    if g2bp.N_sources == 1:
                        g2bp.apply_renormalized_flux_to_event()
                    elif g2bp.N_sources == 2:
                        g2bp.apply_renormalized_flux_to_event_2source()
                    
                    delta_chi2 = g2bp.get_delta_chi2()
                    
                    if g2bp.use_var_columns:
                        print(f"  [{anon_name}] Variability injected: delta_chi2 = {delta_chi2:.1f}")
                    else:
                        print(f"  [{anon_name}] Variability discarded (use_var_columns=False)")
                else:
                    g2bp.set_vars_tonan()
                    
                usevar = g2bp.use_var_columns
                meta.loc[i, 'has_var'] = usevar
                
                # Copy variability columns to lc dataframe BEFORE write_lightcurve_file
                # (which re-sorts the internal dataframe and would cause misalignment).
                # Use .values to do a positional assignment — avoids NaN-fill from any
                # index mismatch between lc (RangeIndex from read_csv) and g2bp.gulls_dataframe.
                lc["usevar"] = usevar
                lc["measured_relative_flux_var"] = g2bp.gulls_dataframe["measured_relative_flux_var"].values
                lc["measured_relative_flux_var_error"] = g2bp.gulls_dataframe["measured_relative_flux_var_error"].values
                # Also copy the noiseless variable flux so true_mag in sanity plots reflects variability
                if "true_relative_flux_var" in g2bp.gulls_dataframe.columns:
                    lc["true_relative_flux_var"] = g2bp.gulls_dataframe["true_relative_flux_var"].values
                if "variability_flux" in g2bp.gulls_dataframe.columns:
                    lc["variability_flux"] = g2bp.gulls_dataframe["variability_flux"].values

                # Write LC file if output directory is provided
                if args.write_var_lc_dir is not None:
                    os.makedirs(args.write_var_lc_dir, exist_ok=True)
                    g2bp.output_directory = args.write_var_lc_dir
                    g2bp.write_lightcurve_file()
                
                # Record detailed metadata
                var_meta_record = {
                    "runname": runname,
                    "subrun": subrun,
                    "field": field,
                    "event": event_id,
                    "name": anon_name,
                    "has_var": usevar,
                    "delta_chi2": g2bp.get_delta_chi2() if usevar else np.nan,
                    "activity_level": g2bp.parameters_array[0] if g2bp.parameters_array else np.nan,
                    "cycle_period": g2bp.parameters_array[1] if g2bp.parameters_array else np.nan,
                    "cycle_overlap": g2bp.parameters_array[2] if g2bp.parameters_array else np.nan,
                    "min_lat": g2bp.parameters_array[3] if g2bp.parameters_array else np.nan,
                    "max_lat": g2bp.parameters_array[4] if g2bp.parameters_array else np.nan,
                    "period": g2bp.parameters_array[5] if g2bp.parameters_array else np.nan,
                    "inclination": g2bp.parameters_array[6] if g2bp.parameters_array else np.nan,
                    "spot_lifetime": g2bp.parameters_array[7] if g2bp.parameters_array else np.nan,
                    "shear": g2bp.parameters_array[8] if g2bp.parameters_array else np.nan,
                    "source_teff": g2bp.parameters_array[9] if g2bp.parameters_array else np.nan,
                    "spot_teff": g2bp.parameters_array[10] if g2bp.parameters_array else np.nan,
                    "ndays": g2bp.ndays if g2bp.parameters_array else np.nan,
                    "days_offset": g2bp.days_offset if g2bp.parameters_array else np.nan
                }
                var_meta_records.append(var_meta_record)
                
                # Clean up temp standardized lc file
                if os.path.exists(temp_lc_path):
                    os.remove(temp_lc_path)
            else:
                lc["usevar"] = False


            lc["name"] = anon_name
            lc["label"] = label
            lc["filt"] = lc["observatory_code"].map(OBS_TO_FILT)
            lc["l_deg"] = event["galactic_l"]
            lc["b_deg"] = event["galactic_b"]
            lc["ra_deg"], lc["dec_deg"] = lb2rd(event["galactic_l"], event["galactic_b"])
            
            lc["is_low_significance"] = is_low_significance
            lc["delta_chi2_pspl"] = delta_chi2_pspl
            lc["is_out_of_season"] = is_out_of_season

            # Add physical parameters

            for hdf_col, truth_col in truth_map.items():
                if hdf_col in event:
                    lc[truth_col] = event[hdf_col]
                else:
                    lc[truth_col] = np.nan

            # Load/Cache Catalog for Extinction
            cat_fn = src_list[src_list['field'] == field]['filename'].values[0]
            event_AKs = 0.0
            catalog_found = False

            if cat_fn not in cat_cache:
                cat_path = os.path.join(args.gulls_stars_dir, cat_fn)
                if os.path.exists(cat_path):
                    cat_cache[cat_fn] = pd.read_csv(cat_path, sep=r'\s+', header=0)
                    catalog_found = True
                else:
                    print(f"Warning: Catalog file {cat_fn} not found. Defaulting A_Ks to 0.0.")
            else:
                catalog_found = True
                
            if catalog_found:
                cat = cat_cache[cat_fn]
                src_id_col = 'Source_ID' if 'Source_ID' in event.index else 'SourceID'
                src_id = int(event[src_id_col])
                match = cat[cat['ID'] == src_id]
                if not match.empty:
                    event_AKs = match['A_Ks'].values[0]
                else:
                    print(f"Warning: Source {src_id} not found in catalog {cat_fn}. Defaulting A_Ks to 0.0.")

            F_min = lc["measured_relative_flux"].min()
            if args.add_variability and "measured_relative_flux_var" in lc.columns:
                F_min_var = lc["measured_relative_flux_var"].min()
            else:
                F_min_var = np.nan

            event_dfs = []
            is_glitched = False
            for filt_name, lc_filt in lc.groupby("filt"):
                lc_filt = lc_filt.copy().reset_index(drop=True)
                fs1 = lc_params["fs1"][filt_name]
                fs2 = lc_params["fs2"][filt_name]
                ms1 = lc_params["mag_src1"][filt_name]
                ms2 = lc_params["mag_src2"][filt_name]
                
                # The header gives ms1 (mag of source 1) and fs1 (fraction of source 1 flux relative to total unmagnified flux)
                m0 = ms1 + 2.5*np.log10(fs1)
                lc_filt["m0"] = m0
                lc_filt["fs1"] = fs1
                
                # Source Magnitudes
                lc_filt["mag_source1"] = ms1
                lc_filt["mag_source2"] = ms2 if fs2 > 0 else np.nan
                
                # Lens Magnitudes from HDF5
                hdf_filt_map = {"F146": "W146", "F087": "Z087", "F213": "K213"}
                h_filt = hdf_filt_map.get(filt_name)
                m_lens = event[f"Lens_{h_filt}"] if h_filt and f"Lens_{h_filt}" in event else np.nan
                lc_filt["mag_lens"] = m_lens
                
                # Ambient background magnitude calculation
                if not np.isnan(m_lens):
                    f_lens = 10**(0.4 * (m0 - m_lens))
                else:
                    f_lens = 0.0
                    
                f_ambient = 1.0 - fs1 - fs2 - f_lens
                if f_ambient > 1e-6:
                    lc_filt["mag_ambient"] = m0 - 2.5*np.log10(f_ambient)
                else:
                    lc_filt["mag_ambient"] = np.nan
     
                # No shifting, just evaluate
                if F_min < 0:
                    lc_filt["mag_novar"], lc_filt["mag_err_novar"] = calc_shifted_mag(lc_filt["measured_relative_flux"], lc_filt["measured_relative_flux_error"], ms1, fs1)
                else:
                    lc_filt["mag_novar"], lc_filt["mag_err_novar"] = calc_mag(lc_filt["measured_relative_flux"], lc_filt["measured_relative_flux_error"], ms1, fs1)
                
                if "true_relative_flux" in lc_filt.columns:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        f_safe = np.maximum(lc_filt["true_relative_flux"], 1e-5)
                        lc_filt["true_mag_novar"] = (ms1 + 2.5 * np.log10(fs1) - 2.5 * np.log10(f_safe))
                
                # Define true_mag for sanity plots
                true_flux_col = None
                if args.add_variability and lc_filt["usevar"].iloc[0] and "true_relative_flux_var" in lc_filt.columns:
                    true_flux_col = "true_relative_flux_var"
                elif "true_relative_flux" in lc_filt.columns:
                    true_flux_col = "true_relative_flux"
                    
                if true_flux_col is not None:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        f_safe = np.maximum(lc_filt[true_flux_col], 1e-5)
                        lc_filt["true_mag"] = (ms1 + 2.5 * np.log10(fs1) - 2.5 * np.log10(f_safe))

                if args.add_variability and lc_filt["usevar"].iloc[0]:
                    flux_col     = "measured_relative_flux_var"
                    flux_err_col = "measured_relative_flux_var_error"
                else:
                    flux_col     = "measured_relative_flux"
                    flux_err_col = "measured_relative_flux_error"

                # Convert to physical flux density (μJy, AB system).
                # Formula: F[μJy] = 3.631e9 × 10^(-m0/2.5) × relative_flux
                # m0 is an AB mag, so the conversion is exact and filter-independent —
                # the filter calibration is already encoded in m0 from the .lc header.
                scale_uJy = 3.631e9 * 10**(-m0 / 2.5)
                lc_filt["flux_uJy"]     = scale_uJy * lc_filt[flux_col].values
                lc_filt["flux_err_uJy"] = scale_uJy * lc_filt[flux_err_col].values

                # Handle potential NaN values in flux_err_uJy arising from division-by-zero
                # in the variability pipeline's fractional error calculation when relative flux is 0.
                nan_mask = np.isnan(lc_filt["flux_err_uJy"])
                if nan_mask.any():
                    lc_filt.loc[nan_mask, "flux_err_uJy"] = scale_uJy * lc_filt.loc[nan_mask, "measured_relative_flux_error"]
                # Negative flux values are kept as-is — they are physically meaningful
                # (sky-noise-dominated epochs) and require no clipping or shifting.

                # mag/mag_err still computed for secrets output and sanity plots.
                lc_filt["mag"], lc_filt["mag_err"] = calc_mag(
                    lc_filt[flux_col], lc_filt[flux_err_col], ms1, fs1
                )

                # Check for glitches: saturation only (mag/flux checks removed).
                is_glitched = bool((lc_filt["saturation_flag"] > 0).any())

                lc_filt["extinction"] = AKs_ARoman(event_AKs, filt_name)
                lc_filt.rename(columns={
                    "BJD": "bjd",
                    "parallax_shift_x": "obs_x",
                    "parallax_shift_y": "obs_y",
                    "parallax_shift_z": "obs_z"
                }, inplace=True)
                
                ra_col = "measured_RA_deg"
                dec_col = "measured_Dec_deg"
                ra_err_col = "measured_RA_error_deg"
                dec_err_col = "measured_Dec_error_deg"
                
                if ra_col in lc_filt.columns:
                    lc_filt.rename(columns={
                        ra_col: "measured_ra_deg",
                        dec_col: "measured_dec_deg",
                        ra_err_col: "measured_ra_err_deg",
                        dec_err_col: "measured_dec_err_deg"
                    }, inplace=True)
                else:
                    lc_filt["measured_ra_deg"] = np.nan
                    lc_filt["measured_dec_deg"] = np.nan
                    lc_filt["measured_ra_err_deg"] = np.nan
                    lc_filt["measured_dec_err_deg"] = np.nan
                
                # These are event-level flags
                lc_filt["delta_chi2_pspl"] = delta_chi2_pspl

                # Ensure saturation_flag is present even if absent from the raw .lc file
                if "saturation_flag" not in lc_filt.columns:
                    lc_filt["saturation_flag"] = np.nan

                # Variability signal: additive component in relative flux units.
                if args.add_variability and "measured_relative_flux_var" in lc_filt.columns:
                    lc_filt["var_flux_signal"] = (
                        lc_filt["measured_relative_flux_var"].values
                        - lc_filt["measured_relative_flux"].values
                    )
                else:
                    lc_filt["var_flux_signal"] = np.nan

                event_dfs.append(lc_filt)
            
            if event_dfs:
                combined_event_df = pd.concat(event_dfs, ignore_index=True)
                combined_event_df["is_glitched"] = is_glitched

                # Sanity plot in magnitude space, after full conversion
                if args.sanity_plots_dir is not None and _HAVE_MPL:
                    do_plot = (args.max_sanity_plots is None or sanity_plot_count < args.max_sanity_plots)
                    if do_plot:
                        # Match with fit results if loaded
                        fit_row = None
                        if fit_results_df is not None:
                            match = fit_results_df[fit_results_df["filename"] == lc_name]
                            if not match.empty:
                                fit_row = match.iloc[0]
                        make_sanity_plot(anon_name, lc_name, combined_event_df, args.sanity_plots_dir,
                                         usevar=usevar, fit_row=fit_row)
                        sanity_plot_count += 1

                all_dfs.append(combined_event_df[out_cols])
                all_full_dfs.append(combined_event_df)  # full unfiltered — written to --full-output

    # --- Shuffle at the event level so events from different sims are
    # interleaved randomly (observations within each event stay together). ---
    import gc
    if all_dfs:
        final_df = pd.concat(all_dfs, ignore_index=True)
        all_dfs.clear()  # Free memory of individual dataframes immediately
        gc.collect()

        # Fix: Convert to numpy array to avoid ArrowStringArray shuffling warning
        unique_names = np.array(final_df["name"].unique())
        rng = np.random.default_rng(seed=42)
        rng.shuffle(unique_names)
        name_order = {name: idx for idx, name in enumerate(unique_names)}
        
        final_df = final_df.iloc[
            final_df["name"].map(name_order).argsort(kind="stable")
        ].reset_index(drop=True)
        gc.collect()
    else:
        final_df = pd.DataFrame()
        name_order = {}

    # --- Write part parquet (always, even if empty) ---
    final_df.to_parquet(worker_output, engine="pyarrow")
    n_sims = len(sim_pairs)
    print(f"\nSuccessfully saved {len(final_df)} observations from {n_sims} sim(s) to {worker_output}")
    print(f"Total unique events in this part: {len(final_df['name'].unique())}")
    if args.n_workers > 1:
        print(f"  (part {args.worker_index}/{args.n_workers} — merge parts with merge_parquet_parts.py when all workers finish)")

    # --- Full (secrets) output ---
    if args.full_output:
        if all_full_dfs:
            full_df = pd.concat(all_full_dfs, ignore_index=True)
            all_full_dfs.clear()  # Free memory of individual dataframes immediately
            gc.collect()
            
            # Apply the same event-level shuffle so names align with the challenge file
            full_df = full_df.iloc[
                full_df["name"].map(name_order).argsort(kind="stable")
            ].reset_index(drop=True)
            gc.collect()
        else:
            full_df = pd.DataFrame()
        if args.n_workers > 1:
            full_base, full_ext = os.path.splitext(args.full_output)
            full_worker_output = f"{full_base}.part{args.worker_index:03d}{full_ext}"
        else:
            full_worker_output = args.full_output
        full_df.to_parquet(full_worker_output, engine="pyarrow")
        print(f"Full secrets output saved to {full_worker_output} ({len(full_df['name'].unique())} events, {len(full_df.columns)} columns)")

    # Write name manifest for this worker (always, even if empty)
    output_base, _ = os.path.splitext(worker_output)
    manifest_path = f"{output_base}_name_manifest.csv"
    pd.DataFrame(name_manifest).to_csv(manifest_path, index=False)
    print(f"Name manifest written to {manifest_path}")

    if args.sanity_plots_dir is not None:
        print(f"Sanity plots written to {args.sanity_plots_dir}/")

    if args.add_variability:
        # Save updated event list(s) in-place with has_var column

        # Save separate variability metadata
        if args.var_metadata:
            var_meta_path = args.var_metadata
        else:
            output_base, _ = os.path.splitext(args.output)
            var_meta_path = f"{output_base}_var_meta.csv"

        if var_meta_records:
            pd.DataFrame(var_meta_records).to_csv(var_meta_path, index=False)
            print(f"Successfully saved variability metadata to {var_meta_path}")
    else:
        print("No data processed.")


if __name__ == "__main__":
    main()
