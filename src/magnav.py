"""Aeromagnetic compensation demo on the DAF-MIT MagNav open flight data (Flt1003).

Goal: predict the aircraft's own magnetic field at cabin magnetometer Mag 2 and
subtract it, so Mag 2 agrees with the clean tail-stinger reference (Mag 1).

    interference y = mag_2_uc - mag_1_c

Earth's core field, diurnal variation and crustal anomaly are (almost) common to
both sensors and cancel in the difference; what is left is the aircraft field.

Methods compared on a held-out flight line (never seen in training):
    1. Offset only   : subtract the mean interference from training (naive baseline)
    2. Tolles-Lawson : 18-term physics model fit by (ridge) least squares
    3. Neural net    : MLP on TL terms + attitude + currents/voltages
    4. TL + NN       : MLP learns what Tolles-Lawson leaves behind
"""
from __future__ import annotations

import h5py
import numpy as np
from scipy.signal import butter, filtfilt

FS = 10.0  # Hz, sampling rate of the 2020 SGL data

# Flight lines of Flt1003 (see data/readmes/Flt1003_readme.txt).
# 1003.10 is withheld by the dataset authors as hold-out test data.
TRAIN_LINES = [1003.02, 1003.04]   # Eastern Ontario free-fly, 400 m and 800 m
TEST_LINE = 1003.08                # Renfrew free-fly, 400 m: a different area
VAL_FRACTION = 0.2                 # last 20 % of line 1003.04 (contiguous block)


def load(path: str) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        return {k: f[k][()] for k in f.keys() if f[k].shape != ()}


def clean_mask(d: dict, pad_s: float = 1.0) -> np.ndarray:
    """True for usable samples. Drops Mag 2 dropouts (readme: signal lost at
    ~180 deg heading during manoeuvres) and +/- pad_s seconds around them."""
    bad = (d["mag_2_uc"] < 40_000) | ~np.isfinite(d["mag_2_uc"])
    pad = int(pad_s * FS)
    if pad and bad.any():
        bad = np.convolve(bad.astype(float), np.ones(2 * pad + 1), "same") > 0
    return ~bad


def lowpass(x: np.ndarray, cutoff_hz: float = 1.0, order: int = 4) -> np.ndarray:
    b, a = butter(order, cutoff_hz / (FS / 2), btype="low")
    return filtfilt(b, a, x, axis=0)


def tl_terms(bx: np.ndarray, by: np.ndarray, bz: np.ndarray) -> np.ndarray:
    """Tolles-Lawson design matrix from a vector fluxgate (one row per sample).

    permanent (3): cx, cy, cz                       - fixed magnetisation of the airframe
    induced   (6): Bt * ci*cj (i<=j)                - Earth's field magnetises the airframe
    eddy      (9): Bt * ci * d(cj)/dt               - currents induced as the aircraft rotates
    """
    bx, by, bz = (lowpass(v) for v in (bx, by, bz))
    bt = np.sqrt(bx**2 + by**2 + bz**2)
    c = np.stack([bx / bt, by / bt, bz / bt], axis=1)
    dc = np.gradient(c, 1 / FS, axis=0)
    perm = c
    ind = np.stack([bt * c[:, i] * c[:, j] for i in range(3) for j in range(i, 3)], axis=1)
    eddy = np.stack([bt * c[:, i] * dc[:, j] for i in range(3) for j in range(3)], axis=1)
    return np.hstack([perm, ind, eddy])


def extra_features(d: dict) -> tuple[np.ndarray, list[str]]:
    """Inputs the NN may use beyond TL: attitude, rates and electrical sensors.
    Deliberately excludes time, position and altitude so the model cannot
    memorise *where* it is - it has to learn *why* the field changes."""
    names = [k for k in sorted(d) if k.startswith(("cur_", "vol_"))]
    names += ["ins_pitch", "ins_roll", "pitch_rate", "roll_rate", "yaw_rate"]
    cols = [d[k] for k in names]
    yaw = np.deg2rad(d["ins_yaw"])
    cols += [np.sin(yaw), np.cos(yaw)]
    names += ["sin_yaw", "cos_yaw"]
    return np.stack(cols, axis=1).astype(float), names


def splits(d: dict, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean index arrays. Split by flight line / contiguous block, never at
    random: neighbouring 10 Hz samples are almost identical, so a random split
    would leak the test set into training."""
    line = np.round(d["line"], 2)
    tr = np.isin(line, TRAIN_LINES) & mask
    val = np.zeros_like(tr)
    idx4 = np.flatnonzero((line == 1003.04) & mask)
    cut = idx4[int(len(idx4) * (1 - VAL_FRACTION))]
    val[idx4[idx4 >= cut]] = True
    tr &= ~val
    te = (line == TEST_LINE) & mask
    return {"train": tr, "val": val, "test": te}


def ridge_fit(A: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Least squares with intercept and a small ridge penalty (the 18 TL terms
    are strongly collinear). Columns are standardised before fitting."""
    mu, sd = A.mean(0), A.std(0) + 1e-12
    Z = (A - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + lam * len(y) * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return w, ym, mu, sd


def ridge_predict(A, w, ym, mu, sd):
    return ((A - mu) / sd) @ w + ym


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e**2)))
