"""Historical descriptors for the prototype-routed backbone."""
from typing import List,Tuple
import numpy as np
import torch
EPS=1e-8
CALENDAR_COLS={"Year","Month","Day","Hour","Minute"}

def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def safe_std(x: np.ndarray, axis=None, keepdims=False):
    s = np.std(x, axis=axis, keepdims=keepdims)
    return np.where(s < EPS, 1.0, s)

def linear_slope(X: np.ndarray) -> np.ndarray:
    n, t, f = X.shape
    tau = np.arange(t, dtype=np.float32)
    tau = (tau - tau.mean()) / (tau.std() + EPS)
    num = np.sum(X * tau[None, :, None], axis=1)
    den = np.sum(tau ** 2) + EPS
    return (num / den).astype(np.float32)

def fft_dynamic(X: np.ndarray, dynamic_indices: List[int], top_k: int) -> np.ndarray:
    if top_k <= 0 or len(dynamic_indices) == 0:
        return np.empty((X.shape[0], 0), dtype=np.float32)

    feats = []
    for idx in dynamic_indices:
        z = X[:, :, idx]
        spec = np.fft.rfft(z, axis=1)
        mag = np.abs(spec).astype(np.float32)
        mag = mag[:, 1:top_k + 1]
        if mag.shape[1] < top_k:
            pad = np.zeros((mag.shape[0], top_k - mag.shape[1]), dtype=np.float32)
            mag = np.concatenate([mag, pad], axis=1)
        feats.append(mag)

    return np.concatenate(feats, axis=1).astype(np.float32)

def calendar_cyclic(ds, X: np.ndarray, use_cyclic: bool) -> np.ndarray:
    if not use_cyclic:
        return np.empty((X.shape[0], 0), dtype=np.float32)

    out = []
    col_map = ds.column_map

    if "Hour" in col_map:
        hour_norm = X[:, -1, col_map["Hour"]]
        mean = ds.metadata["normalization"]["mean"]["Hour"]
        std = ds.metadata["normalization"]["std_used"]["Hour"]
        hour = np.mod(hour_norm * std + mean, 24.0)
        out.append(np.sin(2 * np.pi * hour / 24.0)[:, None])
        out.append(np.cos(2 * np.pi * hour / 24.0)[:, None])

    if "Month" in col_map:
        month_norm = X[:, -1, col_map["Month"]]
        mean = ds.metadata["normalization"]["mean"]["Month"]
        std = ds.metadata["normalization"]["std_used"]["Month"]
        month = np.mod(month_norm * std + mean - 1.0, 12.0) + 1.0
        out.append(np.sin(2 * np.pi * month / 12.0)[:, None])
        out.append(np.cos(2 * np.pi * month / 12.0)[:, None])

    if not out:
        return np.empty((X.shape[0], 0), dtype=np.float32)

    return np.concatenate(out, axis=1).astype(np.float32)

def make_tuned_features(ds, X: np.ndarray, feature_params: dict) -> np.ndarray:
    """
    Input:
        X: [N, 96, 11], already normalized.

    Tuned feature construction for PRR-edRVFL base.
    The residual encoder receives the ordered input sequence separately.
    """
    input_cols = ds.input_columns
    dynamic_indices = [i for i, c in enumerate(input_cols) if c not in CALENDAR_COLS]

    blocks = []

    # Flattened history is kept because it preserves the autoregressive sequence.
    if feature_params["use_flat"]:
        blocks.append(X.reshape(X.shape[0], -1).astype(np.float32))

    if feature_params["use_mean"]:
        blocks.append(X.mean(axis=1).astype(np.float32))

    if feature_params["use_std"]:
        blocks.append(X.std(axis=1).astype(np.float32))

    if feature_params["use_minmax"]:
        blocks.append(X.min(axis=1).astype(np.float32))
        blocks.append(X.max(axis=1).astype(np.float32))

    if feature_params["use_last"]:
        blocks.append(X[:, -1, :].astype(np.float32))

    if feature_params["use_slope"]:
        blocks.append(linear_slope(X))

    fft = fft_dynamic(X, dynamic_indices, int(feature_params["fft_top_k"]))
    if fft.shape[1] > 0:
        blocks.append(fft)

    cyc = calendar_cyclic(ds, X, bool(feature_params["use_cyclic"]))
    if cyc.shape[1] > 0:
        blocks.append(cyc)

    if not blocks:
        raise RuntimeError("No feature block was selected.")

    Phi = np.concatenate(blocks, axis=1).astype(np.float32)

    if not np.isfinite(Phi).all():
        raise ValueError("Feature matrix contains NaN or Inf.")

    return Phi

def fit_standardizer(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd = np.where(sd < EPS, 1.0, sd).astype(np.float32)
    return mu, sd

def apply_standardizer(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd).astype(np.float32)

def residual_loss(pred, direction, magnitude, target, direction_w: float, magnitude_w: float):
    target_dir = torch.sign(target)
    target_mag = torch.abs(target)

    main = torch.mean((pred - target) ** 2)
    dloss = torch.mean((direction - target_dir) ** 2)
    mloss = torch.mean((magnitude - target_mag) ** 2)

    return main + float(direction_w) * dloss + float(magnitude_w) * mloss
