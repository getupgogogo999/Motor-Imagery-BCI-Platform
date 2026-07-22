"""
Euclidean Alignment（欧氏对齐）— 跨受试者域适应

对每个受试者用其协方差均值做白化：X' = R^{-1/2} X
使不同受试者的二阶统计量对齐，是 BCI 跨人少样本校准的常用前置步骤。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def trial_covariances(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """X: (n_trials, n_channels, n_times) → covs (n_trials, n_channels, n_channels)."""
    X = np.asarray(X, dtype=np.float64)
    n, c, t = X.shape
    # center each trial
    Xc = X - X.mean(axis=-1, keepdims=True)
    covs = np.einsum("nct,ndt->ncd", Xc, Xc) / max(t - 1, 1)
    eye = np.eye(c) * eps
    return covs + eye


def mean_covariance(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """受试者级平均协方差（算术均值，经典 EA）。"""
    return trial_covariances(X, eps=eps).mean(axis=0)


def invsqrtm(R: np.ndarray) -> np.ndarray:
    """对称矩阵的 R^{-1/2}。"""
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.clip(eigvals, 1e-12, None)
    return (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T


def apply_alignment(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """用参考协方差 R 白化试次。"""
    W = invsqrtm(R)
    return np.einsum("cd,ndt->nct", W, X)


def align_by_groups(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    ref_by_group: Optional[Dict[str, np.ndarray]] = None,
    fit_groups: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    按 group（受试者 ID）分别估计 R 并白化。

    - fit_groups: 仅这些组估计 R；其余组必须在 ref_by_group 中已有，
      或用自身数据估计（target 校准池）。
    """
    X = np.asarray(X, dtype=np.float64)
    groups = np.asarray(groups)
    refs = dict(ref_by_group or {})

    unique = [str(g) for g in np.unique(groups)]
    to_fit = fit_groups if fit_groups is not None else unique

    for g in to_fit:
        mask = groups == g
        if mask.sum() == 0:
            continue
        refs[g] = mean_covariance(X[mask])

    X_out = np.empty_like(X)
    for g in unique:
        mask = groups == g
        if g not in refs:
            # 极端情况：用该组自身估计
            refs[g] = mean_covariance(X[mask])
        X_out[mask] = apply_alignment(X[mask], refs[g])

    return X_out, y, refs
