"""
Trajectory evaluation toolkit: Absolute Trajectory Error (ATE) and Relative Pose Error (RPE).
Implements Horn/Umeyama closed-form rigid alignment and SE(3) error statistics.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class TrajectoryMetrics:
    rmse: float
    mean: float
    median: float
    std: float
    min_err: float
    max_err: float
    error_values: np.ndarray


def _require_xyz(positions: np.ndarray, name: str) -> None:
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3).")


def _finite_float_xyz(positions: np.ndarray, name: str) -> np.ndarray:
    # Subtracting integer positions before converting can wrap, even for
    # small coordinates. Metrics use floating-point real coordinates.
    if positions.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric coordinates.")
    result = positions.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite coordinates.")
    return result


def align_umeyama(model: np.ndarray, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute rigid transformation [R, t, s] aligning data to model using Umeyama algorithm.
    model, data: arrays of shape (N, 3).
    Returns R (3, 3), t (3,), scale (float).
    """
    _require_xyz(model, "Model positions")
    _require_xyz(data, "Data positions")
    n = model.shape[0]
    if n != data.shape[0] or n < 3:
        raise ValueError("Umeyama alignment requires at least 3 corresponding points.")

    model = _finite_float_xyz(model, "Model positions")
    data = _finite_float_xyz(data, "Data positions")

    mu_m = np.mean(model, axis=0)
    mu_d = np.mean(data, axis=0)

    model_centered = model - mu_m
    data_centered = data - mu_d

    sigma_d_sq = np.sum(data_centered ** 2) / n

    # Cross-covariance matrix H = data^T * model
    H = (data_centered.T @ model_centered) / n

    U, S, Vt = np.linalg.svd(H)

    # Reflection correction
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])

    R = Vt.T @ D @ U.T
    scale = 1.0 # Rigid SE(3) alignment without scale dilation
    t = mu_m - scale * (R @ mu_d)

    return R, t, scale


def evaluate_ate(
    estimated_traj: np.ndarray,
    ground_truth_traj: np.ndarray,
    align: bool = True,
) -> TrajectoryMetrics:
    """
    Compute Absolute Trajectory Error (ATE) between estimated and ground truth positions.
    Positions are arrays of shape (N, 3).
    """
    _require_xyz(estimated_traj, "Estimated trajectory")
    _require_xyz(ground_truth_traj, "Ground truth trajectory")
    n = min(len(estimated_traj), len(ground_truth_traj))
    if n == 0:
        raise ValueError("ATE requires at least one corresponding point.")
    est = _finite_float_xyz(estimated_traj[:n], "Estimated trajectory")
    gt = _finite_float_xyz(ground_truth_traj[:n], "Ground truth trajectory")

    if align:
        R, t, _ = align_umeyama(gt, est)
        aligned_est = (R @ est.T).T + t
    else:
        aligned_est = est

    errors = np.linalg.norm(aligned_est - gt, axis=1)

    return TrajectoryMetrics(
        rmse=float(np.sqrt(np.mean(errors ** 2))),
        mean=float(np.mean(errors)),
        median=float(np.median(errors)),
        std=float(np.std(errors)),
        min_err=float(np.min(errors)),
        max_err=float(np.max(errors)),
        error_values=errors,
    )


def evaluate_rpe(
    estimated_traj: np.ndarray,
    ground_truth_traj: np.ndarray,
    delta_frames: int = 1,
) -> TrajectoryMetrics:
    """
    Compute Relative Pose Error (RPE) drift per delta_frames interval.
    """
    if (isinstance(delta_frames, (bool, np.bool_))
            or not isinstance(delta_frames, Integral) or delta_frames < 1):
        raise ValueError("Relative delta frames must be a positive integer.")
    _require_xyz(estimated_traj, "Estimated trajectory")
    _require_xyz(ground_truth_traj, "Ground truth trajectory")
    n = min(len(estimated_traj), len(ground_truth_traj))
    if n <= delta_frames:
        raise ValueError("Trajectory shorter than relative delta frames.")

    step = int(delta_frames)
    est = _finite_float_xyz(estimated_traj[:n], "Estimated trajectory")
    gt = _finite_float_xyz(ground_truth_traj[:n], "Ground truth trajectory")
    delta_est = est[step:] - est[:-step]
    delta_gt = gt[step:] - gt[:-step]
    arr = np.linalg.norm(delta_est - delta_gt, axis=1)

    return TrajectoryMetrics(
        rmse=float(np.sqrt(np.mean(arr ** 2))),
        mean=float(np.mean(arr)),
        median=float(np.median(arr)),
        std=float(np.std(arr)),
        min_err=float(np.min(arr)),
        max_err=float(np.max(arr)),
        error_values=arr,
    )
