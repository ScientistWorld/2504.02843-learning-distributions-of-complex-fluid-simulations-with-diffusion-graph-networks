"""Method-agnostic metrics for the Ellipse distribution benchmark."""

from __future__ import annotations

import numpy as np
from ot import dist, emd2


def r2_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    mask = target != target.mean()
    residual = np.square(target[mask] - pred[mask]).sum()
    total = np.square(target[mask] - target[mask].mean()).sum()
    return float(1.0 - residual / total)


def samples_r2_accuracy(prediction: np.ndarray, target: np.ndarray) -> list[float]:
    if prediction.ndim == 2:
        prediction = prediction[:, :, None]
    if target.ndim == 2:
        target = target[:, :, None]
    scores = []
    for sample_id in range(prediction.shape[1]):
        sample = prediction[:, sample_id, :]
        scores.append(max(r2_accuracy(sample, target[:, t, :]) for t in range(target.shape[1])))
    return scores


def ensemble_mean_r2(prediction: np.ndarray, target: np.ndarray) -> float:
    if prediction.ndim == 2:
        prediction = prediction[:, :, None]
    if target.ndim == 2:
        target = target[:, :, None]
    return r2_accuracy(prediction.mean(axis=1), target.mean(axis=1))


def ensemble_std_mae(prediction: np.ndarray, target: np.ndarray) -> float:
    if prediction.ndim == 2:
        prediction = prediction[:, :, None]
    if target.ndim == 2:
        target = target[:, :, None]
    return float(np.mean(np.abs(prediction.std(axis=1) - target.std(axis=1))))


def graph_w2_distance(prediction: np.ndarray, target: np.ndarray) -> float:
    if prediction.ndim == 2:
        prediction = prediction[:, :, None]
    if target.ndim == 2:
        target = target[:, :, None]
    pred_points = prediction.transpose(1, 2, 0).reshape(prediction.shape[1], -1)
    target_points = target.transpose(1, 2, 0).reshape(target.shape[1], -1)
    cost_matrix = dist(target_points, pred_points, metric="sqeuclidean")
    return float(np.sqrt(emd2([], [], cost_matrix)))
