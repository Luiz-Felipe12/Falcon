"""Metrics for evaluating binary predictions over all RAC1P categories."""
import numpy as np

from decomposition_analysis.multiseed_metrics import decomposition_row


def all_race_row(y_true, y_pred, race):
    row = decomposition_row(y_true, y_pred, race)
    if row["check_abs_err"] > 1e-8:
        raise AssertionError("decomposicao de raca nao fecha")
    means = {int(g): float(np.mean(np.asarray(y_pred)[race == g])) for g in np.unique(race)}
    row["max_pairwise_prediction_gap"] = max(means.values()) - min(means.values())
    row["race_group_means"] = repr(means)
    return row


def binary_gap(y_true, y_pred, z):
    row = decomposition_row(y_true, y_pred, z)
    return row["m_g1"] - row["m_g0"]
