"""Shared checks on the columns a table is expected to have."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# intervals from fewer independent units than this come with a warning
FEW_UNITS = 20


def check_columns(data, columns):
    """Raise if any named column (None entries are skipped) is not in the table."""
    missing = [c for c in columns if c is not None and c not in data.columns]
    if missing:
        raise ValueError(f"columns not in data: {missing}")


def check_resampling(n_boot, level):
    """Raise on an unusable number of resamples or interval level."""
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")


def numeric(data, column):
    """Return a column as a float array, with missing values as not a number."""
    try:
        values = data[column].to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError(f"column {column!r} must hold numbers") from error
    if np.isinf(values).any():
        raise ValueError(f"column {column!r} has infinite values")
    return values


def row_weights(data, weight):
    """Return the weight column as an array, or ones when no column is named.

    Missing weights come back as not a number; the caller leaves those rows out.
    """
    if weight is None:
        return np.ones(len(data))
    weights = numeric(data, weight)
    if (weights < 0).any():
        raise ValueError(f"column {weight!r} must hold non-negative numbers")
    return weights


def cluster_labels(data, cluster):
    """Return the cluster column as an array, or one cluster per row when none is named."""
    if cluster is None:
        return np.arange(len(data))
    return data[cluster].to_numpy()


def present(data, columns):
    """Rows that have a value in every named column (None entries are skipped)."""
    names = [c for c in columns if c is not None]
    if not names:
        return np.ones(len(data), dtype=bool)
    return data[names].notna().all(axis=1).to_numpy()


def check_weight(w, label):
    """Raise if the rows of one group or comparison carry no weight at all."""
    if not w.sum() > 0:
        raise ValueError(f"the rows used for {label} have a total weight of zero")


def warn_if_few(clusters, where=""):
    """Warn when there are too few independent units for the percentile interval."""
    units = len(pd.unique(clusters))
    if units < FEW_UNITS:
        warnings.warn(
            f"only {units} independent units to resample{where}; "
            "percentile intervals from so few tend to be too narrow",
            stacklevel=3,
        )


def warn_if_fewest(subsets):
    """Warn about the subset with the fewest independent units, if it has too few.

    ``subsets`` is a list of (description, cluster labels of the subset's rows);
    empty subsets are skipped.
    """
    counted = [(len(pd.unique(c)), where) for where, c in subsets if len(c)]
    if not counted:
        return
    units, where = min(counted, key=lambda pair: pair[0])
    if units < FEW_UNITS:
        warnings.warn(
            f"only {units} independent units to resample{where}; "
            "percentile intervals from so few tend to be too narrow",
            stacklevel=3,
        )


def warn_if_undefined(estimates, draws):
    """Warn when some resamples could not be computed for quantities that have an estimate."""
    estimates = np.asarray(estimates, dtype=float).ravel()
    draws = np.asarray(draws, dtype=float).reshape(len(draws), -1)
    defined = np.isfinite(estimates)
    if not defined.any():
        return
    missing = int(np.isnan(draws[:, defined]).any(axis=1).sum())
    if missing:
        warnings.warn(
            f"{missing} of {len(draws)} resamples could not be computed for some quantities, "
            "often because a group or comparison drew no units; their intervals use the rest",
            stacklevel=3,
        )


def column_list(columns):
    """Return one column name or several as a list; None gives an empty list."""
    if columns is None:
        return []
    return [columns] if isinstance(columns, str) else list(columns)


def two_groups(data, group, focal, reference):
    """Return row masks for the focal and the reference group, after checking both exist."""
    if focal == reference:
        raise ValueError("focal and reference must be different groups")
    labels = data[group]
    is_focal = (labels == focal).to_numpy(dtype=bool, na_value=False)
    is_reference = (labels == reference).to_numpy(dtype=bool, na_value=False)
    for label, rows in ((focal, is_focal), (reference, is_reference)):
        if not rows.any():
            raise ValueError(f"no rows with {group} equal to {label!r}")
    return is_focal, is_reference


def stratum_codes(data, columns, used):
    """Return an integer stratum code for every used row, and the number of strata."""
    if not columns:
        return np.zeros(int(used.sum()), dtype=int), 1
    grouped = data[columns].groupby(columns, sort=False, dropna=False, observed=True)
    codes = np.unique(grouped.ngroup().to_numpy()[used], return_inverse=True)[1]
    return codes, int(codes.max()) + 1
