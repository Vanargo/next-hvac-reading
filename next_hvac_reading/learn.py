"""Train on whole seasons and construct predictions for held-out intervals.

Model settings, folds and weights: docs/experiment-protocol.md.
"""

import math
import warnings
from collections import Counter, defaultdict
from statistics import median

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from .data import CLASSES, EXTRA, SEASONS
from .io import InputError
from .model import Linear, Model, TIE_TOLERANCE, best_index, selector_inputs

PARITY_TOLERANCE = 1e-10


def weights(intervals):
    days = defaultdict(set)
    counts = Counter()
    seasons = {item.season for item in intervals}
    for item in intervals:
        key = item.season, item.label
        day = item.source, item.start.date()
        days[key].add(day)
        counts[key, day] += 1
    if len(days) != len(seasons) * len(CLASSES) or not seasons:
        raise InputError("Every training or evaluation season must contain all four classes")
    return [
        1 / (
            len(seasons) * len(CLASSES) * len(days[item.season, item.label])
            * counts[(item.season, item.label), (item.source, item.start.date())]
        )
        for item in intervals
    ]


def group_splits(intervals):
    # Numeric group labels preserve the protocol's season order.
    labels = [SEASONS.index(item.season) for item in intervals]
    for train_ix, test_ix in LeaveOneGroupOut().split(labels, groups=labels):
        yield tuple(intervals[i] for i in train_ix), tuple(intervals[i] for i in test_ix)


def train_linear(inputs, target, weights, estimator, *, classifier=False):
    x = np.asarray(inputs, dtype=np.float64)
    scaler = StandardScaler().fit(x, sample_weight=weights)
    standardized = scaler.transform(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            estimator.fit(standardized, target, sample_weight=weights)
        except ConvergenceWarning as exc:
            raise InputError("Diagnostic model failed to converge under the protocol settings") from exc
    linear = Linear(
        tuple(scaler.mean_.tolist()), tuple(scaler.scale_.tolist()),
        tuple(map(tuple, np.atleast_2d(estimator.coef_).tolist())),
        tuple(np.atleast_1d(estimator.intercept_).tolist()),
    )
    if classifier:
        if estimator.classes_.tolist() != list(range(len(CLASSES))):
            raise InputError("Training labels do not match the fixed class order")
        reference = estimator.predict_proba(standardized)
        direct = np.array([linear.probabilities(row) for row in inputs])
    else:
        reference = estimator.predict(standardized)
        direct = np.array([linear.predict(row)[0] for row in inputs])
    difference = float(np.max(np.abs(reference - direct)))
    if not math.isfinite(difference) or difference > PARITY_TOLERANCE:
        raise InputError(f"Exported model differs from scikit-learn by {difference}")
    return linear


def diagnostic_input(item, index):
    return item.base if index is None else (*item.base, *item.extras[index])


def train_diagnostics(intervals):
    w = np.asarray(weights(intervals)) * len(intervals)
    target = [item.label for item in intervals]
    return tuple(
        train_linear(
            [diagnostic_input(item, index) for item in intervals], target, w,
            LogisticRegression(alpha=1.0, l1_ratio=0.0, solver="lbfgs", fit_intercept=True,
                               max_iter=2000, tol=1e-8),
            classifier=True,
        )
        for index in (None, *range(len(EXTRA)))
    )


def fit_model(intervals):
    internal = {}
    for train, held in group_splits(intervals):
        original, *diagnostics = train_diagnostics(train)
        for item in held:
            probabilities = original.probabilities(item.base)
            predictions = tuple(
                best_index(model.probabilities(diagnostic_input(item, index)))
                for index, model in enumerate(diagnostics)
            )
            previous_hit = int(best_index(probabilities) == item.label)
            gains = tuple(int(prediction == item.label) - previous_hit for prediction in predictions)
            internal[item.identity()["id"]] = selector_inputs(probabilities, item.base), predictions, gains

    gathered = [internal[item.identity()["id"]] for item in intervals]
    w = weights(intervals)
    rates = [
        math.fsum(weight for item, (_, labels, _), weight in zip(intervals, gathered, w, strict=True)
                  if labels[index] == item.label)
        for index in range(len(EXTRA))
    ]
    fixed = best_index(rates, TIE_TOLERANCE)
    selectors = tuple(
        train_linear(
            [inputs for inputs, _, _ in gathered],
            [gains[index] for _, _, gains in gathered],
            np.asarray(w) * len(intervals),
            Ridge(alpha=1.0, solver="svd", fit_intercept=True),
        )
        for index in range(len(EXTRA))
    )
    original, *diagnostics = train_diagnostics(intervals)
    return Model(original, tuple(diagnostics), selectors), fixed, rates


def predict_case(model, base, read_extra, fixed):
    """Select using only base inputs, then read the chosen and reference channels."""
    selected, gains, probabilities = model.recommend(base)
    requested = best_index(model.diagnose(base, selected, read_extra(selected)))
    references = [
        requested if index == selected else best_index(model.diagnose(base, index, read_extra(index)))
        for index in range(len(EXTRA))
    ]
    return {
        "baseline_class": CLASSES[best_index(probabilities)],
        "fixed_class": CLASSES[references[fixed]],
        "adaptive_class": CLASSES[requested],
        "fixed_channel": EXTRA[fixed],
        "adaptive_channel": EXTRA[selected],
        "gain_estimates": dict(zip(EXTRA, gains, strict=True)),
        "reference_classes": {channel: CLASSES[code] for channel, code in zip(EXTRA, references, strict=True)},
    }


def evaluate(intervals):
    predictions, folds = [], []
    all_weights = dict(zip((item.identity()["id"] for item in intervals), weights(intervals), strict=True))
    for train, held in group_splits(intervals):
        season = held[0].season
        model, fixed, rates = fit_model(train)
        threshold = median(abs(item.base[0] - item.base[2]) for item in train)
        train_seasons = [s for s in SEASONS if s != season]
        folds.append({
            "season": season, "training_seasons": train_seasons,
            "internal_training_sets": {
                inner: [s for s in train_seasons if s != inner] for inner in train_seasons
            },
            "fixed_channel": EXTRA[fixed],
            "internal_fixed_accuracy": dict(zip(EXTRA, rates, strict=True)),
            "temperature_gap_median_degF": threshold,
        })
        for item in held:
            result = predict_case(model, item.base, item.extras.__getitem__, fixed)
            identity = item.identity()
            gap = abs(item.base[0] - item.base[2])
            predictions.append(dict(
                identity, **result, weight=all_weights[identity["id"]],
                temperature_gap_degF=gap, gap_group="above_median" if gap > threshold else "at_or_below_median",
            ))
    return predictions, folds
